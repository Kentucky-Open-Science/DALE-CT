import gc
import os
import time
import torch
import torch.distributed as dist
from data.collate import lejepa_collate_fn
from data.guided_data_augmentation_CT_RATE import BatchedGuidedDataAugmentationDINO_CT
from lejepa_core.lejepa_ssl_arch import SSLMetaArch
from utils.config import load_model_configs   
from utils.dino_utils import (
    generate_samples, 
    get_periodic_backbone_checkpointer_ddp, 
    get_periodic_backbone_checkpointer_fsdp, 
    get_periodic_train_checkpointer, 
    print_model_info, 
    write_to_main_log
)
  
from accelerate.state import DistributedType
from utils.dist_utils import get_transformer_layers_to_wrap
from utils.logger_utils import write_to_node_logs 


class Trainer:
    def __init__(
        self,
        config,
        accelerator, 
        dataset 
    ) -> None:
        self.config = config 
        self.accelerator = accelerator  
        self.model_name = self.config.train.model_name 
        self.dataset = dataset   
        self.train_loader = dataset.train_loader

        self.model_params = load_model_configs(self.config.train.model_type)
        self.dist_type = accelerator.state.distributed_type
        self.gc_freq = 50
        self.num_register_tokens = getattr(self.model_params, 'num_register_tokens', 0)
         
        # Initialize model based on distribution type
        if self.dist_type == DistributedType.FSDP: 
            if self.accelerator.is_main_process:
                write_to_main_log(accelerator=self.accelerator, result='FSDP LeJEPA Training activated')
            self.ssl_model = SSLMetaArch(
                config=config,
                accelerator=accelerator 
            ).cuda()  
            self.verify_fsdp_wrapping()
        else:    
            if self.accelerator.is_main_process:
                write_to_main_log(accelerator=self.accelerator, result='DDP LeJEPA Training activated')
            self.ssl_model = SSLMetaArch(
                config=config,
                accelerator=accelerator 
            ).cuda() 
 
        print_model_info(accelerator=self.accelerator, model=self.ssl_model.lejepa_model)
        self.gpu_aug = getattr(self.config.dataset, 'gpu_augmentations', False)
        if self.gpu_aug:
            if self.accelerator.is_main_process:
                write_to_main_log(accelerator=self.accelerator, result='GPU Data Augmentations Enabled.')
            self.gpu_augmentor = BatchedGuidedDataAugmentationDINO_CT(self.config).to(self.accelerator.device)

    def verify_fsdp_wrapping(self, verbose=False):
        """Verify FSDP wrapping."""
        if self.dist_type != DistributedType.FSDP:
            return

        write_to_main_log(accelerator=self.accelerator, result="--- FSDP Wrapping Verification ---")
        
        try: 
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        except ImportError: 
            write_to_main_log(accelerator=self.accelerator, result="FSDP not available")
            return

        target_classes = get_transformer_layers_to_wrap(
            model_type=self.model_params.model_type, 
            use_lora=self.config.train.use_lora
        )
        target_class_names = {cls.__name__ for cls in target_classes}

        model = self.ssl_model.module if hasattr(self.ssl_model, 'module') else self.ssl_model
        
        wrapped_count = 0
        for name, mod in model.named_modules():
            if isinstance(mod, FSDP):
                orig_mod = getattr(mod, 'module', getattr(mod, '_fsdp_wrapped_module', None))
                if orig_mod and type(orig_mod) in target_classes:
                    wrapped_count += 1

        status = "SUCCESS" if wrapped_count > 0 else "WARNING"
        write_to_main_log(
            accelerator=self.accelerator, 
            result=f"Targets ({','.join(target_class_names)}): {status}. {wrapped_count} wrapped."
        )
        write_to_main_log(accelerator=self.accelerator, result="--- End FSDP Verification ---")

    def save_checkpoint(self, iteration, sample_imgs=None):  
        """Save training checkpoint."""
        self._log_aux_head_state(f"iter {iteration}, saved")
        self.checkpoint_manager.save(iteration=iteration) 
        self.backbone_checkpoint_manager.save(iteration=iteration) 
        
        # Generate sample visualizations
        if self.dist_type == DistributedType.MULTI_GPU and self.accelerator.is_main_process:  
            if sample_imgs is not None and not hasattr(self.model_params, 'timm_arch'):
                unwrapped_lejepa = self.accelerator.unwrap_model(self.ssl_model.lejepa_model)
                generate_samples(
                    dataset=self.dataset,
                    accelerator=self.accelerator, 
                    config=self.config, 
                    model_params=self.model_params,  
                    num_register_tokens=self.num_register_tokens, 
                    imgs=sample_imgs, 
                    masks=None,
                    iteration=iteration, 
                    backbone_model=unwrapped_lejepa.backbone
                )

    def _missing_checkpoint_files(self, iteration):
        """Files of checkpoint iter_<iteration> that are missing or empty: the resume files in
        the train checkpoint directory and the backbone weights the evals read."""
        train_dir = os.path.join(self.checkpoint_manager.rank_save_dir, f"iter_{iteration}")
        model_dir = os.path.join(self.backbone_checkpoint_manager.save_dir, f"iter_{iteration}")
        names = ["model.pt", "optimizer.pt", "rng.pt", "app_state.pt"]
        if getattr(self.checkpoint_manager, 'scheduler', None):
            names.append("scheduler.pt")
        weights = "adapter_model.safetensors" if getattr(self.config.train, 'use_lora', False) else "model.safetensors"
        paths = [os.path.join(train_dir, n) for n in names] + [os.path.join(model_dir, weights)]
        return [p for p in paths if not (os.path.isfile(p) and os.path.getsize(p) > 0)]

    def _time_limit_reached(self):
        """max_train_seconds has passed on any rank. All-reduced, so every rank breaks at the
        same iteration: a rank that broke alone would enter save_checkpoint while the others
        enter the next DDP step (a deadlock)."""
        stop = torch.tensor([float(time.time() - self.train_start_time > self.max_train_seconds)],
                            device=self.accelerator.device)
        if dist.is_initialized():
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        return stop.item() > 0

    def _resumed_checkpoint_complete(self, iteration):
        """The job resumed from iter_<iteration> and ran no step (a tail that starts at
        max_iter), and that checkpoint's files are all there, on every rank. All-reduced, so
        every rank makes the same save decision: the save has barriers."""
        if iteration != self.start_iteration:
            return False
        complete = torch.tensor([float(not self._missing_checkpoint_files(iteration))],
                                device=self.accelerator.device)
        if dist.is_initialized():
            dist.all_reduce(complete, op=dist.ReduceOp.MIN)
        return complete.item() > 0

    def _log_aux_head_state(self, when):
        """Norms of the aux head weights and of their AdamW first moments, logged at every
        checkpoint save and right after a resume: equal values show the resume restored them."""
        head = getattr(self.ssl_model, 'aux_head', None)
        if head is None:
            return
        state = self.ssl_model.optimizer.state
        parts = []
        for n, p in head.named_parameters():
            if p.ndim > 1:
                m = state.get(p, {}).get('exp_avg')
                parts.append(f"|{n}| {p.detach().float().norm().item():.9e} |exp_avg| "
                             + ("none" if m is None else f"{m.float().norm().item():.9e}"))
        write_to_main_log(accelerator=self.accelerator, result=f"[aux-head] {when}: " + "; ".join(parts))

    def _log_mask_check(self, data, iteration, totals, last):
        """Log the share of slabs in this batch with any TS / ReX foreground, so a
        run that silently reads all-zero masks shows up in the first log lines."""
        ts = sum(any(bool(m.any()) for m in recons) for recons in data['ts_masks_list'])
        rex = sum(any(bool(m.any()) for m in recons) for recons in data['rex_masks_list'])
        is_rex = int(data['is_rex_shard'].sum()) if 'is_rex_shard' in data else 0
        n = len(data['ts_masks_list'])
        # Fixed-count ReX oversampling (dataset.rex_per_batch): forced slots are flagged.
        slots = int(data['rex_slot'].sum()) if 'rex_slot' in data else 0
        for i, v in enumerate((ts, rex, is_rex, n, slots)):
            totals[i] += v
        write_to_main_log(accelerator=self.accelerator,
                          result=f"[mask-check] iter {iteration}: slabs with TS foreground {ts}/{n} ({ts / n:.3f}), "
                                 f"ReX foreground {rex}/{n} ({rex / n:.3f}), is_rex_shard {is_rex}/{n}"
                                 + (f" = {slots} ReX slots + {is_rex - slots} natural" if 'rex_slot' in data else ""))
        if last:
            ts_t, rex_t, is_rex_t, n_t, slots_t = totals
            write_to_main_log(accelerator=self.accelerator, type='info' if ts_t else 'warning',
                              result=f"[mask-check] summary over {n_t} slabs: TS foreground {ts_t / n_t:.3f}, "
                                     f"ReX foreground {rex_t / n_t:.3f}, is_rex_shard {is_rex_t / n_t:.3f}"
                                     + (f" ({slots_t} in ReX slots)" if slots_t else "")
                                     + ("" if ts_t else " -- no TS foreground at all: masks are not being read"))

    def train(self):
        max_iter = self.config.train.max_iterations
        self.max_train_seconds = getattr(self.config.train, 'max_train_seconds', None)

        # Setup checkpointers
        self.start_iteration, self.checkpoint_manager = get_periodic_train_checkpointer(
            config=self.config,
            model=self.ssl_model,
            optimizer=self.ssl_model.optimizer,
            accelerator=self.accelerator
        )

        # Tell resumable dataloaders (those with set_resume) to skip to the resume
        # position so the batch stream matches a continuous run.
        if hasattr(self.dataset, 'set_resume'):
            self.dataset.set_resume(self.start_iteration)
        
        if self.dist_type == DistributedType.MULTI_GPU:
            self.backbone_checkpoint_manager = get_periodic_backbone_checkpointer_ddp(
                config=self.config, 
                model=self.ssl_model,  
                accelerator=self.accelerator
            )
        elif self.dist_type == DistributedType.FSDP:
            self.backbone_checkpoint_manager = get_periodic_backbone_checkpointer_fsdp(
                config=self.config, 
                model=self.ssl_model,  
                accelerator=self.accelerator
            )
            
        # Log start
        if self.start_iteration > 0:
            write_to_main_log(
                accelerator=self.accelerator, 
                result=f"Resuming {self.model_name} from iteration {self.start_iteration}"
            ) 
            self._log_aux_head_state(f"resumed at iter {self.start_iteration}")
        else:
            write_to_main_log(
                accelerator=self.accelerator, 
                result=f"Starting training: {self.model_name}"
            )
        
        # Prepare data
        if self.gpu_aug:
            train_data = self.train_loader
        else:
            train_data = self.accelerator.prepare(self.train_loader)
        iteration = self.start_iteration
        saved_iteration = None  # the iteration the loop last checkpointed
        do_initialize = iteration > 0
        self.train_start_time = time.time()
        mask_check_batches = getattr(self.config.train, 'mask_check_batches', 20)
        mask_check_totals = [0, 0, 0, 0, 0]  # slabs with TS fg, with ReX fg, is_rex, all, in ReX slots

        # Training loop
        for data in train_data:
            masks = None
            labels = None

            if self.gpu_aug and isinstance(data, dict) and 'volumes_list' in data:
                if mask_check_batches > 0 and self.accelerator.is_main_process:
                    mask_check_batches -= 1
                    self._log_mask_check(data, iteration, mask_check_totals, last=mask_check_batches == 0)
                # --- GPU Augmentation Path ---
                # Device placement is now natively handled inside the augmentor
                # to support varying nested lists of reconstructions cleanly.
                crops = self.gpu_augmentor(data['volumes_list'], data['ts_masks_list'], data['rex_masks_list'])

                # Stack the image crops
                crops['global_crops'] = torch.stack(crops['global_crops'], dim=1)
                crops['local_crops'] = torch.stack(crops['local_crops'], dim=1)

                # Dynamically stack all ratio labels generated by the augmentor
                for k in crops.keys():
                    if 'ratios' in k and isinstance(crops[k], list):
                        crops[k] = torch.stack(crops[k], dim=1)

                if 'dataset_labels' in data: crops['labels'] = data['dataset_labels']
                if 'is_rex_shard' in data: crops['is_rex_shard'] = data['is_rex_shard'].to(self.accelerator.device,
                                                                                           non_blocking=True)
            else:
                # --- Existing Safe Data Unpacking (CPU Path) ---
                if isinstance(data, dict):
                    crops_raw = data
                elif isinstance(data, (list, tuple)):
                    crops_raw = data[0]
                    if len(data) == 2:
                        labels = data[1]
                    elif len(data) > 2:
                        masks = data[1]; labels = data[2]
                else:
                    crops_raw = data

                crops = lejepa_collate_fn(crops_raw)
                if labels is not None: crops['labels'] = labels
                if masks is not None: crops['masks'] = masks

            if iteration >= max_iter or self.ssl_model.early_stop_triggered:
                break
            if self.max_train_seconds is not None and self._time_limit_reached():
                if self.accelerator.is_main_process:
                    write_to_main_log(
                        accelerator=self.accelerator,
                        result=f"⏱ Max train time reached ({self.max_train_seconds}s) at iter {iteration}; breaking."
                    )
                break
            log_str, probe_features = self.ssl_model(iteration, crops, initialize=do_initialize)
            
            if do_initialize: 
                write_to_node_logs(accelerator=self.accelerator, result='INITIALIZATION COMPLETE') 
                do_initialize = False 
                
            write_to_node_logs(accelerator=self.accelerator, result=log_str, check_main_process=True)
             
            iteration += 1 
            
            # Garbage collection
            if iteration % self.gc_freq == 0: 
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
            
            # Checkpointing
            should_save = False
            if self.ssl_model.scheduler.save_best and self.ssl_model.is_best_checkpoint:
                should_save = True
            elif self.config.train.saveckp_freq > 0 and iteration % self.config.train.saveckp_freq == 0:
                should_save = True
                
            if should_save and iteration > 0:
                # Get first view of first few images for visualization 
                self.save_checkpoint(iteration=iteration, sample_imgs=crops['global_crops'].flatten(0, 1)  )
                saved_iteration = iteration
                    
            self.accelerator.wait_for_everyone()
        
        # Final checkpoint, unless this iteration is already saved: the loop has just saved it, or
        # the job resumed from it, ran no step, and its files are complete. A second save of the
        # same directory deletes the complete checkpoint if it fails (both checkpointers remove
        # the target directory on any save error), and a kill partway through leaves truncated
        # files that resume accepts (it checks only that they exist).
        if saved_iteration != iteration:
            if self._resumed_checkpoint_complete(iteration):
                write_to_main_log(accelerator=self.accelerator,
                                  result=f"Resumed at iteration {iteration} and ran no step: its checkpoint "
                                         f"is complete, so it is not saved again")
            else:
                self.save_checkpoint(iteration=iteration, sample_imgs=crops['global_crops'].flatten(0, 1) )

        # Chained-job DONE sentinel: write DONE only on natural completion
        # (iteration >= max_iter). Time-limit (max_train_seconds) breaks do NOT
        # write it, so the next chained job resumes from the latest checkpoint.
        # Tail jobs in the afterany chain exit 0 immediately if DONE exists. Save errors are
        # logged, not raised, so DONE also waits for the final checkpoint files on disk;
        # without them rank 0 raises below and the next chained job resumes.
        missing = []
        if self.accelerator.is_main_process and iteration >= max_iter:
            run_dir = os.path.join(self.config.output_folders.main_output,
                                   self.config.train.model_name)
            missing = self._missing_checkpoint_files(iteration)
            if missing:
                write_to_main_log(accelerator=self.accelerator, type='error',
                                  result=f"Final checkpoint iter_{iteration} is incomplete (missing or empty: "
                                         f"{', '.join(missing)}); DONE not written")
            else:
                open(os.path.join(run_dir, "DONE"), 'w').close()
                write_to_main_log(accelerator=self.accelerator,
                                  result=f"Reached max_iter={max_iter}; wrote DONE sentinel to {run_dir}")

        # Plot training health if using WeightWatcher
        if self.accelerator.is_main_process and getattr(self.ssl_model.scheduler, 'use_ww', False):
            self.ssl_model.scheduler.plot_training_health()
            
        self.accelerator.wait_for_everyone()
        if missing:
            raise RuntimeError(f"Final checkpoint iter_{iteration} is incomplete: {missing}; "
                               f"re-submit to resume from the latest complete checkpoint")