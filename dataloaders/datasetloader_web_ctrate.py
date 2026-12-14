import os
import glob
import random
import torch
import numpy as np
import pandas as pd
import webdataset as wds
import io
import torch.nn.functional as F
from torch.utils.data import DataLoader
import json
import cv2

# Hardcoded ReX Class Mapping (14 Classes)
REX_CLASS_TO_IDX = {
    "1a": 0, "1b": 1, "1c": 2, "1d": 3, "1e": 4, "1f": 5,
    "2a": 6, "2b": 7, "2c": 8, "2d": 9, "2e": 10, "2f": 11, "2g": 12, "2h": 13
}
NUM_REX_CLASSES = len(REX_CLASS_TO_IDX)

# Per-slice mask keys, in lookup order. The training shards store <key>.mask.png
# (TotalSegmentator label map) and <key>.rex_mask.png (ReX findings stacked
# vertically, one 128x128 binary layer per entry of json['rex_active_classes']).
# Every sample carries both; a slice without findings gets a blank PNG and an
# empty rex_active_classes list. The other names are older layouts.
TS_MASK_KEYS = ("mask.png", "ts.png", "_ts.png")
REX_MASK_KEYS = ("rex_mask.png", "rex.png", "_rex.png")


def _first_present(sample, keys):
    for k in keys:
        if sample.get(k) is not None:
            return sample[k]
    return None


def _sample_id(sample):
    return f"{os.path.basename(str(sample.get('__url__', '?')))}:{sample.get('__key__', '?')}"


def _slab_is_rex(slab):
    """is_rex_shard exactly as CTNormalizeAndAugment sets it (the slab's first slice lists
    an active ReX finding), read from the json alone so it can filter before decoding."""
    first = slab[0].get("json", {}) or {}
    rex_ac = first.get("rex_active_classes", [])
    if isinstance(rex_ac, dict):
        recons = list(first.get("reconstructions", {}).keys()) or ["default"]
        return any(bool(rex_ac.get(r, [])) for r in recons)
    return bool(rex_ac)


def _assert_slab_is_rex(slab):
    """Forced-stream check: the pre-filtered shards hold ReX-positive slabs only."""
    if not _slab_is_rex(slab):
        raise RuntimeError(f"Slab {_sample_id(slab[0])} in dataset.rex_pos_path fails _slab_is_rex: "
                           f"rebuild the shards with scripts/build_rexpos_shards.py")
    return slab


def _loader_worker_init(worker_id):
    import cv2, torch
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def _single_item(item):
    return item


def _scan_id(key):
    """The scan a slice key belongs to: group_into_slabs never puts slices of two scans in one slab."""
    return key.rsplit('/', 1)[0] if '/' in key else (key.rsplit('_', 1)[0] if '_' in key else key)


def group_into_slabs(slab_size_mm, fixed_slices=None):
    def _grouper(src):
        buffer = []
        current_scan = None
        for sample in src:
            key = sample.get('__key__', '')
            scan_id = _scan_id(key)

            # --- NEW LOGIC ---
            if fixed_slices is not None and fixed_slices > 0:
                target_length = fixed_slices
            else:
                # Fallback to dynamic calculation if fixed_slices isn't set
                meta = sample.get('json', {})
                z_spacing = meta.get('z_spacing', 1.0)
                target_length = max(1, int(round(slab_size_mm / z_spacing))) if slab_size_mm > 0 else 1
            # -----------------

            if current_scan is not None and scan_id != current_scan:
                if len(buffer) > 0: yield buffer
                buffer = []

            current_scan = scan_id
            buffer.append(sample)

            if len(buffer) >= target_length:
                yield buffer
                buffer = []

        if len(buffer) > 0: yield buffer

    return _grouper

def _extract_fields(slab):
    # Dynamically find the available reconstructions from the first sample's metadata
    first_json = slab[0].get("json", {})
    recons = list(first_json.get("reconstructions", {}).keys())
    sample_ids = [_sample_id(sample) for sample in slab]

    # --- NEW FALLBACK FOR SINGLE-RESOLUTION DATASETS ---
    if not recons:
        recon_data = {'default': {'npy': [], 'ts': [], 'rex': []}}
        json_list = []
        for sample in slab:
            json_list.append(sample.get("json", {}))
            # Fallback to standard webdataset extension keys
            recon_data['default']['npy'].append(sample.get("npy"))
            recon_data['default']['ts'].append(_first_present(sample, TS_MASK_KEYS))
            recon_data['default']['rex'].append(_first_present(sample, REX_MASK_KEYS))
        return recon_data, json_list, sample_ids
    # ---------------------------------------------------

    recon_data = {rec: {'npy': [], 'ts': [], 'rex': []} for rec in recons}
    json_list = []

    for sample in slab:
        json_list.append(sample.get("json"))
        for rec in recons:
            recon_data[rec]['npy'].append(sample.get(f"{rec}.npy"))
            recon_data[rec]['ts'].append(sample.get(f"{rec}_ts.png"))
            recon_data[rec]['rex'].append(sample.get(f"{rec}_rex.png"))

    return recon_data, json_list, sample_ids


class CTNormalizeAndAugment:
    def __init__(self, config):
        self.norm_type = getattr(config.dataset, 'norm_type', 'zscore')
        self.clip_min = getattr(config.dataset, 'clip_min', -997.0)
        self.clip_max = getattr(config.dataset, 'clip_max', 888.0)

    def normalize_slab(self, npy_data_list):
        stacked_npy = np.stack(npy_data_list, axis=0)
        slab = torch.from_numpy(stacked_npy).float().unsqueeze(1)

        if self.norm_type == 'div1000':
            # Divide by 1000 and clip to [-1, 1]
            slab = slab / 1000.0
            return torch.clamp(slab, -1.0, 1.0)
        else:
            # Original Z-score preparation (scaled to 0-1)
            slab = torch.clamp(slab, self.clip_min, self.clip_max)
            range_val = self.clip_max - self.clip_min
            return (slab - self.clip_min) / (range_val if range_val > 0 else 1.0)

    def process_ts_mask_bytes(self, mask_bytes, sample_id='?'):
        # Decode instantly to numpy, stay at native 128x128 to save RAM and CPU cycles.
        # Every slice must carry a TS mask: a missing or unreadable one raises rather
        # than becoming a silent all-background label (an all-zero map is still valid
        # when the shard writer stored a blank PNG for a slice without segmentation).
        if mask_bytes is None:
            raise KeyError(f"TotalSegmentator mask missing for {sample_id} (looked for {TS_MASK_KEYS})")
        mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError(f"TotalSegmentator mask for {sample_id} did not decode to a 2-D label map")
        return mask

    def process_rex_mask_bytes(self, mask_bytes, active_classes, sample_id='?'):
        mask_np = np.zeros((NUM_REX_CLASSES, 128, 128), dtype=np.uint8)
        # No finding on this slice: all-zero is the true label.
        if not active_classes: return mask_np

        if mask_bytes is None:
            raise KeyError(f"ReX mask missing for {sample_id}, which lists findings {active_classes}")
        unknown = [c for c in active_classes if c not in REX_CLASS_TO_IDX]
        if unknown:
            raise ValueError(f"Unknown ReX classes {unknown} for {sample_id}")
        mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        N = len(active_classes)
        if mask is None or mask.shape != (N * 128, 128):
            shape = None if mask is None else mask.shape
            raise ValueError(f"ReX mask for {sample_id} has shape {shape}; expected ({N * 128}, 128) "
                             f"for findings {active_classes}")
        # Two findings of the same class on one slice share a channel: take the union.
        for layer, class_name in zip(mask.reshape(N, 128, 128), active_classes):
            idx = REX_CLASS_TO_IDX[class_name]
            np.maximum(mask_np[idx], layer, out=mask_np[idx])
        return mask_np

    @staticmethod
    def rex_active_classes(meta, rec, sample_id='?'):
        active_classes = meta.get('rex_active_classes')
        if active_classes is None:
            # Normal-scan shards may predate the key (no ReX annotation exists for
            # them); a ReX shard sample without it cannot be labeled.
            if sample_id.startswith('rex-shards-'):
                raise KeyError(f"ReX shard sample {sample_id} has no rex_active_classes")
            return []
        if isinstance(active_classes, dict):
            active_classes = active_classes.get(rec, [])
        return active_classes

    def __call__(self, recon_data, json_list, sample_ids=None):
        out_vols, out_ts, out_rex = [], [], []
        if sample_ids is None: sample_ids = ['?'] * len(json_list)

        for rec, data in recon_data.items():
            slab_tensor = self.normalize_slab(data['npy'])
            ts_masks = [self.process_ts_mask_bytes(data['ts'][z], sample_ids[z]) for z in range(len(data['ts']))]

            # --- UPDATED: Safely handle ReX classes whether it's a dict or flat list ---
            rex_masks = []
            for z in range(len(data['npy'])):
                active_classes = self.rex_active_classes(json_list[z], rec, sample_ids[z])
                rex_masks.append(self.process_rex_mask_bytes(data['rex'][z], active_classes, sample_ids[z]))
            # --------------------------------------------------------------------------

            out_vols.append(slab_tensor.squeeze(1))
            out_ts.append(torch.from_numpy(np.stack(ts_masks)).long())
            out_rex.append(torch.from_numpy(np.stack(rex_masks)).to(torch.uint8))

        # --- UPDATED: Check for ReX samples safely ---
        rex_ac = json_list[0].get('rex_active_classes', [])
        if isinstance(rex_ac, dict):
            is_rex_sample = any(bool(rex_ac.get(r, [])) for r in recon_data.keys())
        else:
            is_rex_sample = bool(rex_ac)

        return {
            'raw_volumes': out_vols,  # List of tensors [D, H, W] for each recon
            'ts_masks': out_ts,  # List of tensors for each recon
            'rex_masks': out_rex,  # List of tensors for each recon
            'is_rex_shard': torch.tensor(is_rex_sample, dtype=torch.bool)
        }

def npy_decoder(data): return np.load(io.BytesIO(data))


def json_decoder(data): return json.loads(data.decode("utf-8"))


def null_decoder(data): return data


class CTWebDatasetLoader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dataset_path = cfg.dataset.dataset_path
        self.batch_size = getattr(cfg.train, 'batch_size_per_gpu', None)
        self.num_workers = getattr(cfg.dataset, 'num_workers', 4)
        self.shuffle_buffer = getattr(cfg.dataset, 'shuffle_buffer', 1000)
        self.prefetch_factor = getattr(cfg.dataset, 'prefetch_factor', 2)
        # Fixed-count ReX oversampling (0 = off): see _build_fixed_count_loader.
        self.rex_per_batch = getattr(cfg.dataset, 'rex_per_batch', 0) or 0
        self.rex_num_workers = getattr(cfg.dataset, 'rex_num_workers', 4)
        self.rex_shuffle_buffer = getattr(cfg.dataset, 'rex_shuffle_buffer', self.shuffle_buffer)
        self.rex_pos_path = getattr(cfg.dataset, 'rex_pos_path', None)

        if getattr(cfg, 'train', None) is not None:
            self.transform = CTNormalizeAndAugment(cfg)
        self.train_loader = self._build_loader()

    def _transform_with_masks(self, tpl):
        recon_data, json_list, sample_ids = tpl
        output = self.transform(recon_data, json_list, sample_ids)

        # Extract labels from the middle slice's metadata
        mid_idx = len(json_list) // 2
        mid_meta = json_list[mid_idx]

        if mid_meta:
            # --- UPDATED: Support both JSON structures ---
            if 'reconstructions' in mid_meta and mid_meta['reconstructions']:
                first_recon = list(mid_meta['reconstructions'].keys())[0]
                first_recon_data = mid_meta['reconstructions'].get(first_recon, {})
                if 'labels' in first_recon_data:
                    output['dataset_labels'] = torch.tensor(first_recon_data['labels'], dtype=torch.float32)
            elif 'labels' in mid_meta:
                # Single-resolution fallback
                output['dataset_labels'] = torch.tensor(mid_meta['labels'], dtype=torch.float32)
            # -------------------------------------------

        return output

    def _build_single_dataset(self, urls, slab_size):
        if not urls: return None

        # Pull the new config variable (defaults to None if missing from older YAMLs)
        fixed_slices = getattr(self.cfg.dataset, 'fixed_slices', None)

        return (
            wds.WebDataset(urls, resampled=True, shardshuffle=True, nodesplitter=wds.split_by_node)
            .decode(
                wds.handle_extension("npy", npy_decoder),
                wds.handle_extension("json", json_decoder),
                wds.handle_extension("png", null_decoder)
            )
            .compose(group_into_slabs(slab_size, fixed_slices=fixed_slices))
        )

    def _build_loader(self):
        slab_size = getattr(self.cfg.dataset, 'slab_size', 0.0)
        rex_ratio = getattr(self.cfg.dataset, 'rex_ratio', 0.5)
        # When True, stream normal (shards-*.tar) + abnormal (rex-shards-*.tar)
        # together at their natural shard-count prevalence, bypassing the
        # rex_ratio RandomMix entirely (no ReX-driven oversampling). ReX
        # supervision/guidance are disabled separately via auxiliary.use_rex /
        # crops.guidance_mode. Set in all five DALE-CT pretraining configs.
        natural_rex_mix = getattr(self.cfg.dataset, 'natural_rex_mix', False)

        std_urls = glob.glob(os.path.join(self.dataset_path, "shards-*.tar"))
        rex_urls = glob.glob(os.path.join(self.dataset_path, "rex-shards-*.tar"))

        if std_urls: random.shuffle(std_urls)
        if rex_urls: random.shuffle(rex_urls)

        if self.rex_per_batch:
            return self._build_fixed_count_loader(std_urls, rex_urls, slab_size, rex_ratio, natural_rex_mix)

        if natural_rex_mix:
            # Single resampled WebDataset over both shard sets -> samples shards
            # uniformly, giving natural normal:abnormal prevalence by shard count
            # (rex_ratio is ignored on this path).
            all_urls = std_urls + rex_urls
            if not all_urls:
                raise ValueError(f"🚨 No 'shards-*.tar' or 'rex-shards-*.tar' files found in {self.dataset_path}. Check your YAML config!")
            random.shuffle(all_urls)
            dataset = (self._build_single_dataset(all_urls, slab_size)
                       .shuffle(self.shuffle_buffer)
                       .map(_extract_fields)
                       .map(self._transform_with_masks))
        else:
            datasets, probs = [], []
            if std_urls:
                datasets.append(self._build_single_dataset(std_urls, slab_size))
                probs.append(1.0 - rex_ratio if rex_urls else 1.0)
            if rex_urls:
                datasets.append(self._build_single_dataset(rex_urls, slab_size))
                probs.append(rex_ratio if std_urls else 1.0)

            if not datasets:
                raise ValueError(f"🚨 No 'shards-*.tar' files found in {self.dataset_path}. Check your YAML config!")

            if len(datasets) == 2:
                # Pass the operations as sequential arguments to DataPipeline
                dataset = wds.DataPipeline(
                    wds.RandomMix(datasets, probs),
                    wds.shuffle(self.shuffle_buffer),
                    wds.map(_extract_fields),
                    wds.map(self._transform_with_masks)
                )
            else:
                # A single WebDataset object still supports the fluent chaining API
                dataset = datasets[0].shuffle(self.shuffle_buffer).map(_extract_fields).map(self._transform_with_masks)

        def _worker_init_fn(worker_id):
            import cv2, torch
            cv2.setNumThreads(0)
            torch.set_num_threads(1)

        return DataLoader(
            dataset, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=False, drop_last=True, collate_fn=self.custom_collate,
            prefetch_factor=self.prefetch_factor, worker_init_fn=_worker_init_fn
        )

    def _transform_forced(self, tpl):
        out = self._transform_with_masks(tpl)
        out['slab_id'] = tpl[2][0]  # url:key of the slab's first slice, for diagnostics
        return out

    def _rexpos_urls(self, slab_size):
        """The shards in dataset.rex_pos_path, checked against the manifest that
        scripts/build_rexpos_shards.py writes last: the same slab definition as this run, and
        exactly the shards it lists, at their recorded sizes."""
        path = self.rex_pos_path
        if not path:
            raise ValueError("dataset.rex_per_batch needs dataset.rex_pos_path: the pre-filtered ReX-positive "
                             "shards from scripts/build_rexpos_shards.py")
        manifest_path = os.path.join(path, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise ValueError(f"No manifest.json in dataset.rex_pos_path {path}: the build did not finish")
        with open(manifest_path) as f:
            manifest = json.load(f)
        fixed = getattr(self.cfg.dataset, 'fixed_slices', None)

        def slab_def(size, n):  # group_into_slabs ignores fixed_slices <= 0
            return float(size), (n if n is not None and n > 0 else None)
        if slab_def(manifest["slab_size_mm"], manifest["fixed_slices"]) != slab_def(slab_size, fixed):
            raise ValueError(f"{path} holds slabs of slab_size {manifest['slab_size_mm']} mm, fixed_slices "
                             f"{manifest['fixed_slices']}; this run uses {slab_size} mm, fixed_slices {fixed}")
        urls = sorted(glob.glob(os.path.join(path, "rex-shards-pos-*.tar")))
        listed = {s["name"]: s["bytes"] for s in manifest["shards"]}
        found = {os.path.basename(u): os.path.getsize(u) for u in urls}
        if len(urls) != manifest["num_shards"] or found != listed:
            raise ValueError(f"{path} holds {len(urls)} rex-shards-pos-*.tar files; its manifest lists "
                             f"{manifest['num_shards']} (or the names or sizes differ)")
        return urls

    def _build_fixed_count_loader(self, std_urls, rex_urls, slab_size, rex_ratio, natural_rex_mix):
        """dataset.rex_per_batch = k > 0 (DALE-CT-G2, -D1, -D2). Every per-GPU batch holds
        batch_size - k slabs drawn exactly as the natural stream draws them (natural_rex_mix:
        all shards at natural ReX prevalence) followed by k ReX-positive slabs (is_rex_shard,
        the definition that gates the ReX aux loss) from a second stream over
        dataset.rex_pos_path: the ReX-positive slabs of the rex shards, copied unchanged into
        their own shards by scripts/build_rexpos_shards.py, so this stream reads only slabs it
        uses. Their manifest must match this run's slab definition, and a slab there that fails
        _slab_is_rex raises. Fixed foreground slots per batch follow nnU-Net's
        oversample_foreground_percent (Isensee et al., Nat Methods 2021; arXiv:1809.10486)."""
        k, bs = self.rex_per_batch, self.batch_size
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ValueError(f"dataset.rex_per_batch must be a non-negative integer, got {k!r}")
        if bs is None or k >= bs:
            raise ValueError(f"dataset.rex_per_batch ({k}) must be smaller than train.batch_size_per_gpu ({bs})")
        if rex_ratio:
            raise ValueError(f"dataset.rex_per_batch replaces rex_ratio oversampling; set dataset.rex_ratio to 0 (got {rex_ratio})")
        if natural_rex_mix is not True:
            raise ValueError("dataset.rex_per_batch needs dataset.natural_rex_mix: true (the other slots are the natural stream)")
        if not rex_urls:
            raise ValueError(f"dataset.rex_per_batch needs rex-shards-*.tar in {self.dataset_path}")
        if not getattr(self.cfg.dataset, 'gpu_augmentations', False):
            raise ValueError("dataset.rex_per_batch needs dataset.gpu_augmentations: true (the trainer then "
                             "iterates the merged batches directly instead of through accelerator.prepare)")
        if not isinstance(self.rex_num_workers, int) or self.rex_num_workers < 1:
            raise ValueError(f"dataset.rex_num_workers must be a positive integer, got {self.rex_num_workers!r}")
        pos_urls = self._rexpos_urls(slab_size)

        # Natural slots: the natural_rex_mix pipeline of _build_loader, unchanged.
        all_urls = std_urls + rex_urls
        random.shuffle(all_urls)
        natural = (self._build_single_dataset(all_urls, slab_size)
                   .shuffle(self.shuffle_buffer)
                   .map(_extract_fields)
                   .map(self._transform_with_masks))
        natural_loader = DataLoader(
            natural, batch_size=bs - k, num_workers=self.num_workers,
            pin_memory=False, drop_last=True, collate_fn=self.custom_collate,
            prefetch_factor=self.prefetch_factor, worker_init_fn=_loader_worker_init
        )

        # Forced slots: an infinite resampled stream over the pre-filtered shards.
        forced = (self._build_single_dataset(pos_urls, slab_size)
                  .map(_assert_slab_is_rex)
                  .shuffle(self.rex_shuffle_buffer)
                  .map(_extract_fields)
                  .map(self._transform_forced))
        # batch_size=None: the main process takes one slab at a time from the workers in
        # turn, so a batch's k forced slabs come from rex_num_workers independent streams.
        forced_loader = DataLoader(
            forced, batch_size=None, num_workers=self.rex_num_workers, pin_memory=False,
            collate_fn=_single_item, prefetch_factor=max(2, 2 * -(-k // self.rex_num_workers)),
            worker_init_fn=_loader_worker_init
        )
        return FixedCountReXBatches(natural_loader, forced_loader, k, bs)

    @staticmethod
    def custom_collate(batch):
        out_dict = {
            'volumes_list': [s['raw_volumes'] for s in batch],  # List[List[Tensor]]
            'ts_masks_list': [s['ts_masks'] for s in batch],
            'rex_masks_list': [s['rex_masks'] for s in batch],
            'is_rex_shard': torch.stack([s['is_rex_shard'] for s in batch])
        }
        if 'dataset_labels' in batch[0]:
            out_dict['dataset_labels'] = torch.stack([s['dataset_labels'] for s in batch])
        return out_dict


class FixedCountReXBatches:
    """Per-GPU batches for dataset.rex_per_batch = k: the natural loader's batch
    (batch_size - k slabs) followed by k ReX-positive slabs from the forced loader.
    The composition is checked on every batch."""

    def __init__(self, natural_loader, forced_loader, k, batch_size):
        self.natural_loader, self.forced_loader = natural_loader, forced_loader
        self.k, self.batch_size = k, batch_size

    def __iter__(self):
        forced = iter(self.forced_loader)
        for batch in self.natural_loader:
            items = [next(forced) for _ in range(self.k)]
            slot_ids = [item.pop('slab_id') for item in items]
            extra = CTWebDatasetLoader.custom_collate(items)
            n = len(batch['volumes_list'])
            n_pos = int(extra['is_rex_shard'].sum())
            if n != self.batch_size - self.k or n_pos != self.k:
                raise RuntimeError(f"Fixed-count ReX batch has {n} natural + {len(items)} forced slabs "
                                   f"({n_pos} ReX-positive); expected {self.batch_size - self.k} + "
                                   f"{self.k}, every forced slab ReX-positive")
            for key in ('volumes_list', 'ts_masks_list', 'rex_masks_list'):
                batch[key] = batch[key] + extra[key]
            batch['is_rex_shard'] = torch.cat([batch['is_rex_shard'], extra['is_rex_shard']])
            if 'dataset_labels' in batch and 'dataset_labels' in extra:
                batch['dataset_labels'] = torch.cat([batch['dataset_labels'], extra['dataset_labels']])
            else:
                batch.pop('dataset_labels', None)
            batch['rex_slot'] = torch.cat([torch.zeros(n, dtype=torch.bool), torch.ones(self.k, dtype=torch.bool)])
            batch['rex_slot_ids'] = slot_ids
            yield batch
