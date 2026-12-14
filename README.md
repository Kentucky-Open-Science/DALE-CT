# DALE-CT

Training code, configurations and probe scripts for the five DALE-CT models of
the paper *Label-guided sampling and dense auxiliary supervision for
self-supervised 2D chest CT encoders*.

The DALE-CT models are ViT-Large/16 slice encoders trained from scratch on the
CT-RATE training split with the self-supervised objective
[LeJEPA](https://arxiv.org/abs/2511.08544). The five models were trained once
each under identical settings. Starting from unguided crops, each model adds one
use of annotations: anatomy-guided crops (TotalSegmentator masks),
abnormality-guided sampling (ReXGroundingCT masks), dense anatomy supervision, then
dense abnormality supervision.

The evaluation harness for all encoders in the paper (model loaders, the
patient-disjoint splits, the RAD-ChestCT label mapping, the linear-probe
protocol and every benchmark result) is the
[chest-ct-foundation-model-benchmark](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark)
repository. This repository holds what the benchmark does not: pretraining, the
scan-level probe runs and paired tests of the five models, and the slice- and
patch-level probes.

## Models

| Model | Annotations used in pretraining | Config |
|---|---|---|
| [DALE-CT-U](https://huggingface.co/evn13/DALE-CT-U) | None | `configs/pretrain/dale_ct_u.yaml` |
| [DALE-CT-G1](https://huggingface.co/evn13/DALE-CT-G1) | Anatomy-guided crops | `configs/pretrain/dale_ct_g1.yaml` |
| [DALE-CT-G2](https://huggingface.co/evn13/DALE-CT-G2) | Anatomy- and abnormality-guided sampling | `configs/pretrain/dale_ct_g2.yaml` |
| [DALE-CT-D1](https://huggingface.co/evn13/DALE-CT-D1) | Label-guided sampling and dense anatomy supervision | `configs/pretrain/dale_ct_d1.yaml` |
| [DALE-CT-D2](https://huggingface.co/evn13/DALE-CT-D2) | Label-guided sampling, dense anatomy supervision, and dense abnormality supervision | `configs/pretrain/dale_ct_d2.yaml` |

The weights are on the Hugging Face Hub under CC-BY-NC-SA-4.0 and load with
`timm`:

```python
import timm
model = timm.create_model("hf-hub:evn13/DALE-CT-D2", pretrained=True)
```

Inputs are axial slices in Hounsfield units, clipped to [-997, 888] and
standardized (mean -142.39, standard deviation 360.97), body-cropped and resized
to 256 x 256 (`configs/embeddings/` and `scripts/ctrate_generate_embeddings.py`).
[Finetuned DINOv2](https://huggingface.co/Kentucky-Open-Science/Finetuned-DINOv2-Chest-CT),
the continually pretrained DINOv2 baseline of the paper, is a `transformers`
model; `load_hf/dinov2_ct.py` loads it.

## Install

Python 3.12 and a CUDA build of PyTorch. `requirements.txt` is the pinned set of
packages the code imports; its first line points pip at the PyTorch CUDA 12.9
wheels:

```bash
pip install -r requirements.txt
```

`Dockerfile` describes a reference environment (an NVIDIA PyTorch base image
with Python 3.12 and unpinned packages), not the pinned set.

## Data

Paths in the configs are placeholders resolved from three environment variables
(OmegaConf `${oc.env:...}`; each falls back to a directory under the current
working directory, ignored by git). Set them before running the commands below:

```bash
export DALECT_DATA_ROOT=/path/to/datasets DALECT_OUTPUT_ROOT=/path/to/outputs DALECT_WEIGHTS_ROOT=/path/to/weights
```

| Variable | Default | Holds |
|---|---|---|
| `DALECT_DATA_ROOT` | `./datasets` | Datasets, masks, shards and label files |
| `DALECT_OUTPUT_ROOT` | `./outputs` | Training runs, features, probe results |
| `DALECT_WEIGHTS_ROOT` | `./weights` | Encoder weights used for feature extraction |

Expected layout:

```
$DALECT_DATA_ROOT/
  ctrate_train_shards/              WebDataset shards of the CT-RATE training split (pretraining)
    shards-*.tar                    scans without ReXGroundingCT masks
    rex-shards-*.tar                scans with ReXGroundingCT masks
  ctrate_train_shards_rexpos/       ReX-positive slabs, built by scripts/build_rexpos_shards.py
  CT-RATE_train_hu/<volume>.npy     one HU volume (Z, H, W) per scan, CT-RATE training split
                                    (at least the 4,942 train + val scans of the probe split)
  CT-RATE_valid_hu/<volume>.npy     the same for the CT-RATE validation split
  ctrate_probe_train_hu/            links to the 4,942 train + val scans  } built by
  ctrate_probe_test_hu/             links to the 992 test scans           } scripts/build_probe_split.py
  RAD-ChestCT/<volume>.npz          RAD-ChestCT volumes
  RAD-ChestCT/rad_labels.csv        RAD-ChestCT labels mapped to the 16 classes shared with CT-RATE
  train_predicted_labels.csv        CT-RATE abnormality labels (training split; the full file, as released)
  valid_predicted_labels.csv        CT-RATE abnormality labels (validation split)
  ReXGroundingCT/
    MLHC_dataset_version.json       finding categories per scan
    segmentations/<volume>.nii.gz   3D finding masks
  TotalSegmentator/valid/valid_<patient>/valid_<patient>_<scan>/<volume>.nii.gz
                                    TotalSegmentator "total" label maps of the validation scans
```

Each pretraining shard sample is one axial slice, keyed `<scan>_<slice index>`,
with these members:

- `npy`: the slice in Hounsfield units (float16);
- `json`: at least `z_spacing` (mm) and `rex_active_classes` (the ReX classes
  present on the slice, an empty list if none);
- `mask.png`: the TotalSegmentator label map (117 classes plus background) at
  128 x 128;
- `rex_mask.png`: the ReX masks at 128 x 128, stacked vertically, one binary
  layer per entry of `rex_active_classes` (a blank image when the list is
  empty).

The loader groups consecutive slices of a scan into 12 mm slabs. The scripts
that wrote our shards from CT-RATE are not part of this repository.

The scan lists of the probe splits (`splits/dale_ct_jmi.csv` for this paper),
the RAD-ChestCT label mapping, and the scripts that build `CT-RATE_{train,valid}_hu`
and the label files are in the
[benchmark repository](https://github.com/Kentucky-Open-Science/chest-ct-foundation-model-benchmark).
`scripts/build_ctrate_train_hu.py` converts a list of CT-RATE training
volumes to `.npy` the same way.

## Training one model

Models DALE-CT-G2, -D1 and -D2 fill 22 of the 64 slabs of each per-GPU batch
with ReX-positive slabs (slabs whose first slice lists a ReX finding). Build
those shards once from the `rex-shards-*.tar` files:

```bash
python scripts/build_rexpos_shards.py --config configs/pretrain/dale_ct_d2.yaml \
    --out_dir $DALECT_DATA_ROOT/ctrate_train_shards_rexpos
```

Then train, one process per GPU (the paper used 8 GPUs with 64 slabs each, a
global batch of 512, for 50,000 iterations):

```bash
torchrun --nproc_per_node 8 train_lejepa.py --train_config_file configs/pretrain/dale_ct_d2.yaml
```

The run writes to `$DALECT_OUTPUT_ROOT/DALE-CT-D2/`: checkpoints for resuming
(`train_checkpoints/`), encoder weights (`model_checkpoints/iter_<n>/model.safetensors`),
logs, and a `DONE` file when training completes. Starting the same command again
resumes from the latest checkpoint, using the `config.yaml` saved in the run
directory at the first launch. `examples/slurm_train.sbatch` is a template for
a SLURM cluster.

The five configs differ only in these settings (the paper's Table 1), the
auxiliary loss weight and checkpoint frequency (DALE-CT-U saved every 2,000
iterations, the others every 1,000):

| Model | `crops.guidance_mode` | `dataset.rex_per_batch` | `auxiliary` |
|---|---|---|---|
| DALE-CT-U | `none` | 0 | off |
| DALE-CT-G1 | `ts` | 0 | off |
| DALE-CT-G2 | `ts_rex` | 22 | off |
| DALE-CT-D1 | `ts_rex` | 22 | dense TotalSegmentator supervision, `aux_weight` 0.05 |
| DALE-CT-D2 | `ts_rex` | 22 | dense TotalSegmentator and ReX supervision, `aux_weight` 0.1 |

## Evaluation

### Scan-level linear probes

The CT-RATE probe split of the paper is 4,705 train / 237 val / 992 test scans,
listed in the benchmark's `splits/dale_ct_jmi.csv` (experiment
`ctrate_linear_probe`). `run_error_bars.py` does not read that file. It reads
the 4,942 train + val scans from one feature directory and the 992 test scans
from another, and takes as val every scan whose patient is among 1,000 patients
drawn with `np.random.seed(42)` from the patients of `train_label_path`, in the
order they first appear there (`dataloaders/dataloader_embeddings.py`). For the
draw to match, `train_label_path` must be the full CT-RATE training label file
as released, not a subset. RAD-ChestCT uses its own 2,286 / 984 / 360 split
(the `trn`/`val`/`tst` prefixes in `rad_labels.csv`).

0. Link the split's volumes into the two input directories of the embedding
   configs. The script first checks that the draw gives every train and val
   scan of the file the role the file gives it:

   ```bash
   python scripts/build_probe_split.py \
       --split-file splits/dale_ct_jmi.csv --experiment ctrate_linear_probe \
       --train-labels $DALECT_DATA_ROOT/train_predicted_labels.csv \
       --src-train $DALECT_DATA_ROOT/CT-RATE_train_hu --src-test $DALECT_DATA_ROOT/CT-RATE_valid_hu \
       --dst-train $DALECT_DATA_ROOT/ctrate_probe_train_hu --dst-test $DALECT_DATA_ROOT/ctrate_probe_test_hu
   ```

   With `--manifest-out <file>` instead of the four directory options, it writes
   the 4,942 train + val volume names, for `scripts/build_ctrate_train_hu.py --manifest`.

1. Extract the `[CLS]` token of every slice for each model and split. The
   weights can be the released ones (`hf download evn13/DALE-CT-D2 --local-dir
   $DALECT_WEIGHTS_ROOT/DALE-CT-D2`) or a training run's
   `model_checkpoints/iter_50000/`:

   ```bash
   for split in ctrate_train ctrate_valid rad; do
     python scripts/ctrate_generate_embeddings.py \
         --config_file configs/embeddings/dale_ct_d2_${split}.yaml
   done
   ```

   The baseline features (Finetuned DINOv2, Curia-2, COLIPRI-CRM) come from the
   benchmark repository; `configs/linear_probes.yaml` expects them under
   `$DALECT_OUTPUT_ROOT/features/<model>/`.

2. Run the probe stages of `scripts/run_error_bars.py` for each model, the three
   baselines included (`dinov2_finetuned`, `curia_2`, `colipri`): the paired
   tests below need every model's per-run results.

   ```bash
   CFG=configs/linear_probes.yaml
   M=dale_ct_d2
   # probe selection: grid over learning rate and pooling, one seed
   python scripts/run_error_bars.py --config $CFG --mode select --task ctrate --model $M
   python scripts/run_error_bars.py --config $CFG --mode select --task rad_retrained --model $M   # refit probe
   # the selected probe under probe seeds 0-4, test metrics and bootstrap intervals
   for s in 0 1 2 3 4; do
     python scripts/run_error_bars.py --config $CFG --mode variance --task ctrate --model $M --seed $s
     python scripts/run_error_bars.py --config $CFG --mode variance --task rad_retrained --model $M --seed $s
     python scripts/run_error_bars.py --config $CFG --mode frozen --model $M --seed $s   # direct transfer
   done
   # after all models: seed means and intervals
   python scripts/run_error_bars.py --config $CFG --mode aggregate
   ```

   Results go to `$DALECT_OUTPUT_ROOT/linear_probes/` (`per_run/`, `aggregate/`).
   The CT-RATE runs log `Matched 4705 / ...` (train), `Matched 237 / ...` (val)
   and `Matched 992 / ...` (test).

### Paired bootstrap tests

```bash
# the fifteen planned comparisons per setting, Holm-corrected per setting
python scripts/paired_bootstrap_deltas.py --per-run $DALECT_OUTPUT_ROOT/linear_probes/per_run \
    --out $DALECT_OUTPUT_ROOT/linear_probes/paired_planned.json
# the two added comparisons (DALE-CT-D1 minus -G1, DALE-CT-D2 minus -G2), no Holm correction;
# the paper calls them significant only when p < 0.05/17
python scripts/paired_bootstrap_deltas.py --pairs added --per-run $DALECT_OUTPUT_ROOT/linear_probes/per_run \
    --out $DALECT_OUTPUT_ROOT/linear_probes/paired_added.json
```

Every model is scored on the same 2,000 bootstrap resamples of the test scans,
so each difference is computed resample by resample.

### Slice- and patch-level probes

These probes use the 414 ReXGroundingCT-annotated scans of the CT-RATE
validation split, divided 70/10/20 by patient (seed 42).

```bash
OUT=$DALECT_OUTPUT_ROOT/dense_probes
# 1. labels on the exact view each encoder sees, and the scan list
python scripts/extract_model_comparison_groundtruth.py --output-dir $OUT/groundtruth \
    --rex-json $DALECT_DATA_ROOT/ReXGroundingCT/MLHC_dataset_version.json \
    --rex-masks-dir $DALECT_DATA_ROOT/ReXGroundingCT/segmentations \
    --hu-dir $DALECT_DATA_ROOT/CT-RATE_valid_hu \
    --totalseg-dir $DALECT_DATA_ROOT/TotalSegmentator/valid \
    --patch-slice-step 4
# 2. per model: [CLS] of every slice, patch tokens of every 4th slice, then the probes
for M in dinov2_ct dale_ct_u dale_ct_g1 dale_ct_g2 dale_ct_d1 dale_ct_d2; do
  python scripts/ctrate_generate_embeddings_model_comparison.py \
      --config configs/model_comparison/$M.yaml --model_key $M \
      --output-root $OUT/features --volume-list $OUT/groundtruth/volume_names.json \
      --patch-slice-step 4
  python scripts/run_model_comparison_probes.py --config configs/dense_probes.yaml \
      --out-root $OUT --models $M
done
# 3. the table over all models
python scripts/run_model_comparison_probes.py --config configs/dense_probes.yaml \
    --out-root $OUT --consolidate
```

Feature extraction loads the weights from the Hugging Face Hub
(`utils/hf_backbone_loader.py`).

This gives Table 4's point estimates. Its confidence intervals and paired
differences (a bootstrap over the 77 test patients, Holm-corrected over the four
comparisons of consecutive models) come from the benchmark's
`ctbench.dense.patient_bootstrap` (`configs/dense_bootstrap.yaml`), which takes
the per-row test scores of these probes:

```bash
# here: per-row test scores, <scores-dir>/<column>/<model>.npz
python scripts/export_dense_scores.py --config configs/dense_probes.yaml \
    --out-root $OUT --scores-dir $OUT/scores
# in the benchmark repository, once per column (rex_cls, rex_patch, totalseg_cls, totalseg_patch)
python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \
    --column rex_patch --scores $OUT/scores/rex_patch --out-json rex_patch.json
```

The benchmark's `ctbench.paired_tests` runs
the scan-level paired tests on the same principle as
`scripts/paired_bootstrap_deltas.py`.

### Depth-aware sampling ablation

`scripts/latent_continuity.py` computes the latent continuity score of Table 8
(mean over scans of the cosine distance between the first and last slice
embeddings divided by the sum of cosine distances between consecutive slices)
from a directory of per-slice `[CLS]` embeddings. The pretraining configs of the
two ViT-Base ablation models are not part of this repository.

## Paper tables and the code that produces them

| Paper | Script | Config |
|---|---|---|
| Table 1 (the five models) | `train_lejepa.py` | `configs/pretrain/dale_ct_*.yaml` |
| Tables 2, 3, 5, 7, 11, 12 (scan-level probes, DALE-CT rows) | `scripts/ctrate_generate_embeddings.py`, `scripts/run_error_bars.py` | `configs/embeddings/*.yaml`, `configs/linear_probes.yaml` |
| Tables 2, 3, 6, 9 (paired differences) | `scripts/paired_bootstrap_deltas.py` | reads `run_error_bars.py`'s `per_run/` |
| Table 4 (slice- and patch-level probes, point estimates) | `scripts/extract_model_comparison_groundtruth.py`, `scripts/ctrate_generate_embeddings_model_comparison.py`, `scripts/run_model_comparison_probes.py` | `configs/model_comparison/*.yaml`, `configs/dense_probes.yaml` |
| Table 4 (intervals, paired differences) | `scripts/export_dense_scores.py`, then benchmark: `ctbench.dense.patient_bootstrap` | `configs/dense_probes.yaml`; benchmark: `configs/dense_bootstrap.yaml` |
| Table 8 (latent continuity row) | `scripts/latent_continuity.py` | none |

The rows of the other encoders in Tables 5, 7, 11 and 12 come from the
benchmark repository, which runs the same probe protocol.

## Tests

CPU only, no data and no GPU:

```bash
python tests/test_training_fixes.py   # masks, guidance modes, ReX batches, aux head (2 CPU processes), checkpoints,
                                      # paired tests, aggregation, probe split, latent continuity
python tests/test_rexpos_shards.py    # build_rexpos_shards.py on synthetic shards
python tests/test_dense_probes.py     # dense-probe labels, features, probes and score export on synthetic data
```

`tests/test_dense_probes.py --real <groundtruth dir> --hu-dir ... --ts-dir ... --rex-dir ...`
also checks stored labels against the real masks.

## Repository layout

| Path | Contents |
|---|---|
| `train_lejepa.py` | Pretraining entry point |
| `lejepa_core/` | LeJEPA model, trainer, SIGReg |
| `data/`, `dataloaders/` | Guided crops and augmentation; CT-RATE WebDataset loader; embedding loaders |
| `supervised_heads/` | Auxiliary head (TotalSegmentator and ReX soft labels) |
| `models/` | ViT backbone, projector, probe pooling heads |
| `train_gridsearch.py`, `eval_rad.py` | Probe training and RAD-ChestCT label mapping used by `run_error_bars.py` |
| `scripts/` | Shard building, probe split, feature extraction, probes, score export, paired tests, latent continuity |
| `configs/` | Pretraining, embedding and probe configs; model registry (`configs/models/`) |
| `utils/` | Config loading, distributed setup, checkpointing, Hugging Face loading |
| `tests/` | CPU tests |
| `examples/slurm_train.sbatch` | SLURM template for one training run |

## Earlier checkpoints

The earlier DALE-CT-0, DALE-CT-1S, DALE-CT-1S-v2 and DALE-CT-2S checkpoints
(Kentucky-Open-Science on Hugging Face) belong to the arXiv version of this
work and are not among the five models. DALE-CT-1S-v2 was described as
TotalSegmentator-supervised, but its training run read all-zero masks. In none
of the earlier runs was the auxiliary head updated by the optimizer. Their code
and configs are at tag `arxiv-v2` of this repository.

## Citation

```bibtex
@article{damron2026dalect,
  title   = {DALE-CT: Depth-Aware 2D Slice Encoders Learn an Anatomical World Model of Chest CT},
  author  = {Damron, Evan W. and Gokmen, Mahmut S. and Klusty, Mitchell A. and
             Leach, Caroline N. and Collier, Emily B. and Bumgardner, V. K. Cody},
  journal = {arXiv preprint arXiv:2606.07775},
  year    = {2026}
}
```

## License

Code: [Apache-2.0](LICENSE). Model weights on the Hugging Face Hub:
CC-BY-NC-SA-4.0.
