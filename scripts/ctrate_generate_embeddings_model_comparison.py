#!/usr/bin/env python
"""
Model Comparison Study: Multi-Model Embedding Generation (Validation Split).
============================================================================

Generates CLS + patch token embeddings for a single backbone on the
ReXGroundingCT-annotated validation scans (414 volumes) using the
cropped_256 preprocessing.

One preprocessing method (cropped_256) on one model, specified via --model_key.

Each volume's embeddings are saved as a single .npz:
    {output_root}/{model_key}/cropped_256/{volume_name}.npz

Keys in the .npz:
    - 'cls':  [D, embed_dim] float32  (CLS token per slice)
    - 'patch': [D, N_patches, embed_dim] float32  (patch tokens per slice)

With --patch-slice-step N (the dense-probe format, matching the view-aligned ground
truth of extract_model_comparison_groundtruth.py), the .npz is uncompressed float16:
    - 'cls':          [D, embed_dim]           CLS token of every slice
    - 'patch':        [S, N_patches, embed_dim] patch tokens of slices 0, N, 2N, ...
    - 'patch_slices': [S] int32                 those slice indices
    - 'crop_boxes':   [D, 4] int32              roi_align box (r0, r1, c0, c1) per slice

Usage:
    python scripts/ctrate_generate_embeddings_model_comparison.py \
        --config configs/model_comparison/dale_ct_d2.yaml \
        --model_key dale_ct_d2 --patch-slice-step 4
"""

import argparse
import json
import logging
import os
import socket
import sys

import numpy as np
import torch
from tqdm import tqdm

# --- PATH HACK ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from dataloaders.datasetloader_ctrate_multiscale import (
    CTMultiScaleDataset,
    get_npy_validation_dataset,
)
from utils.config import load_config
from utils.hf_backbone_loader import (
    load_backbone,
    extract_cls_token,
    extract_patch_tokens,
    BACKBONE_SPECS,
)
# Cropped256Preprocessor lives in model_comparison_view.py (shared with the
# ground-truth script) and is re-exported here for scripts/dense_*_extract.py.
from model_comparison_view import CHUNK, Cropped256Preprocessor, patch_slice_indices  # noqa: E402,F401

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def _save_npz(path, compressed, **arrays):
    """Write via temp file + rename (no partial files) and keep it group-readable."""
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        (np.savez_compressed if compressed else np.savez)(fh, **arrays)
    os.replace(tmp, path)
    os.chmod(path, 0o664)


@torch.no_grad()
def _validate_npz(save_path, expected_keys=('cls', 'patch'), read_arrays=True):
    """
    Validate that an .npz file is complete and not corrupt.

    Returns True if the file exists, can be loaded, and contains all
    expected keys with non-empty arrays. Returns False (and deletes
    the file) if the file is missing, corrupt, or incomplete.
    read_arrays=False only checks the keys (files written by _save_npz are
    complete by construction).
    """
    if not os.path.exists(save_path):
        return False
    try:
        data = np.load(save_path, allow_pickle=False)
        if not read_arrays:
            missing = [k for k in expected_keys if k not in data.files]
            data.close()
            if missing:
                logger.warning("Incomplete .npz (missing %s): %s -- re-processing", missing, save_path)
                os.remove(save_path)
            return not missing
        for key in expected_keys:
            if key not in data:
                logger.warning(
                    "Corrupt .npz (missing key '%s'): %s -- deleting and re-processing",
                    key, save_path
                )
                data.close()
                os.remove(save_path)
                return False
            arr = data[key]
            if not isinstance(arr, np.ndarray) or arr.size == 0:
                logger.warning(
                    "Corrupt .npz (empty/invalid '%s'): %s -- deleting and re-processing",
                    key, save_path
                )
                data.close()
                os.remove(save_path)
                return False
        data.close()
        return True
    except Exception as e:
        logger.warning(
            "Corrupt .npz (%s): %s -- deleting and re-processing",
            e, save_path
        )
        try:
            os.remove(save_path)
        except OSError:
            pass
        return False


@torch.no_grad()
def run_embedding_extraction(model, model_spec, dataloader, output_dir,
                              slice_batch_size=256, patch_aligned_target=None, cls_only=False,
                              patch_slice_step=None):
    """
    Extract CLS + patch token embeddings for all volumes.

    Saves: {output_dir}/{volume_name}.npz with keys 'cls' and 'patch'.

    Args:
        patch_aligned_target: If set, the preprocessor will do a second
            nearest-neighbor resize to this size to ensure divisibility
            by the model's patch_size (e.g., 252 for patch_size=14).
        cls_only: save only the 'cls' key (enough for [CLS] probes).
        patch_slice_step: dense-probe format (see the module docstring): patch
            tokens for every N-th slice only, float16, plus 'patch_slices' and
            'crop_boxes'. slice_batch_size must stay 256 (model_comparison_view.CHUNK)
            for the boxes to match the ground truth; the probe loader checks them.
    """
    model.eval()
    device = next(model.parameters()).device

    backbone_type = model_spec["backbone_type"]
    num_register_tokens = model_spec["num_register_tokens"]
    embed_dim = model_spec["embed_dim"]

    # Normalization is read from the spec (clip_min/clip_max/mean_hu/std_hu); the
    # defaults are the pretraining constants.
    clip_min = model_spec.get("clip_min", -997.0)
    clip_max = model_spec.get("clip_max", 888.0)
    mean_hu = model_spec.get("mean_hu", -142.39)
    std_hu = model_spec.get("std_hu", 360.97)
    preprocessor = Cropped256Preprocessor(
        clip_min=clip_min, clip_max=clip_max, mean_hu=mean_hu, std_hu=std_hu
    )
    logger.info(
        f"Preprocessor norm (model={model_spec.get('display_name', '?')}): "
        f"clip[{clip_min}, {clip_max}] mean_hu={mean_hu} std_hu={std_hu}"
    )

    os.makedirs(output_dir, exist_ok=True)
    if cls_only:
        expected = ('cls',)
    elif patch_slice_step:
        expected = ('cls', 'patch', 'patch_slices', 'crop_boxes')
    else:
        expected = ('cls', 'patch')

    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        volumes, labels, filenames = batch
        filename = filenames[0]
        base_name = os.path.splitext(filename)[0]

        save_path = os.path.join(output_dir, f"{base_name}.npz")
        if _validate_npz(save_path, expected, read_arrays=not patch_slice_step):
            continue

        raw_volume = volumes.squeeze(0)  # (D, H, W) or (D, 1, H, W)
        if raw_volume.ndim == 3 and raw_volume.shape[1] != raw_volume.shape[2]:
            raw_volume = raw_volume.unsqueeze(1)
        elif raw_volume.ndim == 3:
            raw_volume = raw_volume.unsqueeze(1)

        num_slices = raw_volume.shape[0]
        keep = patch_slice_indices(num_slices, patch_slice_step) if patch_slice_step else None

        all_cls = []
        all_patch = []
        all_boxes = []

        for i in range(0, num_slices, slice_batch_size):
            end_idx = min(i + slice_batch_size, num_slices)
            slice_chunk = raw_volume[i:end_idx].to(device)

            # Preprocess: cropped_256 (with optional patch-aligned resize)
            processed, box = preprocessor.process(
                slice_chunk, target_size=256,
                patch_aligned_target=patch_aligned_target,
                return_box=True,
            )
            all_boxes.append(np.tile(np.asarray(box, np.int32), (end_idx - i, 1)))

            # Extract CLS token
            cls_tokens = extract_cls_token(
                model, processed, backbone_type, num_register_tokens
            )  # [B, embed_dim]

            all_cls.append(cls_tokens.cpu().numpy())
            if cls_only:
                continue

            if keep is not None:  # patch tokens only for this chunk's kept slices
                sel = keep[(keep >= i) & (keep < end_idx)] - i
                if len(sel) == 0:
                    continue
                processed = processed[torch.from_numpy(sel).to(device)]

            # Extract patch tokens
            patch_tokens = extract_patch_tokens(
                model, processed, backbone_type, num_register_tokens
            )  # [B, N_patches, embed_dim]
            all_patch.append(patch_tokens.cpu().numpy())

        cls_array = np.concatenate(all_cls, axis=0)  # [D, embed_dim]
        if cls_only:
            _save_npz(save_path, compressed=True, cls=cls_array)
            continue
        patch_array = np.concatenate(all_patch, axis=0)  # [D or S, N_patches, embed_dim]

        if patch_slice_step:
            _save_npz(save_path, compressed=False,
                      cls=cls_array.astype(np.float16), patch=patch_array.astype(np.float16),
                      patch_slices=keep, crop_boxes=np.concatenate(all_boxes, axis=0))
        else:
            _save_npz(save_path, compressed=True, cls=cls_array, patch=patch_array)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate CLS + patch embeddings for model comparison study"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to configs/model_comparison/<model>.yaml"
    )
    parser.add_argument(
        "--model_key", type=str, required=True,
        choices=list(BACKBONE_SPECS),
        help="Which backbone to use"
    )
    parser.add_argument(
        "--slice-batch-size", type=int, default=256,
        help="Number of slices to process at once"
    )
    parser.add_argument(
        "--cls-only", action="store_true",
        help="Save only CLS tokens (for [CLS] probes; skips the large patch arrays)"
    )
    parser.add_argument(
        "--patch-slice-step", type=int, default=None,
        help="Dense-probe format: patch tokens for every N-th slice, float16, with "
             "patch_slices and crop_boxes (match the ground truth's --patch-slice-step)"
    )
    parser.add_argument(
        "--output-root", type=str, default=None,
        help="Override output_folders.main_output from the config"
    )
    parser.add_argument(
        "--volume-list", type=str, default=None,
        help="Override volume_list from the config (e.g. the ground truth's volume_names.json)"
    )
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help="Override validation.num_workers (dataloader processes reading the HU volumes)"
    )
    args = parser.parse_args()
    if args.cls_only and args.patch_slice_step:
        parser.error("--cls-only and --patch-slice-step are exclusive")
    if args.patch_slice_step and args.slice_batch_size != CHUNK:
        parser.error(f"--patch-slice-step needs --slice-batch-size {CHUNK}: the crop box is "
                     f"computed per {CHUNK}-slice chunk, as in the ground truth")

    config = load_config(config_name=args.config)
    model_key = args.model_key

    logger.info(f"Model: {model_key}")
    logger.info(f"Config: {args.config}")

    # Load backbone from HuggingFace
    model, model_spec = load_backbone(model_key)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Load the ReX-annotated volume list (generated by extract_model_comparison_groundtruth.py)
    volume_names_path = args.volume_list or config.volume_list
    logger.info(f"Loading volume list from {volume_names_path}...")
    with open(volume_names_path, "r") as f:
        volume_names = json.load(f)
    logger.info(f"Loaded {len(volume_names)} ReX-annotated validation volumes")

    # Load dataset
    data_dir = config.validation.data_dir
    label_csv = getattr(config.validation, 'label_csv', None)

    ds = get_npy_validation_dataset(
        config, data_dir, label_csv,
        max_patients=len(volume_names),
        allowed_volume_names=volume_names
    )

    from torch.utils.data import DataLoader
    dataloader = DataLoader(
        ds, batch_size=1, shuffle=False,
        num_workers=args.num_workers if args.num_workers is not None else getattr(config.validation, 'num_workers', 4),
        pin_memory=True,
    )

    # Output directory
    output_root = args.output_root or config.output_folders.main_output
    output_dir = os.path.join(output_root, model_key, "cropped_256")
    logger.info(f"Output directory: {output_dir}")

    # Read patch_aligned_target from config (if present)
    # For patch_size=14 models, this is 252 (floor(256/14)*14)
    # For patch_size=16 models, this is None (256 is already divisible by 16)
    patch_aligned_target = None
    if hasattr(config, 'methods') and hasattr(config.methods, 'cropped_256'):
        patch_aligned_target = getattr(config.methods.cropped_256, 'patch_aligned_target', None)
    if patch_aligned_target is not None:
        logger.info(f"Patch-aligned resize target: {patch_aligned_target} "
                     f"(model patch_size={model_spec['patch_size']})")

    # Run extraction
    run_embedding_extraction(
        model=model,
        model_spec=model_spec,
        dataloader=dataloader,
        output_dir=output_dir,
        slice_batch_size=args.slice_batch_size,
        patch_aligned_target=patch_aligned_target,
        cls_only=args.cls_only,
        patch_slice_step=args.patch_slice_step,
    )

    logger.info("Done!")


if __name__ == "__main__":
    main()
