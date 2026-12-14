#!/usr/bin/env python
"""
Extract Ground-Truth Labels for the Dense (Slice- and Patch-Level) Probes.
==========================================================================

Loads ReXGroundingCT and TotalSegmentator .nii.gz masks for the 414
ReXGroundingCT-annotated scans of the CT-RATE validation split and writes
labels on the exact view each encoder sees (view-aligned).

The encoders see each slice through Cropped256Preprocessor: a body-cropped
square, roi_align-resized to 256 x 256 (then nearest-resized to 252 for patch-14
DINOv2), one crop box per chunk of 256 slices. The masks go through the same
resampling (model_comparison_view.TokenPooler with the same boxes), so token t of
the 16 x 16 (or 18 x 18) grid gets the fraction of its footprint covered by each
class.

  ReXGroundingCT: 14 finding categories (REX_CLASSES order; mask channel f is
    finding f of the JSON entry, mapped to its category).
  TotalSegmentator: the 117 classes of the TotalSegmentator v2 "total" task
    (CT-RATE ts_total, TotalSegmentator 2.7.0); column k is label ID k + 1
    (TOTALSEG_CLASSES). Background (ID 0) is not a column.

Output ({output_dir}/{rex,totalseg}/{volume_base}.npz, e.g. valid_1_a_1.npz):
    crop_boxes   [D, 4] int32    roi_align box per slice (r0, r1, c0, c1)
    patch_slices [S] int32       slices with patch labels: 0, step, 2*step, ...
    cls_g{G}     [D, C] float32  coverage of the whole view (G = 16, 18)
    patch_g{G}   [S, G*G, C] float32  coverage per token, row-major token order
Values are area fractions in [0, 1]. Probes evaluate binary presence
(coverage > 0); see run_model_comparison_probes.py.

Also writes volume_names.json, patient_splits.json (deterministic 70/10/20
patient-level split, seed 42), classes.json and gt_summary.json (which includes
the ReX finding-index check). Existing per-volume outputs are skipped (resume).

Usage:
    python scripts/extract_model_comparison_groundtruth.py \
        --output-dir $DALECT_OUTPUT_ROOT/dense_probes/groundtruth \
        --rex-json $DALECT_DATA_ROOT/ReXGroundingCT/MLHC_dataset_version.json \
        --rex-masks-dir $DALECT_DATA_ROOT/ReXGroundingCT/segmentations \
        --hu-dir $DALECT_DATA_ROOT/CT-RATE_valid_hu \
        --totalseg-dir $DALECT_DATA_ROOT/TotalSegmentator/valid
"""

import argparse
import json
import os
import re
import socket
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

# --- PATH HACK ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from model_comparison_view import (  # noqa: E402
    GRIDS, TokenPooler, patch_slice_indices, volume_crop_boxes,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REX_CLASSES = [
    "1a", "1b", "1c", "1d", "1e", "1f",
    "2a", "2b", "2c", "2d", "2e", "2f", "2g", "2h",
]

# TotalSegmentator v2 "total" task (117 classes): TOTALSEG_CLASSES[k] is label ID k + 1.
# Matches the CT-RATE ts_total masks (TotalSegmentator 2.7.0); verified on the data by
# mean HU per ID (IDs 10-14 lungs near -800 HU, vertebrae/ribs 400-600 HU, 51 heart 40 HU).
TOTALSEG_CLASSES = [
    "spleen", "kidney_right", "kidney_left", "gallbladder",
    "liver", "stomach", "pancreas", "adrenal_gland_right",
    "adrenal_gland_left", "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
    "esophagus", "trachea", "thyroid_gland", "small_bowel",
    "duodenum", "colon", "urinary_bladder", "prostate",
    "kidney_cyst_left", "kidney_cyst_right", "sacrum", "vertebrae_S1",
    "vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2",
    "vertebrae_L1", "vertebrae_T12", "vertebrae_T11", "vertebrae_T10",
    "vertebrae_T9", "vertebrae_T8", "vertebrae_T7", "vertebrae_T6",
    "vertebrae_T5", "vertebrae_T4", "vertebrae_T3", "vertebrae_T2",
    "vertebrae_T1", "vertebrae_C7", "vertebrae_C6", "vertebrae_C5",
    "vertebrae_C4", "vertebrae_C3", "vertebrae_C2", "vertebrae_C1",
    "heart", "aorta", "pulmonary_vein", "brachiocephalic_trunk",
    "subclavian_artery_right", "subclavian_artery_left", "common_carotid_artery_right",
    "common_carotid_artery_left", "brachiocephalic_vein_left",
    "brachiocephalic_vein_right", "atrial_appendage_left",
    "superior_vena_cava", "inferior_vena_cava", "portal_vein_and_splenic_vein",
    "iliac_artery_left", "iliac_artery_right", "iliac_vena_left",
    "iliac_vena_right", "humerus_left", "humerus_right", "scapula_left",
    "scapula_right", "clavicula_left", "clavicula_right", "femur_left",
    "femur_right", "hip_left", "hip_right", "spinal_cord",
    "gluteus_maximus_left", "gluteus_maximus_right", "gluteus_medius_left",
    "gluteus_medius_right", "gluteus_minimus_left", "gluteus_minimus_right",
    "autochthon_left", "autochthon_right", "iliopsoas_left", "iliopsoas_right",
    "brain", "skull",
    "rib_left_1", "rib_left_2", "rib_left_3", "rib_left_4",
    "rib_left_5", "rib_left_6", "rib_left_7", "rib_left_8",
    "rib_left_9", "rib_left_10", "rib_left_11", "rib_left_12",
    "rib_right_1", "rib_right_2", "rib_right_3", "rib_right_4",
    "rib_right_5", "rib_right_6", "rib_right_7", "rib_right_8",
    "rib_right_9", "rib_right_10", "rib_right_11", "rib_right_12",
    "sternum", "costal_cartilages",
]
NUM_TS = len(TOTALSEG_CLASSES)    # 117


# ---------------------------------------------------------------------------
# ReX Ground Truth Extraction
# ---------------------------------------------------------------------------

def _build_finding_to_class_map(rex_json_path: str) -> dict:
    """Parse MLHC_dataset_version.json to get category -> class index mapping."""
    with open(rex_json_path, "r") as f:
        metadata = json.load(f)

    cat_set = set()
    for split_key, entries in metadata.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            categories = entry.get("categories", {})
            for cat in categories.values():
                if cat is not None:
                    cat_set.add(cat)

    cat_to_idx = {sc: i for i, sc in enumerate(REX_CLASSES)}
    for cat in cat_set:
        if cat not in cat_to_idx:
            raise ValueError(f"Unknown category '{cat}' in {rex_json_path}")
    return cat_to_idx


def _get_finding_to_class_for_scan(entry: dict, cat_to_idx: dict) -> dict:
    """Map finding indices to class indices for a single scan."""
    mapping = {}
    categories = entry.get("categories", {})
    for finding_idx_str, cat in categories.items():
        if cat is not None and cat in cat_to_idx:
            mapping[int(finding_idx_str)] = cat_to_idx[cat]
    return mapping


# ---------------------------------------------------------------------------
# View-aligned ground truth
# ---------------------------------------------------------------------------

def _save_npz(path, **arrays):
    """Compressed .npz via temp file + rename; group-readable on a shared file system."""
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, path)
    os.chmod(path, 0o664)


def _view_gt_volume(job):
    """Labels of one volume on every token grid in GRIDS. Returns a summary dict."""
    vol, paths, finding_to_class, n_json, rex_pixels, step, out_dir = job
    base = vol.replace(".nii.gz", "")
    outs = {t: os.path.join(out_dir, t, base + ".npz") for t in ("rex", "totalseg")}
    if all(os.path.exists(p) for p in outs.values()):
        return {"volume": vol, "status": "exists"}
    t0 = time.time()
    try:
        hu = np.load(paths["hu"])                                       # [D, H, W], HU
        D, H, W = hu.shape
        boxes = volume_crop_boxes(hu)
        keep = patch_slice_indices(D, step)
        del hu

        ts = np.asarray(nib.load(paths["ts"]).dataobj)                  # [H, W, D]
        if ts.ndim == 4:
            ts = ts[..., 0]
        ts = np.ascontiguousarray(ts.transpose(2, 0, 1))                # [D, H, W]
        if ts.shape != (D, H, W):
            raise ValueError(f"TS mask {ts.shape} != CT {(D, H, W)}")
        if ts.min() < 0 or ts.max() > NUM_TS:
            raise ValueError(f"TS label IDs outside 0..{NUM_TS}: {ts.min()}..{ts.max()}")

        rex = np.asarray(nib.load(paths["rex"]).dataobj)                # [F, H, W, D]
        if rex.ndim != 4 or rex.shape[1:] != (H, W, D):
            raise ValueError(f"ReX mask {rex.shape} != (F, {H}, {W}, {D})")
        n_findings = rex.shape[0]
        # ReX indexing check: mask channel f must be JSON finding f (same voxel count).
        pixel_mismatch = [f for f in range(n_findings) if str(f) in rex_pixels
                          and int(np.count_nonzero(rex[f])) != int(rex_pixels[str(f)])]
        rex_masks = {}                                                  # class -> [D, H, W] bool
        for f, c in finding_to_class.items():
            if f < n_findings:
                m = rex[f] > 0
                rex_masks[c] = m if c not in rex_masks else (rex_masks[c] | m)
        del rex
        rex_masks = {c: np.ascontiguousarray(m.transpose(2, 0, 1)) for c, m in rex_masks.items()}

        poolers = {}
        res = {"rex": {}, "totalseg": {}}
        for grid in GRIDS:
            T = grid * grid
            ts_cov = np.zeros((D, T, NUM_TS), np.float32)
            rex_cov = np.zeros((D, T, len(REX_CLASSES)), np.float32)
            for d in range(D):
                key = (tuple(boxes[d]), grid)
                if key not in poolers:
                    poolers[key] = TokenPooler(boxes[d], (H, W), grid)
                pool = poolers[key]
                if ts[d].any():
                    ts_cov[d] = pool.classes(ts[d], NUM_TS)
                for c, m in rex_masks.items():
                    if m[d].any():
                        rex_cov[d, :, c] = pool.binary(m[d])
            for task, cov in (("totalseg", ts_cov), ("rex", rex_cov)):
                res[task][f"cls_g{grid}"] = cov.mean(axis=1)
                res[task][f"patch_g{grid}"] = cov[keep]
        for task in ("rex", "totalseg"):
            _save_npz(outs[task], crop_boxes=boxes, patch_slices=keep, **res[task])
        return {"volume": vol, "status": "ok", "slices": int(D), "patch_slices": int(len(keep)),
                "shape": [int(H), int(W)], "n_findings": int(n_findings),
                "n_findings_json": n_json, "pixel_mismatch": pixel_mismatch,
                "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # report and continue; the summary lists failures
        return {"volume": vol, "status": f"error: {type(e).__name__}: {e}"}


def _init_worker():
    import torch
    torch.set_num_threads(1)


def extract_view_groundtruth(volume_names, hu_dir, totalseg_dir, rex_json_path,
                             rex_masks_dir, output_dir, patch_slice_step, workers):
    """View-aligned ReX + TS labels for every volume (see the module docstring)."""
    for task in ("rex", "totalseg"):
        os.makedirs(os.path.join(output_dir, task), exist_ok=True)
    cat_to_idx = _build_finding_to_class_map(rex_json_path)
    with open(rex_json_path, "r") as f:
        metadata = json.load(f)
    entries = {e["name"]: e for v in metadata.values() if isinstance(v, list) for e in v}

    jobs = []
    for vol in volume_names:
        base = vol.replace(".nii.gz", "")
        _, pid, scan, _ = base.split("_")[:4]
        entry = entries[vol]
        jobs.append((vol, {
            "hu": os.path.join(hu_dir, base + ".npy"),
            "ts": os.path.join(totalseg_dir, f"valid_{pid}", f"valid_{pid}_{scan}", vol),
            "rex": os.path.join(rex_masks_dir, vol),
        }, _get_finding_to_class_for_scan(entry, cat_to_idx), len(entry.get("categories", {})),
            entry.get("pixels", {}), patch_slice_step, output_dir))

    results = []
    with Pool(workers, initializer=_init_worker) as pool:
        for r in tqdm(pool.imap_unordered(_view_gt_volume, jobs), total=len(jobs),
                      desc="View-aligned ground truth"):
            results.append(r)
            if r["status"] not in ("ok", "exists"):
                print(f"  {r['volume']}: {r['status']}", flush=True)

    ok = [r for r in results if r["status"] == "ok"]
    summary = {
        "n_volumes": len(volume_names),
        "n_written": len(ok),
        "n_existing": sum(r["status"] == "exists" for r in results),
        "failed": {r["volume"]: r["status"] for r in results if r["status"] not in ("ok", "exists")},
        "rex_pixel_count_mismatch": {r["volume"]: r["pixel_mismatch"] for r in ok if r["pixel_mismatch"]},
        "rex_finding_count_mismatch": {r["volume"]: [r["n_findings"], r["n_findings_json"]]
                                       for r in ok if r["n_findings"] != r["n_findings_json"]},
        "slices_written": sum(r["slices"] for r in ok),
        "patch_slices_written": sum(r["patch_slices"] for r in ok),
        "patch_slice_step": patch_slice_step,
        "grids": {str(g): {"view": v, "patch": p} for g, (v, p) in GRIDS.items()},
        "per_volume": sorted(ok, key=lambda r: r["volume"]),
    }
    path = os.path.join(output_dir, "gt_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    os.chmod(path, 0o664)
    print(f"[view GT] written {summary['n_written']}, existing {summary['n_existing']}, "
          f"failed {len(summary['failed'])}; ReX pixel-count mismatches: "
          f"{len(summary['rex_pixel_count_mismatch'])}, finding-count mismatches: "
          f"{len(summary['rex_finding_count_mismatch'])}")
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _get_rex_validation_volumes(rex_json_path: str) -> list:
    """
    Extract all volume names from the ReXGroundingCT JSON that belong to
    the 'valid' split. These are the only scans with ReX annotations.

    Returns:
        List of volume name strings (e.g., 'valid_1_a_1.nii.gz').
    """
    with open(rex_json_path, "r") as f:
        metadata = json.load(f)

    volume_names = []
    for split_key, entries in metadata.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            name = entry.get("name", "")
            # Only include validation-split volumes
            if name.startswith("valid_"):
                volume_names.append(name)

    # Deduplicate (same volume may appear under multiple split keys)
    volume_names = sorted(set(volume_names))
    return volume_names


def main():
    parser = argparse.ArgumentParser(
        description="Extract view-aligned ground-truth labels for the model comparison study"
    )
    parser.add_argument(
        "--output-dir", type=str,
        required=True,
        help="Output directory for ground truth .npz files"
    )
    parser.add_argument(
        "--rex-json", type=str,
        required=True,
        help="ReXGroundingCT dataset JSON (MLHC_dataset_version.json: finding categories per scan)"
    )
    parser.add_argument(
        "--rex-masks-dir", type=str,
        required=True,
        help="Directory containing ReX segmentation masks"
    )
    parser.add_argument(
        "--hu-dir", type=str,
        required=True,
        help="HU .npy volumes the encoders read (crop boxes are computed from these)"
    )
    parser.add_argument(
        "--totalseg-dir", type=str,
        required=True,
        help="Directory containing TotalSegmentator segmentations"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for train/val/test split"
    )
    parser.add_argument(
        "--patch-slice-step", type=int, default=4,
        help="Patch labels for every N-th slice (must match the embedding --patch-slice-step)"
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="Worker processes (one volume each)"
    )
    parser.add_argument(
        "--limit-per-split", type=int, default=None,
        help="Tests only: process the first N volumes of each split"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Get ReX-annotated validation volumes ---
    # These are the only scans with ReXGroundingCT annotations.
    # We use them as the canonical volume list for everything.
    print(f"Loading ReX validation volumes from {args.rex_json}...")
    volume_names = _get_rex_validation_volumes(args.rex_json)
    print(f"Found {len(volume_names)} ReX-annotated validation volumes")

    # --- Patient-level train/val/test split (70/10/20) ---
    # Extract patient ID from volume name: e.g., "valid_1_a_1.nii.gz" -> "1"
    def _extract_patient_id(vol_name):
        base = vol_name.replace(".nii.gz", "").replace(".npy", "")
        parts = base.split("_")
        if len(parts) >= 2:
            return parts[1]  # patient ID is the second component
        return base  # fallback: use entire name

    # Group volumes by patient ID
    patient_to_volumes = {}
    for vn in volume_names:
        pid = _extract_patient_id(vn)
        patient_to_volumes.setdefault(pid, []).append(vn)

    unique_patients = sorted(patient_to_volumes.keys())
    print(f"Found {len(unique_patients)} unique patients across {len(volume_names)} volumes")

    # Deterministic split: 70% train, 10% val, 20% test
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(unique_patients))
    n_train = int(len(unique_patients) * 0.7)
    n_val = int(len(unique_patients) * 0.1)

    train_pids = set(unique_patients[i] for i in perm[:n_train])
    val_pids = set(unique_patients[i] for i in perm[n_train:n_train + n_val])
    test_pids = set(unique_patients[i] for i in perm[n_train + n_val:])

    # Build volume-level split assignments
    split_assignments = {"train": [], "val": [], "test": []}
    for pid, vols in patient_to_volumes.items():
        if pid in train_pids:
            split_assignments["train"].extend(vols)
        elif pid in val_pids:
            split_assignments["val"].extend(vols)
        else:
            split_assignments["test"].extend(vols)

    split_path = os.path.join(args.output_dir, "patient_splits.json")
    with open(split_path, "w") as f:
        json.dump(split_assignments, f, indent=2)
    print(f"Saved patient-level splits to {split_path}")
    print(f"  Train: {len(split_assignments['train'])} volumes ({len(train_pids)} patients)")
    print(f"  Val:   {len(split_assignments['val'])} volumes ({len(val_pids)} patients)")
    print(f"  Test:  {len(split_assignments['test'])} volumes ({len(test_pids)} patients)")

    if args.limit_per_split:
        volume_names = sorted(v for s in ("train", "val", "test")
                              for v in sorted(split_assignments[s])[:args.limit_per_split])
        print(f"--limit-per-split {args.limit_per_split}: {len(volume_names)} volumes")

    # Volume list read by the embedding script (--volume-list)
    vol_list_path = os.path.join(args.output_dir, "volume_names.json")
    with open(vol_list_path, "w") as f:
        json.dump(volume_names, f, indent=2)
    with open(os.path.join(args.output_dir, "classes.json"), "w") as f:
        json.dump({"rex": REX_CLASSES, "totalseg": TOTALSEG_CLASSES,
                   "totalseg_label_ids": list(range(1, NUM_TS + 1))}, f, indent=1)
    for name in ("patient_splits.json", "volume_names.json", "classes.json"):
        os.chmod(os.path.join(args.output_dir, name), 0o664)

    print("\n" + "=" * 60)
    print(f"View-aligned ReX + TotalSegmentator labels, grids {sorted(GRIDS)}, "
          f"patch labels every {args.patch_slice_step} slices, {args.workers} workers")
    print("=" * 60)
    summary = extract_view_groundtruth(
        volume_names=volume_names,
        hu_dir=args.hu_dir,
        totalseg_dir=args.totalseg_dir,
        rex_json_path=args.rex_json,
        rex_masks_dir=args.rex_masks_dir,
        output_dir=args.output_dir,
        patch_slice_step=args.patch_slice_step,
        workers=args.workers,
    )
    if summary["failed"]:
        sys.exit(f"{len(summary['failed'])} volumes failed; see gt_summary.json")
    print("\nDone!")


if __name__ == "__main__":
    main()
