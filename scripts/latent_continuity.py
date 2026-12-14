#!/usr/bin/env python
"""Latent continuity score of per-slice embeddings (paper: Sec. 4.3, Table 8).

For one scan with slice embeddings e_1..e_D (in stored slice order), the score is the
cosine distance between the first and last slice embeddings divided by the sum of
cosine distances between consecutive slices. Higher is smoother; because cosine
distance violates the triangle inequality, the score can exceed 1. The reported value
is the mean over scans. Scans with fewer than --min-slices slices are skipped.

Input: a directory with one (num_slices, dim) .npy of [CLS] embeddings per scan, as
written by scripts/ctrate_generate_embeddings.py. With --labels-csv, only the scans
listed in its VolumeName column are scored (in that order); otherwise every .npy.

    python scripts/latent_continuity.py --embeddings-dir <dir> \\
        [--labels-csv $DALECT_DATA_ROOT/valid_predicted_labels.csv] [--out-json scores.json]
"""
import argparse
import glob
import json
import os

import numpy as np

MIN_SLICES = 16


def continuity(e):
    """Cosine latent continuity of one scan's (num_slices, dim) embeddings."""
    e = e.astype(np.float64)
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    cs = (e @ e.T) / (np.linalg.norm(e, axis=1)[:, None] * np.linalg.norm(e, axis=1)[None, :] + 1e-12)
    np.fill_diagonal(cs, 1.0)
    consec = (1.0 - cs[range(len(e) - 1), range(1, len(e))]).sum()
    return float((1.0 - cs[0, -1]) / (consec + 1e-12))


def load_scans(emb_dir, labels_csv=None, min_slices=MIN_SLICES):
    if labels_csv:
        import pandas as pd
        names = [v.replace(".nii.gz", "") for v in pd.read_csv(labels_csv)["VolumeName"]]
        paths = [os.path.join(emb_dir, n + ".npy") for n in names]
    else:
        paths = sorted(glob.glob(os.path.join(emb_dir, "*.npy")))
    scans = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        a = np.load(p)
        if a.ndim == 3:  # (slices, views, dim): the first view
            a = a[:, 0, :]
        if a.ndim == 2 and a.shape[0] >= min_slices:
            scans[os.path.basename(p)[:-4]] = a
    return scans


def main(argv=None):
    ap = argparse.ArgumentParser(description="Latent continuity score of per-slice embeddings")
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--labels-csv", help="score only the scans in its VolumeName column")
    ap.add_argument("--min-slices", type=int, default=MIN_SLICES)
    ap.add_argument("--out-json", help="write the per-scan scores and the mean")
    args = ap.parse_args(argv)
    scans = load_scans(args.embeddings_dir, args.labels_csv, args.min_slices)
    if not scans:
        raise SystemExit(f"no scans with >= {args.min_slices} slices in {args.embeddings_dir}")
    per_scan = {k: continuity(v) for k, v in scans.items()}
    mean = float(np.mean(list(per_scan.values())))
    print(f"latent continuity: mean {mean:.4f} over {len(per_scan)} scans (>= {args.min_slices} slices)")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"mean": mean, "n_scans": len(per_scan), "min_slices": args.min_slices,
                       "per_scan": per_scan}, f, indent=1)
    return mean


if __name__ == "__main__":
    main()
