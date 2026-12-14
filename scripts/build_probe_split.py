#!/usr/bin/env python
"""Build the CT-RATE scan-level probe split (paper: 4,705 train / 237 val / 992 test)
from a released split file, as input directories for the embedding configs.

The probe code (dataloaders/dataloader_embeddings.py, called by run_error_bars.py)
does not read a split file. It takes
  - train and val from the files in one directory (ctrate_train): val is every scan
    of 1,000 patients drawn with np.random.seed(42) from the patients of the full
    CT-RATE training label CSV (train_predicted_labels.csv, in its own order), and
    train is every other scan present;
  - test from the files in a second directory (ctrate_valid).
So the split is set by which volumes those directories hold. This script links the
split file's train + val volumes into --dst-train and its test volumes into
--dst-test, after checking that the draw above assigns every train and val volume
of the file to the role the file gives it.

    # optional: the volume list for scripts/build_ctrate_train_hu.py --manifest
    python scripts/build_probe_split.py --split-file splits/dale_ct_jmi.csv \\
        --train-labels $DALECT_DATA_ROOT/train_predicted_labels.csv \\
        --manifest-out $DALECT_DATA_ROOT/probe_train_volumes.txt

    python scripts/build_probe_split.py --split-file splits/dale_ct_jmi.csv \\
        --train-labels $DALECT_DATA_ROOT/train_predicted_labels.csv \\
        --src-train $DALECT_DATA_ROOT/CT-RATE_train_hu --src-test $DALECT_DATA_ROOT/CT-RATE_valid_hu \\
        --dst-train $DALECT_DATA_ROOT/ctrate_probe_train_hu --dst-test $DALECT_DATA_ROOT/ctrate_probe_test_hu

Split file: CSV with a volume column (volume_id or case_id) and a role column
(train, val or test; valid / validation are read as val). If it has an experiment
column with more than one value, pick one with --experiment. Sources hold one
<volume>.npy or <volume>.npz per scan (HU volumes, or per-scan features); the
destinations get symlinks and must not hold other files.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

VAL_PATIENTS = 1000   # dataloaders/dataloader_embeddings.py: size of the val draw
SPLIT_SEED = 42       # configs/linear_probes.yaml: experiment.split_seed
ROLE_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


def patient_id(volume):
    """As dataloader_embeddings: the second '_' field of the volume name."""
    parts = volume.split("_")
    return parts[1] if len(parts) >= 2 else volume


def stem(volume):
    return str(volume).replace(".nii.gz", "")


def val_patients(train_labels_csv, seed=SPLIT_SEED, n=VAL_PATIENTS):
    """The probe validation patients, drawn exactly as _create_ctrate_datasets draws them."""
    df = pd.read_csv(train_labels_csv)
    pids = df["VolumeName"].apply(lambda x: x.split("_")[1] if len(x.split("_")) >= 2 else x)
    np.random.seed(seed)
    return set(np.random.choice(pids.unique(), size=n, replace=False)), {stem(v) for v in df["VolumeName"]}


def read_split(path, experiment=None):
    df = pd.read_csv(path)
    vol_col = next((c for c in ("volume_id", "case_id", "VolumeName") if c in df.columns), None)
    if vol_col is None or "role" not in df.columns:
        sys.exit(f"{path}: needs a volume column (volume_id, case_id or VolumeName) and a role column")
    if "experiment" in df.columns:
        if experiment:
            df = df[df["experiment"] == experiment]
        elif df["experiment"].nunique() > 1:
            sys.exit(f"{path}: several experiments ({sorted(df['experiment'].unique())}); choose one with --experiment")
    if df.empty:
        sys.exit(f"{path}: no rows" + (f" for experiment {experiment}" if experiment else ""))
    roles = df["role"].str.lower().map(ROLE_ALIASES)
    if roles.isna().any():
        sys.exit(f"{path}: unknown roles {sorted(df['role'][roles.isna()].unique())}")
    split = {"train": [], "val": [], "test": []}
    for v, r in zip(df[vol_col], roles):
        split[r].append(stem(v))
    for r, vols in split.items():
        if len(set(vols)) != len(vols):
            sys.exit(f"{path}: duplicate volumes in role {r}")
    return split


def check_draw(split, train_labels_csv):
    """Every train and val volume of the split file gets the same role from the draw."""
    val_pids, labeled = val_patients(train_labels_csv)
    missing = [v for v in split["train"] + split["val"] if v not in labeled]
    if missing:
        sys.exit(f"{len(missing)} train/val volumes are not in {train_labels_csv}, e.g. {missing[:3]}")
    wrong = [(v, r) for r in ("train", "val") for v in split[r]
             if (patient_id(v) in val_pids) != (r == "val")]
    if wrong:
        sys.exit(f"{len(wrong)} volumes get a different role from the seed-{SPLIT_SEED} validation draw than "
                 f"the split file gives them, e.g. {wrong[:3]}; use the full CT-RATE training label CSV")


def link(volumes, src, dst):
    os.makedirs(dst, exist_ok=True)
    want = set(volumes)
    extra = [f for f in os.listdir(dst) if os.path.splitext(f)[0] not in want]
    if extra:
        sys.exit(f"{dst} holds {len(extra)} files outside the split, e.g. {sorted(extra)[:3]}")
    missing = []
    for v in volumes:
        for ext in (".npy", ".npz"):
            s = os.path.join(src, v + ext)
            if os.path.exists(s):
                d = os.path.join(dst, v + ext)
                if os.path.lexists(d):
                    os.remove(d)
                os.symlink(os.path.abspath(s), d)
                break
        else:
            missing.append(v)
    if missing:
        sys.exit(f"{len(missing)} volumes have no .npy or .npz in {src}, e.g. {missing[:3]}")
    return len(volumes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--experiment", help="experiment column value, if the file holds several")
    ap.add_argument("--train-labels", required=True, help="full CT-RATE train_predicted_labels.csv")
    ap.add_argument("--manifest-out", help="write the train + val volume names, one per line, and stop")
    ap.add_argument("--src-train")
    ap.add_argument("--src-test")
    ap.add_argument("--dst-train")
    ap.add_argument("--dst-test")
    args = ap.parse_args(argv)

    split = read_split(args.split_file, args.experiment)
    check_draw(split, args.train_labels)
    print(f"split file: {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test; "
          f"the seed-{SPLIT_SEED} validation draw agrees on every train and val volume")
    if args.manifest_out:
        with open(args.manifest_out, "w") as f:
            f.write("\n".join(sorted(split["train"] + split["val"])) + "\n")
        print(f"wrote {len(split['train']) + len(split['val'])} volume names to {args.manifest_out}")
        return
    if not (args.src_train and args.src_test and args.dst_train and args.dst_test):
        ap.error("linking needs --src-train, --src-test, --dst-train and --dst-test")
    n_tr = link(split["train"] + split["val"], args.src_train, args.dst_train)
    n_te = link(split["test"], args.src_test, args.dst_test)
    print(f"linked {n_tr} train + val volumes into {args.dst_train} and {n_te} test volumes into {args.dst_test}")


if __name__ == "__main__":
    main()
