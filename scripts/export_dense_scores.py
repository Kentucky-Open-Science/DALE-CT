#!/usr/bin/env python
"""Export per-row test scores of the trained dense (slice- and patch-level) probes for the
patient-level bootstrap of the benchmark repository (ctbench.dense.patient_bootstrap).

No probe is refitted and no encoder is run. For each model and column (task x probe type)
the saved probe (<probes>/<model>/<cls|patch>/best_model.pth of run_model_comparison_probes.py)
is applied to the test split, loaded exactly as the probe run loads it (load_dense_data:
test volumes of patient_splits.json in sorted order, rows in (slice, token) order, the
same crop-box and patch-slice checks). Scores are computed as the probe run scored the test
split: patch (sgd) probes with StandardizedLinearProbe in float32; CLS (l2_cv) probes with
_linear_scores in float64 from the saved weights.

Output, one directory per column with one file per model:
    <scores-dir>/<task>_<probe>/<model>.npz
        scores   float32 [rows, classes]  logits
        labels   bool    [rows, classes]  presence (coverage > 0)
        patient  str     [rows]           patient id of the row (valid_<patient>)
        classes  str     [classes]        class names, the same order in every file
Every class of the task is kept; the bootstrap picks the scored classes itself. Files are
named by the benchmark's model keys (configs/dense_bootstrap.yaml), so dinov2_ct is written
as dinov2_finetuned.

    python scripts/export_dense_scores.py --config configs/dense_probes.yaml \\
        --out-root $DALECT_OUTPUT_ROOT/dense_probes --scores-dir $DALECT_OUTPUT_ROOT/dense_probes/scores
    # then, in the benchmark repository, per column:
    python -m ctbench.dense.patient_bootstrap --config configs/dense_bootstrap.yaml \\
        --column rex_patch --scores $DALECT_OUTPUT_ROOT/dense_probes/scores/rex_patch --out-json rex_patch.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_model_comparison_probes as P  # noqa: E402

BENCHMARK_NAMES = {"dinov2_ct": "dinov2_finetuned"}  # model keys that differ in the benchmark


def patient_names(gt_root):
    """Patient ids in the index order load_dense_data uses for its patient arrays."""
    with open(os.path.join(gt_root, "patient_splits.json")) as f:
        splits = json.load(f)
    patient_of = lambda v: "_".join(v.split("_")[:2])
    return sorted({patient_of(v.replace(".nii.gz", "")) for s in ("train", "val", "test") for v in splits[s]})


@torch.no_grad()
def test_scores(state, X, method):
    if method == "l2_cv":
        return P._linear_scores(X, state["linear.weight"].t().double().contiguous().to(X.device),
                                state["linear.bias"].double().to(X.device),
                                state["mean"].to(X.device), state["std"].to(X.device))
    dim, n_cls = state["linear.weight"].shape[1], state["linear.weight"].shape[0]
    probe = P.StandardizedLinearProbe(dim, n_cls, state["mean"], state["std"]).to(X.device)
    probe.load_state_dict(state)
    return P._logits(probe, X)


def export_model(config, out_root, scores_dir, model, device, probe_types):
    paths = P._dense_paths(config, out_root)
    with open(os.path.join(paths["gt_root"], "classes.json")) as f:
        classes = json.load(f)
    names = np.array(patient_names(paths["gt_root"]))
    emb_dir = os.path.join(paths["emb_root"], model, paths["method"])
    data = P.load_dense_data(paths["gt_root"], emb_dir, config["tasks"], device,
                             threads=config.get("load_threads", 2), splits_to_load=("test",))
    te = data["test"]
    out_name = BENCHMARK_NAMES.get(model, model)
    for task in config["tasks"]:
        for pt in probe_types:
            pdir = os.path.join(paths["probes"][task], model, pt)
            state = torch.load(os.path.join(pdir, "best_model.pth"), map_location="cpu")
            with open(os.path.join(pdir, "best_metrics.json")) as f:
                saved = json.load(f)
            method = config["probe"][pt].get("method", "sgd")
            if saved.get("method", "sgd") != method:
                raise ValueError(f"{pdir}: probe method {saved.get('method', 'sgd')} differs from the config's {method}")
            X = te["X"][pt]
            if tuple(state["linear.weight"].shape) != (len(classes[task]), X.shape[1]):
                raise ValueError(f"{pdir}: probe shape {tuple(state['linear.weight'].shape)} does not fit "
                                 f"{len(classes[task])} classes x {X.shape[1]} features")
            scores = test_scores(state, X, method).float().cpu().numpy()
            labels = te[task][pt]["bin"].cpu().numpy().astype(bool)
            patient = names[te["patient"][pt].cpu().numpy()]
            if not (scores.shape == labels.shape and len(patient) == len(scores) == saved["n_test"]):
                raise ValueError(f"{model} {task} {pt}: {scores.shape} scores, {labels.shape} labels, "
                                 f"{len(patient)} patients, best_metrics n_test {saved['n_test']}")
            if not np.isfinite(scores).all():
                raise ValueError(f"{model} {task} {pt}: non-finite scores")
            odir = os.path.join(scores_dir, f"{task}_{pt}")
            os.makedirs(odir, exist_ok=True)
            path = os.path.join(odir, f"{out_name}.npz")
            tmp = f"{path}.{os.getpid()}.tmp.npz"
            np.savez(tmp, scores=np.ascontiguousarray(scores, dtype=np.float32), labels=labels,
                     patient=patient.astype(str), classes=np.array(classes[task], dtype=str))
            os.replace(tmp, path)
            print(f"  {task}_{pt}: {scores.shape[0]} rows x {scores.shape[1]} classes, "
                  f"{len(np.unique(patient))} patients -> {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export per-row test scores of the dense probes")
    ap.add_argument("--config", required=True, help="configs/dense_probes.yaml")
    ap.add_argument("--out-root", required=True, help="the --out-root of run_model_comparison_probes.py")
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--models", nargs="*", default=None, help="default: all models of the config")
    ap.add_argument("--probe-types", nargs="*", default=["cls", "patch"], choices=["cls", "patch"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args(argv)
    config = P.load_config(args.config)
    if not isinstance(config, dict):
        from omegaconf import OmegaConf
        config = OmegaConf.to_container(config, resolve=True)
    device = torch.device(args.device)
    for model in args.models or config["models"]:
        print(f"[{model}]", flush=True)
        export_model(config, args.out_root, args.scores_dir, model, device, args.probe_types)


if __name__ == "__main__":
    main()
