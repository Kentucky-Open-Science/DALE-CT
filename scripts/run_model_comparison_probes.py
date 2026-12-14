#!/usr/bin/env python
"""
Slice-level and patch-level linear probes on frozen encoders (paper: Sec. 4.1.1,
Appendix C).
=====================================================================

Reads the view-aligned ground truth of extract_model_comparison_groundtruth.py and
the features of ctrate_generate_embeddings_model_comparison.py --patch-slice-step,
fits ReXGroundingCT and TotalSegmentator probes on the [CLS] token of every slice
and on the patch tokens of every Nth slice, and writes one best_metrics.json per
(task, model, probe type); --consolidate writes the table (json, csv, markdown).
The protocol is set by configs/dense_probes.yaml (see the section header below).

Usage:
  # one model: ReX and TotalSegmentator probes, [CLS] and patch
  python scripts/run_model_comparison_probes.py --config configs/dense_probes.yaml \
      --out-root $DALECT_OUTPUT_ROOT/dense_probes --models dale_ct_d2

  # the table over every model with results
  python scripts/run_model_comparison_probes.py --config configs/dense_probes.yaml \
      --out-root $DALECT_OUTPUT_ROOT/dense_probes --consolidate
"""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# --- PATH HACK ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path):
    """Load YAML config. Tries OmegaConf first, falls back to PyYAML."""
    try:
        from omegaconf import OmegaConf
        return OmegaConf.load(path)
    except ImportError:
        import yaml
        with open(path, "r") as f:
            return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dense probe protocols v4/v5: view-aligned labels, standardized features
# ---------------------------------------------------------------------------
#
# Selected by `protocol: dense_v4 | dense_v5` in the config
# (configs/dense_probes.yaml uses dense_v5). Inputs:
# the view-aligned ground truth of extract_model_comparison_groundtruth.py and the
# features of ctrate_generate_embeddings_model_comparison.py --patch-slice-step. The
# loader checks that both carry the same crop box for every slice and the same patch
# slices.
#
# One protocol for every model; the probe method is set per probe type
# (probe.<cls|patch>.method):
#   sgd (v4; v5 patch probes):
#   * features standardized with train-split mean/std (folded into the saved probe);
#   * one linear layer, BCE, AdamW (no weight decay), 1-epoch linear warmup, cosine
#     decay; zero weights, bias at the logit of the mean train target;
#   * learning-rate grid from the config; the (LR, epoch) with the best validation
#     macro AUPRC is selected and evaluated once on test;
#   * the selected LR is retrained for plateau_check_factor x the epochs and the
#     change in validation AUPRC is recorded (plateau evidence).
#   l2_cv (v5 CLS probes):
#   * one-vs-rest logistic regression with an L2 penalty lambda/2 ||W||^2 (bias not
#     penalized) on standardized features, solved to convergence by full-batch L-BFGS:
#     a convex problem, so the probe depends on no seed, epoch or learning rate;
#   * lambda chosen from the config grid by patient-grouped k-fold cross-validation
#     over train + val (macro AUPRC of the pooled out-of-fold scores), among the lambdas
#     whose k CV fits all reached the gradient tolerance (the others are recorded as
#     excluded), then refit on train + val (which must converge) and evaluated once on
#     test.
#   Why (v5): ReX findings sit in few patients, and slices of one scan share most of
#   their CLS features, so an SGD probe memorizes training scans within an epoch and
#   validation on 47 scans selected (LR, epoch) by noise (test AUROC 0.61-0.78 over
#   seeds for one model).
# Targets: TotalSegmentator coverage fractions, ReX binary presence. Evaluation,
# both tasks: a token (or slice) is positive for a class if its coverage is > 0;
# macro AUROC/AUPRC over the classes with >= min_positive_patients distinct positive
# patients (v5; v4: >= min_positive_samples positive rows) and at least one negative
# in the evaluated rows: the pooled train + val rows for the l2_cv lambda selection
# (out-of-fold scores), the val rows for the sgd (LR, epoch) selection, the test rows
# for test. Ranking uses logits (sigmoid saturates to ties in float32).
# Inputs must be complete: every split volume of the label set needs features and
# labels. Consolidation refuses l2_cv cells not converged at the selected lambda and
# columns whose models differ in volumes or test rows; a column's test macros are taken
# over the classes every model in it evaluates (DINOv2's 252 view has its own labels),
# with the dropped classes listed, so only a consolidation over the final model set
# gives final numbers.

class StandardizedLinearProbe(nn.Module):
    """Linear layer on features standardized with train-split statistics."""

    def __init__(self, input_dim, num_classes, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("std", std.float().clone())
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear((x.float() - self.mean) / self.std)


def binary_ap_auroc(scores, labels):
    """(AP, ROC AUC) of one class, as sklearn's average_precision_score and
    roc_auc_score (tied scores form one threshold). scores [N] float, labels [N] bool."""
    order = torch.argsort(scores, descending=True)
    s = scores[order]
    tps = torch.cumsum(labels[order].double(), 0)
    fps = torch.arange(1, len(s) + 1, device=s.device, dtype=torch.float64) - tps
    last = torch.ones_like(s, dtype=torch.bool)
    last[:-1] = s[1:] != s[:-1]
    tps, fps = tps[last], fps[last]
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    ap = torch.sum(torch.diff(recall, prepend=recall.new_zeros(1)) * precision)
    tpr = torch.cat([tps.new_zeros(1), tps / tps[-1]])
    fpr = torch.cat([fps.new_zeros(1), fps / fps[-1]])
    return float(ap), float(torch.trapezoid(tpr, fpr))


def _valid_classes(y_bin, min_pos):
    pos = y_bin.sum(0)
    return (pos >= min_pos) & (pos < y_bin.shape[0])


def _valid_classes_patients(y_bin, patient, min_pat):
    """Classes with >= min_pat distinct positive patients and >= 1 negative row."""
    valid = torch.zeros(y_bin.shape[1], dtype=torch.bool, device=y_bin.device)
    for c in range(y_bin.shape[1]):
        col = y_bin[:, c]
        valid[c] = bool((~col).any()) and torch.unique(patient[col]).numel() >= min_pat
    return valid


def _class_rule(pcfg):
    if pcfg.get("min_positive_patients"):
        return f">= {pcfg['min_positive_patients']} positive patients and >= 1 negative"
    return f">= {pcfg.get('min_positive_samples', 5)} positive rows and >= 1 negative"


def _class_validity(y_bin, patient, pcfg):
    """Classes evaluated on a set of rows (y_bin, patient): by the configured rule (see
    _class_rule), counted on exactly those rows: pooled train + val for the l2_cv CV
    selection, val for the sgd selection, test for test."""
    if pcfg.get("min_positive_patients"):
        return _valid_classes_patients(y_bin, patient, int(pcfg["min_positive_patients"]))
    return _valid_classes(y_bin, pcfg.get("min_positive_samples", 5))


@torch.no_grad()
def _logits(model, X, batch=65536):
    model.eval()
    out = torch.empty((X.shape[0], model.linear.out_features), device=X.device)
    for i in range(0, X.shape[0], batch):
        out[i:i + batch] = model(X[i:i + batch])
    model.train()
    return out


def _macro_auprc(scores, y_bin, valid, chunk=32):
    """Mean AP over the valid columns, as binary_ap_auroc, sorting `chunk` columns at a time.
    AP = sum over distinct-score thresholds of (recall gain) x precision."""
    cols = torch.nonzero(valid).flatten()
    if len(cols) == 0:
        return 0.0
    rank = torch.arange(1, scores.shape[0] + 1, device=scores.device, dtype=torch.float64)[:, None]
    aps = []
    for i in range(0, len(cols), chunk):
        c = cols[i:i + chunk]
        s, order = torch.sort(scores[:, c], dim=0, descending=True)
        tps = torch.cumsum(torch.gather(y_bin[:, c], 0, order).double(), 0)
        last = torch.ones_like(s, dtype=torch.bool)          # last row of each tied-score group
        last[:-1] = s[1:] != s[:-1]
        at_last = torch.where(last, tps, torch.zeros_like(tps))
        prev = torch.cummax(at_last, 0).values               # tps at the previous group's end
        prev = torch.cat([torch.zeros_like(prev[:1]), prev[:-1]])
        gain = torch.where(last, (tps - prev) * tps / rank, torch.zeros_like(tps))
        aps.append(gain.sum(0) / tps[-1])
    return float(torch.cat(aps).mean())


def macro_metrics(scores, y_bin, min_pos, class_names, train_pos=None, n_train=None, valid=None, rule=None):
    """Macro AUROC/AUPRC over valid classes (default: >= min_pos positive rows), with
    per-class entries."""
    n = y_bin.shape[0]
    pos = y_bin.sum(0).cpu().numpy()
    valid = (_valid_classes(y_bin, min_pos) if valid is None else valid).cpu().numpy()
    rule = rule or f">= {min_pos} positive rows and >= 1 negative"
    per_class, aps, aucs = {}, [], []
    for c, name in enumerate(class_names):
        entry = {"eval_positive_count": int(pos[c]), "eval_prevalence": float(pos[c]) / n,
                 "sufficient_data": bool(valid[c])}
        if train_pos is not None:
            entry["train_prevalence"] = float(train_pos[c]) / n_train
        if valid[c]:
            ap, auc = binary_ap_auroc(scores[:, c], y_bin[:, c])
            entry.update(auprc=ap, auroc=auc)
            aps.append(ap)
            aucs.append(auc)
        else:
            entry["skipped_reason"] = f"{int(pos[c])} positive rows of {n}; class rule: {rule}"
        per_class[name] = entry
    return {"macro_auroc": float(np.mean(aucs)) if aucs else 0.0,
            "macro_auprc": float(np.mean(aps)) if aps else 0.0,
            "class_rule": rule,
            "n_valid_classes": len(aps), "n_total_classes": len(class_names),
            "n_skipped_classes": len(class_names) - len(aps), "n_eval": int(n),
            "per_class": per_class}


def _column_mean(Y, batch=1 << 20):
    total = torch.zeros(Y.shape[1], dtype=torch.float64, device=Y.device)
    for i in range(0, Y.shape[0], batch):
        total += Y[i:i + batch].double().sum(0)
    return total / Y.shape[0]


def _mean_std(X, batch=1 << 18):
    s = torch.zeros(X.shape[1], dtype=torch.float64, device=X.device)
    s2 = torch.zeros_like(s)
    for i in range(0, X.shape[0], batch):
        x = X[i:i + batch].double()
        s += x.sum(0)
        s2 += (x * x).sum(0)
    mean = s / X.shape[0]
    std = (s2 / X.shape[0] - mean * mean).clamp_min(0).sqrt().clamp_min(1e-6)
    return mean.float(), std.float()


def train_probe_v4(X, Y, Xv, Yv, valid_v, mean, std, lr, epochs, batch_size, seed):
    """Train one probe; returns (best val macro AUPRC, best state dict, best epoch, curve)."""
    torch.manual_seed(seed)
    device = X.device
    model = StandardizedLinearProbe(X.shape[1], Y.shape[1], mean, std).to(device)
    with torch.no_grad():
        p = _column_mean(Y).clamp(1e-4, 1 - 1e-4)
        model.linear.weight.zero_()
        model.linear.bias.copy_(torch.log(p / (1 - p)).float())
    opt = optim.AdamW(model.linear.parameters(), lr=lr, weight_decay=0.0)
    steps = (X.shape[0] + batch_size - 1) // batch_size
    total = epochs * steps
    sched = optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    best, curve = (-1.0, None, 0), []
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(X.shape[0], device=device, generator=gen)
        for s in range(steps):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(model(X[idx]), Y[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        val = _macro_auprc(_logits(model, Xv), Yv, valid_v)
        curve.append(round(val, 5))
        if val > best[0]:
            best = (val, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch)
    return best[0], best[1], best[2], curve


def _l2_basis(Xs):
    """Eigendecomposition of the standardized feature covariance: (Xs @ V, V, eigenvalues),
    the coordinates fit_l2_logreg preconditions in (shared by every lambda of a path)."""
    evals, V = torch.linalg.eigh(Xs.T @ Xs / Xs.shape[0])
    return Xs @ V, V, evals.clamp_min(0)


def fit_l2_logreg(Xv, V, evals, Y, lam, W0=None, b0=None, max_iter=1000, tol=1e-8, chunk=50):
    """argmin over (W, b) of  sum_c mean_n BCE(z_nc, y_nc) + lam/2 ||W||^2,  z = Xs @ W + b
    (bias not penalized), in float64. Xs: standardized features, passed in the covariance
    eigenbasis (Xv = Xs @ V, eigenvalues e; see _l2_basis); Y: targets [n, C] (presence
    or coverage). Full-batch L-BFGS (strong-Wolfe line search) on preconditioned
    variables W = V (S * U), b = r * v with S_kc = (h_c e_k + lam)^-1/2, r_c = h_c^-1/2 and
    h_c = p_c (1 - p_c) at the class prevalence p_c: unit curvature for the quadratic model
    at the start, so rare classes (unpenalized bias) and correlated features do not slow
    it down. Runs until max |gradient| over the original W, b <= tol, max_iter iterations,
    or a stall (the line search can no longer lower the loss: a float64 resolution limit).
    Returns float64 W [D, C], b [C] and {iterations, max_abs_grad, converged, stop}."""
    n, d = Xv.shape
    Yd = Y.double()
    p = Yd.mean(0).clamp(1e-4, 1 - 1e-4)
    h = p * (1 - p)
    S, r = (h[None, :] * evals[:, None] + lam).rsqrt(), h.rsqrt()
    if W0 is None:
        W0 = torch.zeros(d, Y.shape[1], dtype=torch.float64, device=Xv.device)
        b0 = torch.log(p / (1 - p))
    U = ((V.T @ W0) / S).requires_grad_(True)
    v = (b0 / r).clone().requires_grad_(True)
    opt = optim.LBFGS([U, v], lr=1, max_iter=min(chunk, max_iter), max_eval=2 * min(chunk, max_iter),
                      history_size=20, tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        Wr = S * U                                     # W in the eigenbasis: ||W|| = ||Wr||
        loss = nn.functional.binary_cross_entropy_with_logits(Xv @ Wr + r * v, Yd, reduction="sum") / n
        loss = loss + 0.5 * lam * (Wr * Wr).sum()
        loss.backward()
        return loss

    def grad_max():                                    # max |gradient| in the original W, b
        closure()
        return float(max((V @ (U.grad / S)).abs().max(), (v.grad / r).abs().max()))

    st = opt.state[opt._params[0]]                     # L-BFGS state, kept across chunks
    g, it, stalled = grad_max(), 0, False
    while g > tol and it < max_iter and not stalled:
        want = min(chunk, max_iter - it)
        evals = st.get("func_evals", 0)
        opt.param_groups[0].update(max_iter=want, max_eval=2 * want)
        opt.step(closure)
        done, it = st["n_iter"] - it, st["n_iter"]
        # fewer iterations than asked with evaluations to spare: L-BFGS stopped on a zero
        # step (the line search found no lower loss)
        stalled = done < want and st["func_evals"] - evals < 2 * want
        g = grad_max()
    stop = "tolerance" if g <= tol else "stalled" if stalled else "max_iter"
    W = (V @ (S * U)).detach()
    return W, (r * v).detach(), {"iterations": it, "max_abs_grad": g, "converged": g <= tol, "stop": stop}


@torch.no_grad()
def _linear_scores(X, W, b, mean, std, chunk=1 << 17):
    """float32 logits of a linear probe on standardized X, computed in W's precision."""
    out = torch.empty((X.shape[0], W.shape[1]), device=X.device)
    m, sd = mean.to(W.dtype), std.to(W.dtype)
    for i in range(0, X.shape[0], chunk):
        out[i:i + chunk] = ((X[i:i + chunk].to(W.dtype) - m) / sd) @ W + b
    return out


def _l2_path(X, Y, lams, max_iter, tol):
    """Standardization of X (the mean/std the saved probe applies) and one float64 fit per
    lambda, from the largest down, each warm-started from the previous one. The CV folds
    and the refit run this same path, so the refit is the estimator that CV scored."""
    mean, std = _mean_std(X)
    Xv, V, evals = _l2_basis((X.double() - mean.double()) / std.double())
    fits, W, b = {}, None, None
    for lam in sorted(lams, reverse=True):
        W, b, info = fit_l2_logreg(Xv, V, evals, Y, lam, W, b, max_iter=max_iter, tol=tol)
        fits[lam] = (W, b, info)
    return mean, std, fits


def _select_lambda(cv, lams):
    """Lambda (of the candidates lams) with the best CV macro AUPRC; ties go to the
    larger lambda."""
    return max(lams, key=lambda lam: (cv[str(lam)]["macro_auprc"], lam))


def _patient_folds(patient, k, seed):
    """Fold index (0..k-1) of every row: whole patients per fold, patients dealt
    round-robin in a seeded random order."""
    up = torch.unique(patient)
    order = up[torch.randperm(len(up), generator=torch.Generator().manual_seed(seed)).to(up.device)]
    fold_of = torch.full((int(up.max()) + 1,), -1, dtype=torch.long, device=patient.device)
    fold_of[order.long()] = torch.arange(len(up), device=patient.device) % k
    return fold_of[patient.long()]


def run_dense_probe_l2cv(data, task, probe_type, class_names, config):
    """L2 logistic-regression probe: lambda by patient-grouped k-fold CV over
    train + val, refit on train + val, test evaluated once."""
    if probe_type != "cls":
        raise ValueError("method l2_cv is for CLS probes (pooled out-of-fold scores of "
                         "every lambda are kept in GPU memory)")
    pcfg = config["probe"]
    tcfg = pcfg[probe_type]
    lams = sorted(float(lam) for lam in tcfg["lambdas"])
    k, fold_seed = int(tcfg.get("folds", 5)), int(tcfg.get("fold_seed", 0))
    max_iter, tol = int(tcfg.get("max_iter", 1000)), float(tcfg.get("grad_tol", 1e-8))
    min_pos = pcfg.get("min_positive_samples", 5)
    rule = _class_rule(pcfg)
    tr, va, te = data["train"], data["val"], data["test"]
    X = torch.cat([tr["X"][probe_type], va["X"][probe_type]])
    Y = torch.cat([tr[task][probe_type]["target"], va[task][probe_type]["target"]])
    Yb = Y > 0
    pat = torch.cat([tr["patient"][probe_type], va["patient"][probe_type]]).long()
    t0 = time.time()

    fold = _patient_folds(pat, k, fold_seed)
    oof = {lam: torch.empty(Y.shape, dtype=torch.float32, device=X.device) for lam in lams}
    cv_fits = {str(lam): [] for lam in lams}   # convergence of every fit: per lambda, per fold
    for f in range(k):
        trn, hold = fold != f, fold == f
        tf = time.time()
        mean, std, fits = _l2_path(X[trn], Y[trn], lams, max_iter, tol)
        for lam, (W, b, info) in fits.items():
            oof[lam][hold] = _linear_scores(X[hold], W, b, mean, std)
            cv_fits[str(lam)].append(info)
        print(f"    fold {f + 1}/{k}: {sum(i['iterations'] for _, _, i in fits.values())} iterations over "
              f"{len(fits)} lambdas, {sum(i['converged'] for _, _, i in fits.values())} converged "
              f"({time.time() - tf:.0f} s)", flush=True)
        del fits
    valid = _class_validity(Yb, pat, pcfg)
    cv = {}
    for lam in lams:
        m = macro_metrics(oof[lam], Yb, min_pos, class_names, valid=valid, rule=rule)
        conv = sum(i["converged"] for i in cv_fits[str(lam)])
        cv[str(lam)] = {"macro_auprc": m["macro_auprc"], "macro_auroc": m["macro_auroc"],
                        "n_valid_classes": m["n_valid_classes"], "folds_converged": conv}
        print(f"    lambda={lam:g}: CV macro AUPRC {m['macro_auprc']:.4f} AUROC {m['macro_auroc']:.4f} "
              f"({conv}/{k} fits converged, max iterations "
              f"{max(i['iterations'] for i in cv_fits[str(lam)])})", flush=True)
    del oof
    # Only lambdas whose k CV fits all converged are candidates: a fit stopped early acts
    # like a more regularized model and could win the CV for the wrong reason.
    excluded = {str(lam): [f"fold {f}: {i['stop']}, max |gradient| {i['max_abs_grad']:.1e} after "
                           f"{i['iterations']} iterations" for f, i in enumerate(cv_fits[str(lam)])
                           if not i["converged"]]
                for lam in lams if not all(i["converged"] for i in cv_fits[str(lam)])}
    eligible = [lam for lam in lams if str(lam) not in excluded]
    if excluded:
        print(f"    excluded from the selection (a CV fit above max |gradient| {tol:g}): "
              + "; ".join(f"lambda {lam}: {', '.join(v)}" for lam, v in excluded.items()), flush=True)
    if not eligible:
        raise RuntimeError(f"{task} {probe_type}: no lambda has all {k} CV fits converged")
    best_lam = _select_lambda(cv, eligible)

    # Refit on train + val along the CV path (largest lambda down to the selected); test once.
    mean, std, fits = _l2_path(X, Y, [lam for lam in lams if lam >= best_lam], max_iter, tol)
    W, b, info = fits[best_lam]
    if not info["converged"]:
        raise RuntimeError(f"{task} {probe_type}: the refit at the selected lambda {best_lam:g} stopped at "
                           f"max |gradient| {info['max_abs_grad']:.1e} > {tol:g} ({info['stop']}, "
                           f"{info['iterations']} iterations)")
    probe = StandardizedLinearProbe(X.shape[1], Y.shape[1], mean, std)
    with torch.no_grad():
        probe.linear.weight.copy_(W.t().cpu())
        probe.linear.bias.copy_(b.cpu())
    state = {kk: v.detach().cpu() for kk, v in probe.state_dict().items()}
    tb, tp = te[task][probe_type]["bin"], te["patient"][probe_type].long()
    test = macro_metrics(_linear_scores(te["X"][probe_type], W, b, mean, std), tb, min_pos, class_names,
                         Yb.sum(0).cpu().numpy(), int(Yb.shape[0]),
                         valid=_class_validity(tb, tp, pcfg), rule=rule)
    return state, {
        "protocol": config["protocol"], "task": task, "probe_type": probe_type, "method": "l2_cv",
        "best_lambda": best_lam, "lambda_interior": best_lam not in (eligible[0], eligible[-1]),
        "cv": cv, "cv_class_rule": rule, "cv_n_valid_classes": int(valid.sum()),
        "valid_classes": {"cv": [c for c, ok in zip(class_names, valid.tolist()) if ok],
                          "test": _valid_names(test, class_names)},
        "refit": {"rows": int(X.shape[0]), **info},
        "convergence": {"solver": "preconditioned float64 L-BFGS", "grad_tol": tol, "max_iter": max_iter,
                        "converged_at_selected_lambda": info["converged"] and all(
                            i["converged"] for i in cv_fits[str(best_lam)]),
                        "excluded_lambdas": excluded,
                        "refit": info, "cv_at_selected_lambda": cv_fits[str(best_lam)],
                        "refit_path": {str(lam): fits[lam][2] for lam in sorted(fits, reverse=True)},
                        "cv_fits": cv_fits},
        "test_metrics": test,
        "n_train": int(X.shape[0]), "n_test": int(te["X"][probe_type].shape[0]),
        "n_volumes": {s: len(data[s]["vols"]) for s in ("train", "val", "test")},
        "settings": {"method": "L2 logistic regression, preconditioned float64 full-batch L-BFGS (strong Wolfe), "
                     f"to max |gradient| <= {tol:g}; lambda path from the largest, warm-started",
                     "lambdas": lams, "selection": f"patient-grouped {k}-fold CV on train+val, "
                     "macro AUPRC of pooled out-of-fold scores, among the lambdas whose CV fits all "
                     "converged (ties: larger lambda); interior: among those lambdas",
                     "folds": k, "fold_seed": fold_seed,
                     "refit": "train+val, same lambda path down to the selected lambda",
                     "max_iter": max_iter, "grad_tol": tol,
                     "standardization": "per-dimension mean/std of the fitted rows",
                     "train_target": config["tasks"][task]["train_target"],
                     "eval_positive": "coverage > 0", "class_rule": rule, "grid": data["grid"]},
        "seconds": round(time.time() - t0, 1),
    }


def _dense_paths(config, out_root):
    p = config["paths"]
    gt_root = os.path.join(out_root, p["groundtruth"])
    return {"gt_root": gt_root,
            "emb_root": os.path.join(out_root, p["embeddings"]),
            "method": p.get("method", "cropped_256"),
            "probes": {t: os.path.join(out_root, p["probes"].format(task=t)) for t in config["tasks"]},
            "table": os.path.join(out_root, p["table"])}


def load_dense_data(gt_root, emb_dir, tasks, device, threads=2, splits_to_load=("train", "val", "test")):
    """Features of one model and labels of every task, per split, on `device`.

    Returns {split: {"X": {"cls", "patch"} fp16 tensors, "vols": [...],
             "patient": {"cls", "patch"} int32 patient index per row,
             task: {probe_type: {"target" fp16, "bin" bool, "pos" counts}}}}.
    Train and val keep the training target (coverage or presence per task); val
    and test keep binary presence (coverage > 0). Raises if a split volume of the label
    set (patient_splits.json, restricted to volume_names.json) lacks features or labels:
    an interrupted feature job must not shrink the splits silently. splits_to_load limits
    the splits read (export_dense_scores.py reads the test split only).
    """
    from concurrent.futures import ThreadPoolExecutor
    with open(os.path.join(gt_root, "patient_splits.json")) as f:
        splits = json.load(f)
    first = sorted(Path(emb_dir).glob("*.npz"))
    if not first:
        raise FileNotFoundError(f"No feature files in {emb_dir}")
    with np.load(first[0]) as z:
        n_tok, dim = z["patch"].shape[1:]
    grid = int(round(n_tok ** 0.5))
    if grid * grid != n_tok:
        raise ValueError(f"{n_tok} patch tokens is not a square grid")

    patient_of = lambda v: "_".join(v.split("_")[:2])          # valid_<patient>_<scan>_<recon>
    pid = {p: i for i, p in enumerate(sorted({patient_of(v.replace(".nii.gz", ""))
                                              for s in ("train", "val", "test") for v in splits[s]}))}
    # The gt stage labels the volumes of volume_names.json: every split volume, unless it
    # ran with --limit-per-split (tests). Each of those needs features and labels.
    listed = None
    if os.path.exists(os.path.join(gt_root, "volume_names.json")):
        with open(os.path.join(gt_root, "volume_names.json")) as f:
            listed = {v.replace(".nii.gz", "") for v in json.load(f)}
    data = {}
    for split in splits_to_load:
        vols = [v.replace(".nii.gz", "") for v in sorted(splits[split])]
        if listed is not None and not listed.issuperset(vols):
            print(f"  {split}: the label set covers {sum(v in listed for v in vols)} of {len(vols)} "
                  f"split volumes (gt stage run with --limit-per-split)")
            vols = [v for v in vols if v in listed]
        lacking = []
        for v in vols:
            need = {"features": os.path.join(emb_dir, v + ".npz"),
                    **{f"{t} labels": os.path.join(gt_root, t, v + ".npz") for t in tasks}}
            gone = [k for k, p in need.items() if not os.path.exists(p)]
            if gone:
                lacking.append(f"{v} ({', '.join(gone)})")
        if lacking or not vols:
            raise FileNotFoundError(
                f"{len(lacking)} of {len(vols)} {split} volumes lack features ({emb_dir}) or labels "
                f"({gt_root}): {', '.join(lacking[:10])}{' ...' if len(lacking) > 10 else ''}")
        # Pass 1: labels (small), fixing the row counts.
        gt = {}
        for v in vols:
            gt[v] = {}
            for t in tasks:
                with np.load(os.path.join(gt_root, t, v + ".npz")) as z:
                    gt[v][t] = {k: z[k] for k in ("crop_boxes", "patch_slices",
                                                   f"cls_g{grid}", f"patch_g{grid}")}
        t0 = next(iter(tasks))
        n_cls = sum(len(gt[v][t0]["crop_boxes"]) for v in vols)
        n_patch = sum(len(gt[v][t0]["patch_slices"]) for v in vols) * n_tok
        entry = {"vols": vols, "X": {
            "cls": torch.empty((n_cls, dim), dtype=torch.float16, device=device),
            "patch": torch.empty((n_patch, dim), dtype=torch.float16, device=device)}}
        vp = np.array([pid[patient_of(v)] for v in vols], dtype=np.int32)
        entry["patient"] = {   # patient index of every row
            "cls": torch.from_numpy(np.repeat(vp, [len(gt[v][t0]["crop_boxes"]) for v in vols])).to(device),
            "patch": torch.from_numpy(np.repeat(vp, [len(gt[v][t0]["patch_slices"]) * n_tok for v in vols])).to(device)}
        for t, tcfg in tasks.items():
            entry[t] = {}
            for pt in ("cls", "patch"):
                cov = np.concatenate([gt[v][t][f"{pt}_g{grid}"].reshape(-1, gt[v][t][f"cls_g{grid}"].shape[1])
                                      for v in vols]).astype(np.float32)
                present = cov > 0
                e = {"pos": present.sum(0), "n": len(cov)}
                if split in ("train", "val"):   # val too: l2_cv refits on train + val
                    target = cov if tcfg["train_target"] == "coverage" else present
                    e["target"] = torch.from_numpy(target.astype(np.float16)).to(device)
                if split != "train":
                    e["bin"] = torch.from_numpy(present).to(device)
                entry[t][pt] = e
                del cov, present
        for v in vols:   # keep only what pass 2 checks
            gt[v] = {t: {k: gt[v][t][k] for k in ("crop_boxes", "patch_slices")} for t in tasks}

        # Pass 2: features, read in threads and copied into the preallocated tensors.
        def read(v):
            with np.load(os.path.join(emb_dir, v + ".npz")) as z:
                return v, {k: z[k] for k in ("cls", "patch", "patch_slices", "crop_boxes")}

        ic = ip = 0
        with ThreadPoolExecutor(threads) as pool:
            for v, f in tqdm(pool.map(read, vols), total=len(vols), desc=f"Loading {split} features"):
                for t in tasks:
                    if not (np.array_equal(f["crop_boxes"], gt[v][t]["crop_boxes"])
                            and np.array_equal(f["patch_slices"], gt[v][t]["patch_slices"])):
                        raise ValueError(f"{v}: crop boxes or patch slices of the features differ "
                                         f"from the {t} labels; labels would not line up with tokens")
                cls = torch.from_numpy(f["cls"])
                patch = torch.from_numpy(f["patch"].reshape(-1, dim))
                entry["X"]["cls"][ic:ic + len(cls)] = cls.to(device, torch.float16)
                entry["X"]["patch"][ip:ip + len(patch)] = patch.to(device, torch.float16)
                ic += len(cls)
                ip += len(patch)
        assert ic == n_cls and ip == n_patch, (split, ic, n_cls, ip, n_patch)
        data[split] = entry
        print(f"  {split}: {len(vols)} volumes, {n_cls} slices, {n_patch} patch tokens")
    data["grid"] = grid
    return data


def run_dense_probe(data, task, probe_type, class_names, config, seed):
    """LR sweep, selection on val, test evaluation and plateau check for one probe."""
    pcfg = config["probe"]
    tcfg = pcfg[probe_type]
    min_pos = pcfg.get("min_positive_samples", 5)
    rule = _class_rule(pcfg)
    lrs = [float(lr) for lr in pcfg["learning_rates"]]
    tr, va, te = data["train"], data["val"], data["test"]
    X, Y = tr["X"][probe_type], tr[task][probe_type]["target"]
    Xv, Yv = va["X"][probe_type], va[task][probe_type]["bin"]
    valid_v = _class_validity(Yv, va["patient"][probe_type], pcfg)
    mean, std = _mean_std(X)
    t0 = time.time()

    lr_results, best = {}, None
    for lr in lrs:
        val, state, epoch, curve = train_probe_v4(X, Y, Xv, Yv, valid_v, mean, std, lr,
                                                  tcfg["epochs"], tcfg["batch_size"], seed)
        lr_results[str(lr)] = {"val_metric": val, "best_epoch": epoch, "val_curve": curve}
        print(f"    lr={lr:g}: val macro AUPRC {val:.4f} (epoch {epoch}/{tcfg['epochs']})", flush=True)
        if best is None or val > best[0]:
            best = (val, state, epoch, lr)
    best_val, best_state, best_epoch, best_lr = best

    def evaluate(state):
        model = StandardizedLinearProbe(X.shape[1], Y.shape[1], mean, std).to(X.device)
        model.load_state_dict(state)
        train_pos, n_train = tr[task][probe_type]["pos"], tr[task][probe_type]["n"]
        return {split: macro_metrics(_logits(model, d["X"][probe_type]), d[task][probe_type]["bin"],
                                     min_pos, class_names, train_pos, n_train,
                                     valid=_class_validity(d[task][probe_type]["bin"], d["patient"][probe_type], pcfg),
                                     rule=rule)
                for split, d in (("val", va), ("test", te))}

    metrics = evaluate(best_state)
    factor = pcfg.get("plateau_check_factor", 2)
    p_val, p_state, p_epoch, p_curve = train_probe_v4(X, Y, Xv, Yv, valid_v, mean, std, best_lr,
                                                      factor * tcfg["epochs"], tcfg["batch_size"], seed)
    p_test = evaluate(p_state)["test"]
    return best_state, {
        "protocol": config["protocol"],
        "task": task, "probe_type": probe_type, "method": "sgd",
        "valid_classes": {split: _valid_names(m, class_names) for split, m in metrics.items()},
        "best_lr": best_lr, "best_epoch": best_epoch, "best_val_metric": best_val,
        "lr_interior": best_lr not in (min(lrs), max(lrs)),
        "lr_results": lr_results,
        "plateau_check": {"epochs": factor * tcfg["epochs"], "val_metric": p_val, "best_epoch": p_epoch,
                          "delta_val": p_val - best_val, "val_curve": p_curve,
                          "test_macro_auprc": p_test["macro_auprc"], "test_macro_auroc": p_test["macro_auroc"]},
        "val_detailed_metrics": metrics["val"],
        "test_metrics": metrics["test"],
        "n_train": int(X.shape[0]), "n_val": int(Xv.shape[0]), "n_test": int(te["X"][probe_type].shape[0]),
        "n_volumes": {s: len(data[s]["vols"]) for s in ("train", "val", "test")},
        "settings": {"optimizer": "AdamW", "weight_decay": 0.0, "epochs": tcfg["epochs"],
                     "batch_size": tcfg["batch_size"], "schedule": "1-epoch linear warmup, cosine decay",
                     "standardization": "train-split per-dimension mean/std",
                     "train_target": config["tasks"][task]["train_target"],
                     "eval_positive": "coverage > 0", "class_rule": rule,
                     "learning_rates": lrs, "grid": data["grid"], "seed": seed},
        "seconds": round(time.time() - t0, 1),
    }


def _valid_names(metrics, class_names):
    """Names of the classes a macro_metrics result evaluated, in class order."""
    return [c for c in class_names if metrics["per_class"][c].get("sufficient_data")]


def _valid_class_sets(r):
    """Evaluated classes per split of one best_metrics.json (older results: from the
    per-class entries)."""
    if "valid_classes" in r:
        return {split: set(v) for split, v in r["valid_classes"].items()}
    out = {"test": {c for c, e in r["test_metrics"]["per_class"].items() if e.get("sufficient_data")}}
    if "val_detailed_metrics" in r:
        out["val"] = {c for c, e in r["val_detailed_metrics"]["per_class"].items() if e.get("sufficient_data")}
    return out


def _check_columns(results, cols):
    """Per column, the models must agree on volumes per split and test rows (patch: test
    patch slices, as token grids differ). Returns (problems, notes): problems make
    consolidation fail; notes list the evaluated classes that differ between models in
    any split (each view, 256 or DINOv2's 252, has its own labels, so a rare class can
    cross the class-rule line in one of them)."""
    problems, notes = [], []
    for col in cols:
        rs = {m: r for (m, c), r in results.items() if c == col}
        if len(rs) < 2:
            continue

        def shape(r):
            g = r["settings"]["grid"]
            return r["n_volumes"], (r["n_test"] // (g * g) if col.endswith("_patch") else r["n_test"])

        ref_m = next(iter(rs))
        unit = "test patch slices" if col.endswith("_patch") else "test rows"
        for m, r in rs.items():
            if shape(r) != shape(rs[ref_m]):
                problems.append(f"{col}: {m} has volumes {shape(r)[0]} and {shape(r)[1]} {unit}; "
                                f"{ref_m} has {shape(rs[ref_m])[0]} and {shape(rs[ref_m])[1]}")
        sets = {m: _valid_class_sets(r) for m, r in rs.items()}
        for split in sorted(set().union(*[set(v) for v in sets.values()])):
            ref = sets[ref_m].get(split)
            for m, v in sets.items():
                if v.get(split) != ref:
                    a, b = v.get(split) or set(), ref or set()
                    notes.append(f"{col} {split} classes: {m} vs {ref_m}: only {m}: {sorted(a - b)}; "
                                 f"only {ref_m}: {sorted(b - a)}")
    return problems, notes


def _common_class_macros(results, rows, col):
    """Column col: each model's test macro AUROC/AUPRC over the classes every model of the
    column evaluates (own-class macros kept as auroc_own/auprc_own, dropped classes
    listed). Returns (problems, {models, n_classes, classes} of the column) or ([], None)
    for a column without results."""
    rs = {row["model"]: results[row["model"], col] for row in rows if (row["model"], col) in results}
    if not rs:
        return [], None
    common = set.intersection(*[_valid_class_sets(r)["test"] for r in rs.values()])
    order = next(iter(rs.values()))["test_metrics"]["per_class"]
    info = {"models": list(rs), "n_classes": len(common), "classes": [c for c in order if c in common]}
    if len(rs) < 2:
        return [], info
    if not common:
        return [f"{col}: no test class is evaluated for every model"], info
    for row in rows:
        if (row["model"], col) not in results:
            continue
        r, cell = results[row["model"], col], row[col]
        pc = r["test_metrics"]["per_class"]
        keep = [c for c in pc if c in common]
        cell.update(auroc_own=cell["auroc"], auprc_own=cell["auprc"], n_valid_classes_own=cell["n_valid_classes"],
                    auroc=float(np.mean([pc[c]["auroc"] for c in keep])),
                    auprc=float(np.mean([pc[c]["auprc"] for c in keep])), n_valid_classes=len(keep),
                    classes_dropped=[c for c in pc if c in _valid_class_sets(r)["test"] - common])
    return [], info


def _write_json(path, obj):
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
    os.chmod(path, 0o664)


def run_dense(config, out_root, models, probe_types, skip_existing, device):
    paths = _dense_paths(config, out_root)
    with open(os.path.join(paths["gt_root"], "classes.json")) as f:
        classes = json.load(f)
    seed = config["probe"].get("seed", 42)
    for model_key in models:
        todo = [(t, pt) for t in config["tasks"] for pt in probe_types
                if not (skip_existing and os.path.exists(
                    os.path.join(paths["probes"][t], model_key, pt, "best_metrics.json")))]
        if not todo:
            print(f"[SKIP] {model_key}: all probes have results")
            continue
        print(f"\n{'=' * 60}\nModel: {model_key} | probes: {todo}\n{'=' * 60}")
        emb_dir = os.path.join(paths["emb_root"], model_key, paths["method"])
        data = load_dense_data(paths["gt_root"], emb_dir, config["tasks"], device,
                                threads=config.get("load_threads", 2))
        for task, probe_type in todo:
            print(f"\n  --- {model_key} | {task} | {probe_type} ---", flush=True)
            if config["probe"][probe_type].get("method", "sgd") == "l2_cv":
                state, result = run_dense_probe_l2cv(data, task, probe_type, classes[task], config)
            else:
                state, result = run_dense_probe(data, task, probe_type, classes[task], config, seed)
            result["model"] = model_key
            save_dir = os.path.join(paths["probes"][task], model_key, probe_type)
            os.makedirs(save_dir, exist_ok=True)
            pth = os.path.join(save_dir, "best_model.pth")
            tmp = f"{pth}.{socket.gethostname()}.{os.getpid()}.tmp"
            torch.save(state, tmp)
            os.replace(tmp, pth)
            os.chmod(pth, 0o664)
            _write_json(os.path.join(save_dir, "best_metrics.json"), result)
            t = result["test_metrics"]
            if result["method"] == "l2_cv":
                rf, ex = result["convergence"]["refit"], result["convergence"]["excluded_lambdas"]
                sel = (f"best lambda {result['best_lambda']:g} (interior: {result['lambda_interior']}), "
                       f"CV AUPRC {result['cv'][str(result['best_lambda'])]['macro_auprc']:.4f}, refit "
                       f"{rf['iterations']} iterations, max |grad| {rf['max_abs_grad']:.1e}, converged at the "
                       f"selected lambda: {result['convergence']['converged_at_selected_lambda']}, excluded "
                       f"lambdas: {', '.join(ex) or 'none'}")
            else:
                sel = (f"best lr {result['best_lr']:g} (interior: {result['lr_interior']}), "
                       f"val {result['best_val_metric']:.4f}, plateau delta {result['plateau_check']['delta_val']:+.4f}")
            print(f"  => {sel}; test AUROC {t['macro_auroc']:.4f} AUPRC {t['macro_auprc']:.4f} "
                  f"({t['n_valid_classes']}/{t['n_total_classes']} classes), {result['seconds']} s", flush=True)
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()


def consolidate_dense(config, out_root):
    """Dense-probe table (json, csv, markdown, LaTeX rows) over every model with results.
    Fails if an l2_cv cell did not converge at its selected lambda (refit or a CV fit), or
    if a column's models differ in volumes or test rows. Cells report the test macro over
    the classes every model of the column evaluates (own-class macros kept, dropped classes
    listed; dense_probes.json records each column's models and common classes), so only a
    consolidation over the final model set gives final numbers; evaluated-class
    differences between models are listed."""
    paths = _dense_paths(config, out_root)
    cols = [(t, pt) for t in ("rex", "totalseg") for pt in ("cls", "patch")]
    names = config.get("display_names", {})
    rows, missing, results, unconverged = [], [], {}, []
    for model_key in config["models"]:
        row = {"model": model_key, "display_name": names.get(model_key, model_key)}
        for t, pt in cols:
            p = os.path.join(paths["probes"][t], model_key, pt, "best_metrics.json")
            if not os.path.exists(p):
                missing.append(f"{model_key}/{t}/{pt}")
                continue
            with open(p) as f:
                r = json.load(f)
            results[model_key, f"{t}_{pt}"] = r
            tm = r["test_metrics"]
            cell = {"auroc": tm["macro_auroc"], "auprc": tm["macro_auprc"],
                    "n_valid_classes": tm["n_valid_classes"], "n_total_classes": tm["n_total_classes"],
                    "class_rule": tm.get("class_rule"), "method": r.get("method", "sgd"), "n_test": r["n_test"]}
            if cell["method"] == "l2_cv":
                conv, lam = r["convergence"], r["best_lambda"]
                cv_sel, rf = conv["cv_at_selected_lambda"], conv["refit"]
                ok = rf["converged"] and all(i["converged"] for i in cv_sel)
                cell.update(best_lambda=lam, lambda_interior=r["lambda_interior"],
                            convergence={"converged_at_selected_lambda": ok, "refit": rf,
                                         "cv_selected_lambda_converged": sum(i["converged"] for i in cv_sel),
                                         "cv_selected_lambda_max_abs_grad": max(i["max_abs_grad"] for i in cv_sel),
                                         "excluded_lambdas": sorted(conv["excluded_lambdas"], key=float),
                                         "grad_tol": conv["grad_tol"]})
                line = (f"{model_key} {t}_{pt}: lambda {lam:g}, refit {rf['iterations']} iterations max |grad| "
                        f"{rf['max_abs_grad']:.1e}, CV fits at lambda {sum(i['converged'] for i in cv_sel)}/"
                        f"{len(cv_sel)} converged (max |grad| {max(i['max_abs_grad'] for i in cv_sel):.1e}), "
                        f"excluded lambdas: {', '.join(sorted(conv['excluded_lambdas'], key=float)) or 'none'}")
                print(line)
                if not ok:
                    unconverged.append(line)
            else:
                cell.update(best_lr=r["best_lr"], best_epoch=r["best_epoch"], lr_interior=r["lr_interior"],
                            plateau_delta_val=r["plateau_check"]["delta_val"])
            row[f"{t}_{pt}"] = cell
        rows.append(row)
    if unconverged:
        raise ValueError("Dense-probe l2_cv cells not converged at the selected lambda (max |gradient| above "
                         "grad_tol):\n  " + "\n  ".join(unconverged))
    problems, notes = _check_columns(results, [f"{t}_{pt}" for t, pt in cols])
    common_classes = {}
    for t, pt in cols:
        p, info = _common_class_macros(results, rows, f"{t}_{pt}")
        problems += p
        if info:
            common_classes[f"{t}_{pt}"] = info
            print(f"{t}_{pt}: test macros over the {info['n_classes']} classes common to "
                  f"{', '.join(info['models'])}")
    if problems:
        raise ValueError("Dense-probe cells are not comparable across models:\n  " + "\n  ".join(problems))

    os.makedirs(paths["table"], exist_ok=True)
    _write_json(os.path.join(paths["table"], "dense_probes.json"),
                {"protocol": config["protocol"], "columns": [f"{t}_{pt}" for t, pt in cols],
                 "rows": rows, "missing": missing, "class_differences": notes,
                 "common_classes": common_classes})
    keys = [f"{t}_{pt}" for t, pt in cols]
    best = {(k, m): max((r[k][m] for r in rows if k in r), default=None)
            for k in keys for m in ("auroc", "auprc")}
    csv = ["model," + ",".join(f"{k}_{m}" for k in keys for m in ("auroc", "auprc"))]
    md = ["| Model | " + " | ".join(f"{k} {m.upper()}" for k in keys for m in ("auroc", "auprc")) + " |",
          "|---" * (1 + 2 * len(keys)) + "|"]
    tex = []
    for r in rows:
        vals = [r[k][m] if k in r else None for k in keys for m in ("auroc", "auprc")]
        csv.append(r["model"] + "," + ",".join("" if v is None else f"{v:.4f}" for v in vals))
        md.append(f"| {r['display_name']} | " + " | ".join("–" if v is None else f"{v:.3f}" for v in vals) + " |")
        cells = []
        for (k, m), v in zip([(k, m) for k in keys for m in ("auroc", "auprc")], vals):
            if v is None:
                cells.append("--")
            else:
                s = f"{v:.3f}"
                cells.append(f"\\textbf{{{s}}}" if f"{best[(k, m)]:.3f}" == s else s)
        tex.append(f"{r['display_name']} & " + " & ".join(cells) + " \\\\")
    for name, lines in (("dense_probes.csv", csv), ("dense_probes.md", md), ("dense_probes_rows.tex", tex)):
        p = os.path.join(paths["table"], name)
        with open(p, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(p, 0o664)
    print("\n".join(md))
    if notes:
        print("\nEvaluated classes differ between models (test macros use the classes common to "
              "each column's models):\n  " + "\n  ".join(notes))
    if missing:
        print(f"\nMissing ({len(missing)}): {', '.join(missing)}")
    print(f"\nDense-probe table written to {paths['table']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Slice-level and patch-level linear probes on frozen encoders"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to configs/dense_probes.yaml"
    )
    parser.add_argument(
        "--models", type=str, nargs="*", default=None,
        help="Specific models to run (default: all from config)"
    )
    parser.add_argument(
        "--probe-types", type=str, nargs="*", default=None,
        choices=["cls", "patch"],
        help="Specific probe types to run (default: both)"
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip models that already have results"
    )
    parser.add_argument(
        "--out-root", type=str, required=True,
        help="Root of the ground truth, features and probe outputs"
    )
    parser.add_argument(
        "--consolidate", action="store_true",
        help="Only write the table over every model with results"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if config.get("protocol") not in ("dense_v4", "dense_v5"):
        sys.exit(f"{args.config}: protocol must be dense_v4 or dense_v5")
    if not isinstance(config, dict):
        from omegaconf import OmegaConf
        config = OmegaConf.to_container(config, resolve=True)
    if args.consolidate:
        consolidate_dense(config, args.out_root)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device} | protocol {config['protocol']} | out root {args.out_root}")
        run_dense(config, args.out_root, args.models or config["models"],
                  args.probe_types or ["cls", "patch"], args.skip_existing, device)


if __name__ == "__main__":
    main()
