"""
Paired bootstrap differences between models on the linear-probe benchmark
(paper: Sec. 3.5, Tables 2, 3, 6 and 9).

For each task, every model is scored on the SAME resampled test sets, so the
difference A - B is computed resample by resample and its 95% interval reflects
only how the two models differ on identical scans. Settings follow
scripts/run_error_bars.py exactly:
  - resample indices: np.random.default_rng(task_seed).integers(0, n, (2000, n)),
    task_seed 2024 (CT-RATE) / 2025 (RAD-ChestCT);
  - macro AUROC/AUPRC: sklearn macro average over the full label matrix, 0.0 if
    any class is degenerate in a resample (compute_metrics' try/except);
  - estimand: probe seed 0 on CT-RATE and the mean over available probe seeds on
    RAD-ChestCT;
  - two-sided p: twice the smaller of the fractions of resampled differences at or
    below zero and above zero.

Validation: each model's own percentile interval is recomputed and compared
with the interval stored in per_run/*.json (CT-RATE) before any delta is used.

    python scripts/paired_bootstrap_deltas.py --per-run <per_run dir> --out <json>
    python scripts/paired_bootstrap_deltas.py --pairs added --per-run <per_run dir> --out <json>

--pairs planned (default): the fifteen planned comparisons of each task (in-domain
CT-RATE, RAD-ChestCT direct transfer, RAD-ChestCT retrained classifier): each model
minus the model before it (four), DALE-CT-G2 and DALE-CT-D2 each minus DALE-CT-U, and
DALE-CT-G2, -D1 and -D2 each minus Curia-2, COLIPRI-CRM and Finetuned DINOv2. Each task
is one family: every delta also gets a Holm-adjusted p-value over that task's fifteen
comparisons, per metric.
--pairs added: the two comparisons added after the planned results were seen,
DALE-CT-D1 minus DALE-CT-G1 and DALE-CT-D2 minus DALE-CT-G2. They get no Holm
adjustment; the paper calls them significant only when p < 0.05/17.
Pairs whose models have no per_run results are skipped; with --require-all a model
without them is an error instead.
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

N_RESAMPLES = 2000
TASK_SEED = {"ctrate": 2024, "rad_frozen": 2025, "rad_retrained": 2025}
CI = (2.5, 97.5)

# The five DALE-CT models, in order: each adds one use of annotations to the one before.
MODELS = ["dale_ct_u", "dale_ct_g1", "dale_ct_g2", "dale_ct_d1", "dale_ct_d2"]
TASKS = ("ctrate", "rad_frozen", "rad_retrained")
STEPS = [("dale_ct_g1", "dale_ct_u"), ("dale_ct_g2", "dale_ct_g1"),
         ("dale_ct_d1", "dale_ct_g2"), ("dale_ct_d2", "dale_ct_d1"),
         ("dale_ct_g2", "dale_ct_u"), ("dale_ct_d2", "dale_ct_u")]
VS_BASELINES = [(m, base) for m in ("dale_ct_g2", "dale_ct_d1", "dale_ct_d2")
                for base in ("curia_2", "colipri", "dinov2_finetuned")]
PLANNED_PAIRS = {task: STEPS + VS_BASELINES for task in TASKS}
ADDED_PAIRS = {task: [("dale_ct_d1", "dale_ct_g1"), ("dale_ct_d2", "dale_ct_g2")] for task in TASKS}


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def macro(y_true, y_prob):
    try:
        return (roc_auc_score(y_true, y_prob, average="macro"),
                average_precision_score(y_true, y_prob, average="macro"))
    except ValueError:
        return 0.0, 0.0


def load_runs(per_run, model, task):
    """[(seed, y_true, y_prob, test_volume_names)] for the seeds the estimand uses."""
    seeds = sorted(int(p.rsplit("seed", 1)[1].split(".")[0])
                   for p in glob.glob(os.path.join(per_run, f"{model}_{task}_seed*.npz")))
    if task == "ctrate":
        seeds = [s for s in seeds if s == 0]
    runs = []
    for s in seeds:
        z = np.load(os.path.join(per_run, f"{model}_{task}_seed{s}.npz"))
        meta = json.load(open(os.path.join(per_run, f"{model}_{task}_seed{s}.json")))
        runs.append((s, z["y_true"], z["y_prob"], meta["test_volume_names"]))
    return runs


def resample_scores(args):
    """(model, seed, n_resamples x 2 array of [auroc, auprc]) on shared indices."""
    model, seed, y_true, y_prob, task_seed = args
    n = y_true.shape[0]
    idx = np.random.default_rng(task_seed).integers(0, n, size=(N_RESAMPLES, n))
    return model, seed, np.array([macro(y_true[i], y_prob[i]) for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pairs", choices=["planned", "added"], default="planned")
    ap.add_argument("--require-all", action="store_true",
                    help="stop if a model has no per_run results for a task, instead of "
                         "skipping its pairs (which shrinks that task's Holm family)")
    a = ap.parse_args()
    planned = a.pairs == "planned"
    pair_sets, core, ref = (PLANNED_PAIRS if planned else ADDED_PAIRS), MODELS, "dale_ct_u"

    results = {"settings": {"n_resamples": N_RESAMPLES, "task_seed": TASK_SEED, "ci_percentiles": CI,
                            "estimand": {"ctrate": "seed 0", "rad_*": "mean over available seeds"},
                            "pairs": a.pairs}}
    for task, pairs in pair_sets.items():
        models = sorted({m for p in pairs for m in p} | set(core))
        runs = {m: load_runs(a.per_run, m, task) for m in models}
        missing = [m for m in models if not runs[m]]
        if missing and a.require_all:
            sys.exit(f"[{task}] no per_run results for {missing} (--require-all): stopping rather "
                     f"than dropping their pairs")
        if missing:
            print(f"[{task}] no per_run results for {missing}; skipping their pairs")
        models = [m for m in models if runs[m]]
        runs = {m: runs[m] for m in models}
        pairs = [(A, B) for A, B in pairs if A in runs and B in runs]
        ref_names, ref_true = runs[ref][0][3], runs[ref][0][1]
        jobs = []
        for m, rs in runs.items():
            assert rs, f"no runs for {m} {task}"
            for s, y_true, y_prob, names in rs:
                # Paired resampling needs every model on the same scans in the same order.
                assert names == ref_names, f"{m} seed{s} {task}: test order differs"
                assert np.array_equal(y_true, ref_true), f"{m} seed{s} {task}: labels differ"
                jobs.append((m, s, y_true, y_prob, TASK_SEED[task]))
        with ProcessPoolExecutor(a.workers) as ex:
            dist = {}
            for m, s, d in ex.map(resample_scores, jobs):
                dist.setdefault(m, []).append(d)
        # Estimand per resample: mean over the model's seeds (one seed on CT-RATE).
        est = {m: np.mean(ds, axis=0) for m, ds in dist.items()}
        point = {m: np.mean([macro(yt, yp) for _, yt, yp, _ in runs[m]], axis=0) for m in models}
        degenerate = {m: int(np.sum(est[m][:, 0] == 0.0)) for m in models}

        per_model = {}
        for m in models:
            lo, hi = np.percentile(est[m], CI, axis=0)
            per_model[m] = {"seeds": [s for s, *_ in runs[m]],
                            "auroc": [float(point[m][0]), float(lo[0]), float(hi[0])],
                            "auprc": [float(point[m][1]), float(lo[1]), float(hi[1])],
                            "degenerate_resamples": degenerate[m]}
            if task == "ctrate":  # reproduce the per-run interval stored by run_error_bars.py
                stored = json.load(open(os.path.join(a.per_run, f"{m}_ctrate_seed0.json")))["bootstrap"]["macro"]
                for k, j in (("auroc", 0), ("auprc", 1)):
                    assert np.allclose([lo[j], hi[j]], stored[k], atol=1e-9), (m, k, lo[j], hi[j], stored[k])

        deltas = []
        for A, B in pairs:
            d = est[A] - est[B]
            row = {"a": A, "b": B}
            for k, j in (("auroc", 0), ("auprc", 1)):
                lo, hi = np.percentile(d[:, j], CI)
                frac_le0 = float(np.mean(d[:, j] <= 0))
                row[k] = {"delta": float(point[A][j] - point[B][j]), "ci": [float(lo), float(hi)],
                          "p_two_sided": float(min(1.0, 2 * min(frac_le0, 1 - frac_le0))),
                          "ci_excludes_zero": bool(lo > 0 or hi < 0)}
            deltas.append(row)
        if planned:  # one family per task, per metric
            for k in ("auroc", "auprc"):
                for row, p_adj in zip(deltas, holm([r[k]["p_two_sided"] for r in deltas])):
                    row[k]["p_holm"] = p_adj
                    row[k]["holm_family_size"] = len(deltas)
        results[task] = {"n_test": int(ref_true.shape[0]), "per_model": per_model, "deltas": deltas}
        print(f"[{task}] n_test={ref_true.shape[0]} models={len(models)} "
              f"degenerate resamples: { {m: v for m, v in degenerate.items() if v} }")
        for r in deltas:
            holm_p = {k: f" holm={r[k]['p_holm']:.3f}" if "p_holm" in r[k] else "" for k in ("auroc", "auprc")}
            print(f"  {r['a']:>20s} - {r['b']:<20s} AUROC {r['auroc']['delta']:+.3f} "
                  f"[{r['auroc']['ci'][0]:+.3f}, {r['auroc']['ci'][1]:+.3f}] p={r['auroc']['p_two_sided']:.3f}"
                  f"{holm_p['auroc']}  AUPRC {r['auprc']['delta']:+.3f} [{r['auprc']['ci'][0]:+.3f}, "
                  f"{r['auprc']['ci'][1]:+.3f}] p={r['auprc']['p_two_sided']:.3f}{holm_p['auprc']}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
