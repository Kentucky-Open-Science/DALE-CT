#!/usr/bin/env python
"""
Checks for the dense (slice- and patch-level) probe pipeline (protocols dense_v4 and dense_v5).

Synthetic, CPU (`python tests/test_dense_probes.py`, or pytest):
  * Cropped256Preprocessor returns the box its crop used; the CPU body mask and crop
    boxes equal the preprocessor's, chunk by chunk;
  * TokenPooler labels equal the image path itself: one-hot label channels pushed through
    roi_align with the preprocessor's box (+ the nearest 252 resize) and averaged per
    patch, for both token grids, square and clamped non-square boxes;
  * TS names follow the TotalSegmentator v2 label-ID map (10-14 lungs, 51 heart, ...);
  * the ground-truth worker on synthetic NIfTI masks (label IDs, ReX channel-order check);
  * ViT patch tokens are row-major (token t = row t // G, column t % G), and so are the
    DINOv2-with-registers tokens after CLS + registers (needs transformers; skipped without);
  * the feature format: kept-slice patch tokens equal the full extraction's, and the
    stored crop boxes equal the ground-truth boxes, across two 256-slice chunks;
  * the GPU AP / AUROC equal sklearn's, ties included;
  * the dense_v4 and dense_v5 probe paths end to end on planted signal, the box check,
    and the consolidated table;
  * export_dense_scores.py writes per-row test scores in the layout of the benchmark's
    patient bootstrap, and they reproduce the saved per-class test metrics.

Real data, after the ground-truth stage (extract_model_comparison_groundtruth.py):
    python tests/test_dense_probes.py --skip-synthetic --real <gt dir> \
        --hu-dir <CT-RATE_valid_hu> --ts-dir <TotalSegmentator valid masks> \
        --rex-dir <ReXGroundingCT segmentations> [--n-volumes 12]
checks stored labels against the torch preprocessor's boxes and the roi_align image
path, and mask orientation statistics against flipped controls.
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import model_comparison_view as V  # noqa: E402


def synthetic_hu(D, H, W, seed, wide_from=None):
    """Air around a noisy soft-tissue ellipse and a few specks; from slice `wide_from`
    on the body is wider (a different chunk box). The body must stay thicker than the
    25-pixel erosion, or the mask is empty and the box is the whole slice."""
    rng = np.random.default_rng(seed)
    hu = np.full((D, H, W), -1000.0, np.float32)
    yy, xx = np.mgrid[:H, :W]
    for d in range(D):
        wide = wide_from is not None and d >= wide_from
        cy, cx = H * 0.52 + rng.uniform(-2, 2), W * 0.47 + rng.uniform(-2, 2)
        ry, rx = H * 0.33, W * (0.45 if wide else 0.33)
        body = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        hu[d][body] = rng.normal(40, 150, int(body.sum()))
        hu[d, rng.integers(0, H, 5), rng.integers(0, W, 5)] = 300   # specks the erosion removes
    return hu


def blob_labels(H, W, n_classes, seed):
    rng = np.random.default_rng(seed)
    lab = np.zeros((H, W), np.int64)
    yy, xx = np.mgrid[:H, :W]
    for c in range(1, n_classes + 1):
        for _ in range(3):
            cy, cx, r = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(3, H / 5)
            lab[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = c
    lab[rng.integers(0, H, 40), rng.integers(0, W, 40)] = rng.integers(1, n_classes + 1, 40)
    return lab


def image_path_labels(onehot, box, grid):
    """[T, C] reference: one-hot channels [1, C, H, W] through the encoder's resampling."""
    r0, r1, c0, c1 = box
    rb = torch.tensor([[0, c0, r0, c1, r1]], dtype=torch.float32)
    view = torchvision.ops.roi_align(onehot, rb, output_size=(V.ROI_SIZE, V.ROI_SIZE),
                                     spatial_scale=1.0, aligned=True)
    final, patch = V.GRIDS[grid]
    if final != V.ROI_SIZE:
        view = F.interpolate(view, size=(final, final), mode="nearest")
    return F.avg_pool2d(view, patch)[0].reshape(onehot.shape[1], -1).T.numpy()


# ---------------------------------------------------------------------------
# Synthetic checks
# ---------------------------------------------------------------------------

def test_preprocessor_box():
    hu = torch.from_numpy(synthetic_hu(6, 200, 176, 0))[:, None]
    for target in (None, 252):
        ref = V.Cropped256Preprocessor().process(hu, 256, target)
        out, box = V.Cropped256Preprocessor().process(hu, 256, target, return_box=True)
        assert torch.equal(ref, out), target  # return_box changes nothing else
    # the returned box is the one the crop used
    r0, r1, c0, c1 = box
    rb = torch.tensor([[0, c0, r0, c1, r1]], dtype=torch.float32).repeat(len(hu), 1)
    rb[:, 0] = torch.arange(len(hu))
    crop = torchvision.ops.roi_align(hu, rb, output_size=(256, 256), spatial_scale=1.0, aligned=True)
    assert torch.equal(V.Cropped256Preprocessor().normalize(crop),
                       V.Cropped256Preprocessor().process(hu, 256))
    print("ok  preprocessor: returned box is the crop box")


def test_body_mask_and_boxes():
    pre = V.Cropped256Preprocessor()
    for hu in (synthetic_hu(260, 200, 176, 1, wide_from=256),     # two chunks, two boxes
               synthetic_hu(4, 90, 160, 2, wide_from=0)):         # side > H: clamped, non-square
        boxes = V.volume_crop_boxes(hu)
        for i in range(0, len(hu), V.CHUNK):
            t = torch.from_numpy(hu[i:i + V.CHUNK])[:, None]
            assert np.array_equal(V.body_mask_np(hu[i:i + V.CHUNK]), pre.compute_body_mask(t)[:, 0].numpy())
            _, box = pre.process(t, return_box=True)
            assert (boxes[i:i + V.CHUNK] == box).all(), (boxes[i], box)
        print(f"ok  CPU body mask and boxes equal the preprocessor: {sorted({tuple(map(int, b)) for b in boxes})}")
        assert (boxes[:, 1] - boxes[:, 0] < hu.shape[1]).all() or (boxes[:, 3] - boxes[:, 2] < hu.shape[2]).all()
    assert boxes[0][1] - boxes[0][0] != boxes[0][3] - boxes[0][2], "expected a clamped non-square box"


def test_token_pooler_matches_image_path():
    cases = [((200, 176), synthetic_hu(1, 200, 176, 3)), ((90, 160), synthetic_hu(1, 90, 160, 4, wide_from=0)),
             ((512, 512), synthetic_hu(1, 512, 512, 5))]
    for (H, W), hu in cases:
        box = V.volume_crop_boxes(hu)[0]
        n = 6
        lab = blob_labels(H, W, n, seed=H + W)
        onehot = torch.from_numpy(np.stack([lab == c for c in range(1, n + 1)]).astype(np.float32))[None]
        for grid in V.GRIDS:
            pool = V.TokenPooler(box, (H, W), grid)
            ref = image_path_labels(onehot, box, grid)
            got = pool.classes(lab, n)
            assert got.shape == (grid * grid, n)
            err = np.abs(got - ref).max()
            assert err < 1e-5, (H, W, grid, err)
            assert np.abs(pool.binary(lab == 3) - ref[:, 2]).max() < 1e-5
            # coverage of a full map is 1 on every token whose footprint is inside the image
            assert np.abs(pool.binary(np.ones((H, W), bool)) - 1).max() < 1e-6
        print(f"ok  TokenPooler == roi_align image path, {H}x{W} box {tuple(map(int, box))}, grids {list(V.GRIDS)} "
              f"(max err {err:.1e})")


def test_patch_token_order():
    import timm
    from utils.hf_backbone_loader import extract_patch_tokens
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, in_chans=1,
                              img_size=256, dynamic_img_size=True).eval()
    model.blocks = torch.nn.Sequential()
    model.norm = torch.nn.Identity()
    with torch.no_grad():
        model.pos_embed.zero_()
        model.patch_embed.proj.bias.zero_()
    for i, j in ((0, 0), (3, 11), (15, 2)):
        x = torch.zeros(1, 1, 256, 256)
        x[..., i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = 1
        with torch.no_grad():
            tok = extract_patch_tokens(model, x, "timm", 0)[0]
        assert torch.nonzero(tok.abs().sum(1) > 0).flatten().tolist() == [i * 16 + j]
    print("ok  timm patch tokens are row-major (token i * 16 + j = patch row i, column j)")


def test_v4_feature_format():
    import timm
    import ctrate_generate_embeddings_model_comparison as E
    torch.manual_seed(0)
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, in_chans=1,
                              img_size=256, dynamic_img_size=True).eval()
    spec = {"backbone_type": "timm", "num_register_tokens": 0, "embed_dim": 192}
    hu = synthetic_hu(262, 160, 192, 6, wide_from=256)
    vols = [(torch.from_numpy(hu)[None], torch.zeros(1), ["valid_0_a_1.npy"])]
    with tempfile.TemporaryDirectory() as tmp:
        full, v4 = os.path.join(tmp, "full"), os.path.join(tmp, "v4")
        E.run_embedding_extraction(model, spec, vols, full)
        E.run_embedding_extraction(model, spec, vols, v4, patch_slice_step=4)
        a = np.load(os.path.join(full, "valid_0_a_1.npz"))
        b = np.load(os.path.join(v4, "valid_0_a_1.npz"))
        keep = V.patch_slice_indices(len(hu), 4)
        assert set(b.files) == {"cls", "patch", "patch_slices", "crop_boxes"}
        assert b["cls"].dtype == np.float16 and b["patch"].dtype == np.float16
        assert np.array_equal(b["patch_slices"], keep) and keep[-1] == 260
        assert np.array_equal(b["crop_boxes"], V.volume_crop_boxes(hu))
        assert len(np.unique(b["crop_boxes"], axis=0)) == 2
        np.testing.assert_allclose(b["cls"], a["cls"], rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(b["patch"], a["patch"][keep], rtol=2e-3, atol=2e-3)
        assert E._validate_npz(os.path.join(v4, "valid_0_a_1.npz"),
                               ("cls", "patch", "patch_slices", "crop_boxes"), read_arrays=False)
        assert not [f for f in os.listdir(v4) if f.endswith(".tmp")]
    print("ok  v4 features: kept-slice patch tokens == full extraction, boxes == ground-truth boxes")


def test_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    import run_model_comparison_probes as P
    rng = np.random.default_rng(0)
    for n, ties in ((50, False), (400, True), (3000, True)):
        y = rng.random(n) < 0.15
        y[:2] = [True, False]
        s = rng.normal(size=n) + y
        if ties:
            s = np.round(s, 1)
        ap, auc = P.binary_ap_auroc(torch.from_numpy(s).float(), torch.from_numpy(y))
        assert abs(ap - average_precision_score(y, s.astype(np.float32))) < 1e-6
        assert abs(auc - roc_auc_score(y, s.astype(np.float32))) < 1e-6
    # batched selection metric == mean of the per-class APs over the valid columns
    S = torch.from_numpy(np.round(rng.normal(size=(5000, 70)), 1)).float()
    Y = torch.from_numpy(rng.random((5000, 70)) < np.linspace(0.0005, 0.3, 70))
    S += Y.float()
    valid = P._valid_classes(Y, 5)
    ref = np.mean([average_precision_score(Y[:, c].numpy(), S[:, c].numpy()) for c in torch.nonzero(valid).flatten()])
    assert 0 < valid.sum() < 70 and abs(P._macro_auprc(S, Y, valid, chunk=16) - ref) < 1e-6
    print("ok  AP / AUROC equal sklearn (with ties); batched macro AUPRC equals the per-class mean")


def test_l2_probe_matches_sklearn():
    """fit_l2_logreg (preconditioned float64 L-BFGS, mean BCE + lam/2 ||W||^2) reaches its
    gradient tolerance and equals sklearn's logistic regression with C = 1 / (lam n), also
    with correlated features, rare classes and small lambda; a warm start reaches the same
    optimum; ties in the CV metric go to the larger lambda."""
    from sklearn.linear_model import LogisticRegression
    import run_model_comparison_probes as P
    rng = np.random.default_rng(0)
    n, d, c = 3000, 24, 3
    X = (rng.normal(size=(n, d)) * rng.uniform(0.5, 3, size=d) + rng.normal(size=d)).astype(np.float32)
    Y = (X @ rng.normal(size=(d, c)) * 0.3 + rng.normal(size=(n, c)) * 2 > 1.0).astype(np.float32)
    Xt, Yt = torch.from_numpy(X).half(), torch.from_numpy(Y)
    mean, std = P._mean_std(Xt)
    Xs = (Xt.double() - mean.double()) / std.double()
    Xv, V, evals = P._l2_basis(Xs)
    for lam in (1e-3, 1e-1):
        W, b, info = P.fit_l2_logreg(Xv, V, evals, Yt, lam, tol=1e-8)
        assert info["converged"] and info["max_abs_grad"] <= 1e-8 and W.dtype == torch.float64, info
        for j in range(c):
            ref = LogisticRegression(C=1 / (lam * n), tol=1e-12, max_iter=100000).fit(Xs.numpy(), Y[:, j])
            assert np.abs(ref.coef_[0] - W[:, j].numpy()).max() < 1e-5, (lam, j)
            assert abs(ref.intercept_[0] - float(b[j])) < 1e-5, (lam, j)
    # harder: correlated features (covariance eigenvalues ~9 down to ~1e-5), a rare class
    # (2% positives) and an imbalanced one (20%), small lambda; reference: sklearn's Newton
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    X2 = ((rng.normal(size=(n, d)) * np.logspace(0, -3, d)) @ Q.T + rng.normal(size=d)).astype(np.float32)
    z = X2 @ rng.normal(size=(d, c)) * 2 + rng.logistic(size=(n, c))
    Y2 = (z > np.array([np.quantile(z[:, j], q) for j, q in enumerate((0.98, 0.8, 0.5))])).astype(np.float32)
    X2t = torch.from_numpy(X2).half()
    m2, s2 = P._mean_std(X2t)
    Xs2 = (X2t.double() - m2.double()) / s2.double()
    basis2 = P._l2_basis(Xs2)
    assert float(basis2[2].max() / basis2[2].min()) > 1e5
    for lam in (1e-5, 1e-3):
        W, b, info = P.fit_l2_logreg(*basis2, torch.from_numpy(Y2), lam, tol=1e-7, max_iter=5000)
        assert info["converged"], (lam, info)
        for j in range(c):
            ref = LogisticRegression(C=1 / (lam * n), solver="newton-cholesky", tol=1e-12,
                                     max_iter=1000).fit(Xs2.numpy(), Y2[:, j])
            assert np.abs(ref.coef_[0] - W[:, j].numpy()).max() < 1e-5, (lam, j)
            assert abs(ref.intercept_[0] - float(b[j])) < 1e-5, (lam, j)
    W1, b1, _ = P.fit_l2_logreg(Xv, V, evals, Yt, 1e-3, tol=1e-8)
    W2, b2, info2 = P.fit_l2_logreg(Xv, V, evals, Yt, 1e-3, W0=W1 * 0.5, b0=b1 + 1.0, tol=1e-8)
    assert info2["converged"] and torch.allclose(W2, W1, atol=1e-6) and torch.allclose(b2, b1, atol=1e-6)
    # an iteration cap below what the tolerance needs is reported, not hidden
    _, _, info = P.fit_l2_logreg(Xv, V, evals, Yt, 1e-3, max_iter=3, tol=1e-8)
    assert not info["converged"] and info["iterations"] == 3 and info["stop"] == "max_iter", info
    # a tolerance below float64 resolution ends as a stall at the floor, not at max_iter
    _, _, info = P.fit_l2_logreg(Xv, V, evals, Yt, 1e-3, max_iter=3000, tol=1e-15)
    assert not info["converged"] and info["stop"] == "stalled" and info["iterations"] < 3000, info
    cv = {"0.01": {"macro_auprc": 0.4}, "0.1": {"macro_auprc": 0.5}, "1.0": {"macro_auprc": 0.5}}
    assert P._select_lambda(cv, [0.01, 0.1, 1.0]) == 1.0
    print("ok  L2 probe (preconditioned float64 L-BFGS) converges, equals sklearn (C = 1/(lam n); also correlated "
          "features, 2% class, lambda 1e-5) and its warm start; capped and stalled fits are flagged; CV ties go "
          "to the larger lambda")


def test_patient_folds_and_rule():
    import run_model_comparison_probes as P
    rng = np.random.default_rng(1)
    patient = torch.from_numpy(np.repeat(rng.permutation(40), rng.integers(1, 30, size=40)))
    fold = P._patient_folds(patient, 5, seed=0)
    for p in torch.unique(patient):
        assert torch.unique(fold[patient == p]).numel() == 1          # a patient sits in one fold
    per_fold = [torch.unique(patient[fold == f]).numel() for f in range(5)]
    assert sorted(per_fold) == [8] * 5 and torch.equal(fold, P._patient_folds(patient, 5, seed=0))
    assert not torch.equal(fold, P._patient_folds(patient, 5, seed=1))
    # class rule: distinct positive patients, not positive rows
    y = torch.zeros(len(patient), 3, dtype=torch.bool)
    y[patient == 3, 0] = True                                          # many rows, one patient
    for q in (1, 2, 3, 4, 5):
        y[(patient == q).nonzero()[0], 1] = True                       # one row each, five patients
    y[:, 2] = True                                                     # no negative
    assert P._valid_classes_patients(y, patient, 5).tolist() == [False, True, False]
    assert P._class_validity(y, patient, {"min_positive_patients": 5}).tolist() == [False, True, False]
    assert P._class_validity(y, patient, {"min_positive_samples": 5}).tolist() == [int(y[:, 0].sum()) >= 5, True, False]
    print("ok  CV folds keep patients whole (8 per fold, seeded); class rule counts positive patients")


def _write_toy_dense(root, rng, n_rex=3, n_ts=4, dim=16, D=12, step=4):
    splits = {"train": [f"valid_{i}_a_1.nii.gz" for i in range(12)],
              "val": [f"valid_{i}_a_1.nii.gz" for i in range(12, 16)],
              "test": [f"valid_{i}_a_1.nii.gz" for i in range(16, 20)]}
    gt, emb = os.path.join(root, "gt"), os.path.join(root, "emb", "toy", "cropped_256")
    for d in (os.path.join(gt, "rex"), os.path.join(gt, "totalseg"), emb):
        os.makedirs(d)
    weights = {"rex": rng.normal(size=(dim, n_rex)), "totalseg": rng.normal(size=(dim, n_ts))}
    keep = V.patch_slice_indices(D, step)
    boxes = np.tile(np.array([10, 90, 5, 85], np.int32), (D, 1))
    for vols in splits.values():
        for vol in vols:
            base = vol.replace(".nii.gz", "")
            xc, xp = rng.normal(size=(D, dim)), rng.normal(size=(len(keep), 256, dim))
            for task, w in weights.items():
                def lab(x):
                    pres = x @ w + 0.5 * rng.normal(size=x.shape[:-1] + (w.shape[1],)) > 1.5
                    return (pres * rng.uniform(0.2, 1, pres.shape) if task == "totalseg" else pres).astype(np.float32)
                np.savez_compressed(os.path.join(gt, task, base + ".npz"), crop_boxes=boxes, patch_slices=keep,
                                    cls_g16=lab(xc), patch_g16=lab(xp))
            np.savez(os.path.join(emb, base + ".npz"), cls=xc.astype(np.float16), patch=xp.astype(np.float16),
                     patch_slices=keep, crop_boxes=boxes)
    with open(os.path.join(gt, "patient_splits.json"), "w") as f:
        json.dump(splits, f)
    with open(os.path.join(gt, "classes.json"), "w") as f:
        json.dump({"rex": [f"r{i}" for i in range(n_rex)], "totalseg": [f"t{i}" for i in range(n_ts)]}, f)
    return gt, emb


def test_dense_v4_end_to_end():
    import run_model_comparison_probes as P
    config = {"protocol": "dense_v4", "models": ["toy"], "display_names": {"toy": "Toy"},
              "paths": {"groundtruth": "gt", "embeddings": "emb", "method": "cropped_256",
                        "probes": "probes_{task}", "table": "table"},
              "tasks": {"rex": {"train_target": "presence"}, "totalseg": {"train_target": "coverage"}},
              "probe": {"seed": 0, "min_positive_samples": 5, "learning_rates": [1e-5, 3e-3, 3.0],
                        "plateau_check_factor": 2, "cls": {"epochs": 10, "batch_size": 32},
                        "patch": {"epochs": 3, "batch_size": 512}}}
    with tempfile.TemporaryDirectory() as root:
        gt, emb = _write_toy_dense(root, np.random.default_rng(0))
        P.run_dense(config, root, ["toy"], ["cls", "patch"], False, torch.device("cpu"))
        for task in ("rex", "totalseg"):
            for pt in ("cls", "patch"):
                with open(os.path.join(root, f"probes_{task}", "toy", pt, "best_metrics.json")) as f:
                    r = json.load(f)
                t = r["test_metrics"]
                assert t["macro_auroc"] > 0.8 and t["n_valid_classes"] > 0, (task, pt, t["macro_auroc"])
                lrs = r["lr_results"]   # selection: the first LR with the best val metric
                assert float(max(lrs, key=lambda k: lrs[k]["val_metric"])) == r["best_lr"]
                assert r["lr_interior"] == (r["best_lr"] not in (1e-5, 3.0))
                assert r["best_val_metric"] == max(lrs[k]["val_metric"] for k in lrs)
                assert set(r["plateau_check"]) >= {"val_metric", "delta_val", "test_macro_auprc"}
                print(f"ok  toy {task:8s} {pt:5s}: test AUROC {t['macro_auroc']:.3f} AUPRC {t['macro_auprc']:.3f}, "
                      f"lr {r['best_lr']:g}, epoch {r['best_epoch']}, plateau delta {r['plateau_check']['delta_val']:+.4f}")
        # evaluation positives are presence (coverage > 0) on the test split
        cov = np.concatenate([np.load(os.path.join(gt, "totalseg", f"valid_{i}_a_1.npz"))["patch_g16"].reshape(-1, 4)
                              for i in range(16, 20)])
        with open(os.path.join(root, "probes_totalseg", "toy", "patch", "best_metrics.json")) as f:
            pc = json.load(f)["test_metrics"]["per_class"]
        assert [pc[f"t{c}"]["eval_positive_count"] for c in range(4)] == (cov > 0).sum(0).tolist()
        P.consolidate_dense(config, root)
        with open(os.path.join(root, "table", "dense_probes.json")) as f:
            table = json.load(f)
        assert not table["missing"] and len(table["rows"][0]) == 2 + 4
        # a crop-box mismatch between features and labels is an error
        f = os.path.join(emb, "valid_13_a_1.npz")
        z = dict(np.load(f))
        z["crop_boxes"] = z["crop_boxes"] + 1
        np.savez(f, **z)
        try:
            P.load_dense_data(gt, emb, config["tasks"], torch.device("cpu"))
        except ValueError as e:
            assert "crop boxes" in str(e)
        else:
            raise AssertionError("box mismatch not detected")
    print("ok  v4 probes end to end; presence evaluation; table written; box mismatch detected")


def test_dense_v5_end_to_end():
    """Protocol v5: CLS probes by L2 logistic regression with lambda from patient-grouped
    CV on train + val (deterministic), patch probes by SGD, patient class rule."""
    import run_model_comparison_probes as P
    lams = [1e-3, 1e-2, 0.1, 1.0, 10.0]
    config = {"protocol": "dense_v5", "models": ["toy"], "display_names": {"toy": "Toy"},
              "paths": {"groundtruth": "gt", "embeddings": "emb", "method": "cropped_256",
                        "probes": "probes_{task}", "table": "table"},
              "tasks": {"rex": {"train_target": "presence"}, "totalseg": {"train_target": "coverage"}},
              "probe": {"seed": 0, "min_positive_patients": 2, "learning_rates": [1e-5, 3e-3, 3.0],
                        "plateau_check_factor": 2,
                        "cls": {"method": "l2_cv", "lambdas": lams, "folds": 3, "fold_seed": 0, "grad_tol": 1e-6},
                        "patch": {"method": "sgd", "epochs": 3, "batch_size": 512}}}
    with tempfile.TemporaryDirectory() as root:
        _write_toy_dense(root, np.random.default_rng(0))
        P.run_dense(config, root, ["toy"], ["cls", "patch"], False, torch.device("cpu"))
        res = {}
        for task in ("rex", "totalseg"):
            for pt in ("cls", "patch"):
                with open(os.path.join(root, f"probes_{task}", "toy", pt, "best_metrics.json")) as f:
                    r = res[task, pt] = json.load(f)
                t = r["test_metrics"]
                assert r["protocol"] == "dense_v5" and t["class_rule"].startswith(">= 2 positive patients")
                assert t["macro_auroc"] > 0.8 and t["n_valid_classes"] > 0, (task, pt, t["macro_auroc"])
                if pt == "cls":
                    assert r["method"] == "l2_cv" and r["best_lambda"] in lams and set(r["cv"]) == {str(x) for x in lams}
                    assert r["best_lambda"] == max(lams, key=lambda x: (r["cv"][str(x)]["macro_auprc"], x))
                    assert r["lambda_interior"] == (r["best_lambda"] not in (lams[0], lams[-1]))
                    assert r["n_train"] == 16 * 12                     # refit on train + val slices
                    cv_conv = r["convergence"]                         # every fit recorded and converged
                    assert cv_conv["converged_at_selected_lambda"] and not cv_conv["excluded_lambdas"]
                    assert r["refit"]["converged"]
                    assert all(len(cv_conv["cv_fits"][str(x)]) == 3 for x in lams)
                    assert set(cv_conv["refit_path"]) == {str(x) for x in lams if x >= r["best_lambda"]}
                    assert set(r["valid_classes"]) == {"cv", "test"}
                    sel = f"lambda {r['best_lambda']:g}, refit {r['refit']['iterations']} iterations"
                else:
                    assert r["method"] == "sgd" and set(r["valid_classes"]) == {"val", "test"}
                    sel = f"lr {r['best_lr']:g}, plateau delta {r['plateau_check']['delta_val']:+.4f}"
                print(f"ok  toy v5 {task:8s} {pt:5s}: test AUROC {t['macro_auroc']:.3f} AUPRC {t['macro_auprc']:.3f}, {sel}")
        # the L2 probe is deterministic: a rerun gives the same lambda and test metrics
        data = P.load_dense_data(os.path.join(root, "gt"), os.path.join(root, "emb", "toy", "cropped_256"),
                                  config["tasks"], torch.device("cpu"))
        _, again = P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
        assert again["best_lambda"] == res["rex", "cls"]["best_lambda"]
        assert abs(again["test_metrics"]["macro_auroc"] - res["rex", "cls"]["test_metrics"]["macro_auroc"]) < 1e-6
        P.consolidate_dense(config, root)
        with open(os.path.join(root, "table", "dense_probes.json")) as f:
            table = json.load(f)
        assert table["protocol"] == "dense_v5" and not table["missing"]
        assert table["rows"][0]["rex_cls"]["method"] == "l2_cv" and table["rows"][0]["rex_patch"]["method"] == "sgd"
        assert table["rows"][0]["rex_cls"]["convergence"]["converged_at_selected_lambda"]
        assert all(table["common_classes"][c]["models"] == ["toy"] for c in table["columns"])

        # A lambda with an unconverged CV fit is not a candidate (all folds or one of three);
        # no candidate, or an unconverged refit at the selected lambda, raises; a CV tie
        # among the candidates goes to the larger lambda even when a better lambda is out.
        real_fit, n_refit, best0 = P.fit_l2_logreg, 16 * 12, res["rex", "cls"]["best_lambda"]

        def capped(cond):
            def fit(Xv, V, evals, Y, lam, *a, **kw):
                W, b, info = real_fit(Xv, V, evals, Y, lam, *a, **kw)
                return W, b, (dict(info, converged=False, stop="max_iter") if cond(Xv.shape[0], lam) else info)
            return fit

        def first_fold_capped(lam0):                       # only the first CV fit at lam0
            seen = []

            def fit(Xv, V, evals, Y, lam, *a, **kw):
                W, b, info = real_fit(Xv, V, evals, Y, lam, *a, **kw)
                if Xv.shape[0] < n_refit and lam == lam0:
                    seen.append(lam)
                    if len(seen) == 1:
                        info = dict(info, converged=False, stop="max_iter")
                return W, b, info
            return fit

        real_mm = P.macro_metrics

        def scripted_cv(auprc):                             # CV macro AUPRC per lambda, ascending
            calls = []

            def mm(*a, **kw):
                m = real_mm(*a, **kw)
                if len(calls) < len(auprc):
                    m = dict(m, macro_auprc=auprc[len(calls)])
                calls.append(1)
                return m
            return mm

        try:
            P.fit_l2_logreg = capped(lambda rows, lam: rows < n_refit and lam <= best0)
            _, r = P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
            ok = [x for x in lams if x > best0]
            assert set(r["convergence"]["excluded_lambdas"]) == {str(x) for x in lams if x <= best0}
            assert r["best_lambda"] == max(ok, key=lambda x: (r["cv"][str(x)]["macro_auprc"], x))
            assert r["lambda_interior"] == (r["best_lambda"] not in (ok[0], ok[-1]))
            P.fit_l2_logreg = first_fold_capped(best0)     # 2 of 3 folds converged at the winner
            _, r = P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
            ex = r["convergence"]["excluded_lambdas"]
            assert list(ex) == [str(best0)] and len(ex[str(best0)]) == 1, ex
            assert ex[str(best0)][0].startswith("fold 0: max_iter") and r["cv"][str(best0)]["folds_converged"] == 2
            ok = [x for x in lams if x != best0]
            assert r["best_lambda"] == max(ok, key=lambda x: (r["cv"][str(x)]["macro_auprc"], x))
            assert r["convergence"]["converged_at_selected_lambda"]
            P.fit_l2_logreg = capped(lambda rows, lam: rows < n_refit)
            try:
                P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
            except RuntimeError as e:
                assert "no lambda has all 3 CV fits converged" in str(e), str(e)
            else:
                raise AssertionError("selection without a converged lambda")
            P.fit_l2_logreg = capped(lambda rows, lam: rows < n_refit and lam == lams[0])
            P.macro_metrics = scripted_cv([0.9, 0.5, 0.7, 0.7, 0.1])   # 1e-3 best but out; 0.1 = 1.0
            _, r = P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
            assert list(r["convergence"]["excluded_lambdas"]) == [str(lams[0])]
            assert r["best_lambda"] == 1.0 and r["lambda_interior"], r["best_lambda"]
            P.macro_metrics = real_mm
            P.fit_l2_logreg = capped(lambda rows, lam: rows == n_refit)
            try:
                P.run_dense_probe_l2cv(data, "rex", "cls", ["r0", "r1", "r2"], config)
            except RuntimeError as e:
                assert "refit at the selected lambda" in str(e), str(e)
            else:
                raise AssertionError("unconverged refit accepted")
        finally:
            P.fit_l2_logreg, P.macro_metrics = real_fit, real_mm

        # Consolidation compares models per column: a second model with the same results
        # passes; other volumes fail, and so does a cell unconverged at its selected lambda
        # (refit or one CV fit); class differences are listed, and test macros (CLS and
        # patch) use the classes common to the column's models.
        import shutil
        for task in ("rex", "totalseg"):
            shutil.copytree(os.path.join(root, f"probes_{task}", "toy"), os.path.join(root, f"probes_{task}", "toy2"))
        config2 = dict(config, models=["toy", "toy2"])
        P.consolidate_dense(config2, root)

        def edit(task, pt, fn):
            f = os.path.join(root, f"probes_{task}", "toy2", pt, "best_metrics.json")
            with open(f) as fh:
                r = json.load(fh)
            fn(r)
            with open(f, "w") as fh:
                json.dump(r, fh)

        pown = res["rex", "patch"]["test_metrics"]
        popped = res["rex", "patch"]["valid_classes"]["test"][-1]
        edit("rex", "patch", lambda r: r["valid_classes"]["test"].pop())   # toy2 does not evaluate it
        P.consolidate_dense(config2, root)
        with open(os.path.join(root, "table", "dense_probes.json")) as f:
            table = json.load(f)
        assert any(n.startswith("rex_patch test classes") for n in table["class_differences"])
        pkeep = [k for k in res["rex", "patch"]["valid_classes"]["test"] if k != popped]
        assert table["common_classes"]["rex_patch"] == {"models": ["toy", "toy2"], "n_classes": len(pkeep),
                                                        "classes": pkeep}
        for row, dropped in zip(table["rows"], ([popped], [])):
            cell = row["rex_patch"]
            assert cell["classes_dropped"] == dropped and cell["n_valid_classes"] == len(pkeep), cell
            assert abs(cell["auprc"] - np.mean([pown["per_class"][k]["auprc"] for k in pkeep])) < 1e-12
            assert abs(cell["auroc"] - np.mean([pown["per_class"][k]["auroc"] for k in pkeep])) < 1e-12
            assert cell["auprc_own"] == pown["macro_auprc"]
        assert table["rows"][0]["totalseg_patch"]["classes_dropped"] == []

        own = res["rex", "cls"]["test_metrics"]
        gone = res["rex", "cls"]["valid_classes"]["test"][-1]

        def drop_class(r):                                  # toy2 does not evaluate class `gone`
            r["valid_classes"]["test"].remove(gone)
            r["test_metrics"]["per_class"][gone] = {"sufficient_data": False}

        edit("rex", "cls", drop_class)
        P.consolidate_dense(config2, root)
        with open(os.path.join(root, "table", "dense_probes.json")) as f:
            table = json.load(f)
        cell = table["rows"][0]["rex_cls"]                  # toy: macro over the common classes
        keep = [k for k in res["rex", "cls"]["valid_classes"]["test"] if k != gone]
        assert cell["classes_dropped"] == [gone] and cell["n_valid_classes"] == len(keep)
        assert abs(cell["auroc"] - np.mean([own["per_class"][k]["auroc"] for k in keep])) < 1e-12
        assert cell["auroc_own"] == own["macro_auroc"]
        assert any(n.startswith("rex_cls test classes") for n in table["class_differences"])
        shutil.copy(os.path.join(root, "probes_rex", "toy", "cls", "best_metrics.json"),
                    os.path.join(root, "probes_rex", "toy2", "cls", "best_metrics.json"))
        for change, expect in ((lambda r: r["n_volumes"].update(test=3), "rex_cls: toy2 has volumes"),
                               (lambda r: r["convergence"]["refit"].update(converged=False),
                                "not converged at the selected lambda"),
                               (lambda r: r["convergence"]["cv_at_selected_lambda"][1].update(converged=False),
                                "not converged at the selected lambda")):
            edit("rex", "cls", change)
            try:
                P.consolidate_dense(config2, root)
            except ValueError as e:
                assert expect in str(e), str(e)
            else:
                raise AssertionError(f"consolidation accepted: {expect}")
            shutil.copy(os.path.join(root, "probes_rex", "toy", "cls", "best_metrics.json"),
                        os.path.join(root, "probes_rex", "toy2", "cls", "best_metrics.json"))

        # Every split volume of the label set needs features: a missing file is an error,
        # unless volume_names.json (gt stage with --limit-per-split) leaves the volume out.
        gt, emb = os.path.join(root, "gt"), os.path.join(root, "emb", "toy", "cropped_256")
        os.remove(os.path.join(emb, "valid_14_a_1.npz"))
        try:
            P.load_dense_data(gt, emb, config["tasks"], torch.device("cpu"))
        except FileNotFoundError as e:
            assert "valid_14_a_1 (features)" in str(e), str(e)
        else:
            raise AssertionError("missing features not detected")
        with open(os.path.join(gt, "volume_names.json"), "w") as f:
            json.dump([f"valid_{i}_a_1.nii.gz" for i in range(20) if i != 14], f)
        assert len(P.load_dense_data(gt, emb, config["tasks"], torch.device("cpu"))["val"]["vols"]) == 3
    print("ok  v5 probes end to end (float64 L2 + patient-grouped CV for CLS, converged and deterministic; "
          "patient class rule); unconverged lambdas excluded (all or 1 of 3 folds), CV ties to the larger "
          "eligible lambda, no eligible lambda / unconverged refit / unconverged cell rejected; table "
          "written, CLS and patch macros over the classes common to a column; other volumes and missing "
          "features rejected")


def _load_scores_as_benchmark(scores_dir, models):
    """The reader of the benchmark's ctbench.dense.patient_bootstrap (load_scores and the
    checks of bootstrap_column), copied here so the test does not import across repositories."""
    out = {}
    for m in models:
        with np.load(os.path.join(scores_dir, f"{m}.npz"), allow_pickle=False) as z:
            out[m] = {k: z[k] for k in ("scores", "labels", "patient", "classes")}
    classes = out[models[0]]["classes"]
    patients = np.unique(out[models[0]]["patient"])
    for m in models:
        assert np.array_equal(out[m]["classes"], classes), f"{m}: class order differs"
        assert np.array_equal(np.unique(out[m]["patient"]), patients), f"{m}: test patients differ"
        n = len(out[m]["patient"])
        assert out[m]["scores"].shape == out[m]["labels"].shape == (n, len(classes))
        assert (patients[np.searchsorted(patients, out[m]["patient"])] == out[m]["patient"]).all()
    return out, classes


def test_export_scores():
    """scripts/export_dense_scores.py: per-row test scores of saved v5 probes (CLS l2_cv,
    patch sgd) in the layout of the benchmark's patient bootstrap; per-class test metrics
    recomputed from the exported rows equal the probe run's saved ones."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    import export_dense_scores as X
    import run_model_comparison_probes as P
    config = {"protocol": "dense_v5", "models": ["toy"], "display_names": {"toy": "Toy"},
              "paths": {"groundtruth": "gt", "embeddings": "emb", "method": "cropped_256",
                        "probes": "probes_{task}", "table": "table"},
              "tasks": {"rex": {"train_target": "presence"}, "totalseg": {"train_target": "coverage"}},
              "probe": {"seed": 0, "min_positive_patients": 2, "learning_rates": [1e-5, 3e-3, 3.0],
                        "plateau_check_factor": 2,
                        "cls": {"method": "l2_cv", "lambdas": [1e-2, 0.1, 1.0], "folds": 3, "fold_seed": 0,
                                "grad_tol": 1e-6},
                        "patch": {"method": "sgd", "epochs": 2, "batch_size": 512}}}
    with tempfile.TemporaryDirectory() as root:
        _write_toy_dense(root, np.random.default_rng(1))
        P.run_dense(config, root, ["toy"], ["cls", "patch"], False, torch.device("cpu"))
        cfg_path = os.path.join(root, "dense.json")
        with open(cfg_path, "w") as f:
            json.dump(config, f)
        scores = os.path.join(root, "scores")
        X.main(["--config", cfg_path, "--out-root", root, "--scores-dir", scores])
        worst = {}
        for task in ("rex", "totalseg"):
            for pt in ("cls", "patch"):
                data, classes = _load_scores_as_benchmark(os.path.join(scores, f"{task}_{pt}"), ["toy"])
                d = data["toy"]
                assert d["scores"].dtype == np.float32 and d["labels"].dtype == bool
                assert d["patient"].dtype.kind == "U" and d["classes"].dtype.kind == "U"
                assert set(np.unique(d["patient"])) == {f"valid_{i}" for i in range(16, 20)}
                with open(os.path.join(root, f"probes_{task}", "toy", pt, "best_metrics.json")) as f:
                    saved = json.load(f)
                assert len(d["scores"]) == saved["n_test"] and list(classes) == list(saved["test_metrics"]["per_class"])
                w = 0.0
                for c, name in enumerate(classes):
                    e = saved["test_metrics"]["per_class"][name]
                    assert e["eval_positive_count"] == int(d["labels"][:, c].sum()), (task, pt, name)
                    if e.get("sufficient_data"):
                        y, s = d["labels"][:, c], d["scores"][:, c]
                        w = max(w, abs(average_precision_score(y, s) - e["auprc"]),
                                abs(roc_auc_score(y, s) - e["auroc"]))
                worst[f"{task}_{pt}"] = w
                assert w < 1e-4, (task, pt, w)
    print("ok  exported test scores load as the benchmark bootstrap reads them; per-class test AP / AUROC "
          f"from the exported rows match the saved metrics (max |diff| {max(worst.values()):.1e})")

def test_totalseg_names():
    """TS column k is label ID k + 1 of the TotalSegmentator v2 "total" map, the map the
    masks use (per-class mean HU: lungs 10-14, vertebrae + sacrum 25-50, heart 51,
    aorta 52, ribs 92-115)."""
    import ast
    import extract_model_comparison_groundtruth as G
    name = {i + 1: n for i, n in enumerate(G.TOTALSEG_CLASSES)}
    assert len(name) == G.NUM_TS == 117 and len(set(name.values())) == 117
    assert (name[5], name[51], name[52]) == ("liver", "heart", "aorta")
    assert all(name[i].startswith("lung_") for i in range(10, 15))
    assert name[25] == "sacrum" and all(name[i].startswith("vertebrae_") for i in range(26, 51))
    assert all(name[i].startswith("rib_") for i in range(92, 116)) and name[117] == "costal_cartilages"
    dl = os.path.join(REPO, "test_ct_dataloader.py")  # same map as the training-batch visualizer
    if os.path.exists(dl):
        with open(dl) as f:
            tree = ast.parse(f.read())
        ref = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(getattr(t, "id", None) == "TOTALSEG_CLASSES" for t in n.targets))
        assert ref == name
    print("ok  TS names: column k = label ID k + 1 (10-14 lungs, 51 heart, 52 aorta, 25-50 spine, 92-115 ribs)")


def test_view_gt_volume():
    """The ground-truth worker on synthetic NIfTI masks: shapes, the label/box/token
    path, presence of every labeled class, and the ReX finding-index check."""
    import nibabel as nib
    import extract_model_comparison_groundtruth as G
    D, H, W = 9, 200, 176
    hu = synthetic_hu(D, H, W, 7)
    ts = np.stack([blob_labels(H, W, 5, seed=d) * 20 for d in range(D)])      # IDs 20, 40, ..., 100
    rex = np.zeros((3, H, W, D), np.uint8)                                     # [F, H, W, D]
    rex[0, 60:90, 50:70, 2:5] = 1
    rex[1, 100:120, 90:130, 4] = 1
    rex[2, 70:75, 60:66, 2] = 1
    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "valid_1_a_1.npy"), hu)
        nib.save(nib.Nifti1Image(ts.transpose(1, 2, 0).astype(np.uint8), np.eye(4)), os.path.join(tmp, "ts.nii.gz"))
        nib.save(nib.Nifti1Image(rex, np.eye(4)), os.path.join(tmp, "rex.nii.gz"))
        for t in ("rex", "totalseg"):
            os.makedirs(os.path.join(tmp, t))
        pixels = {"0": int(rex[0].sum()), "1": int(rex[1].sum()), "2": int(rex[2].sum())}
        job = ("valid_1_a_1.nii.gz", {"hu": os.path.join(tmp, "valid_1_a_1.npy"), "ts": os.path.join(tmp, "ts.nii.gz"),
                                      "rex": os.path.join(tmp, "rex.nii.gz")},
               {0: 3, 1: 10, 2: 3}, 3, pixels, 4, tmp)
        r = G._view_gt_volume(job)
        assert r["status"] == "ok" and r["pixel_mismatch"] == [], r
        swapped = dict(pixels, **{"0": pixels["1"], "1": pixels["0"]})      # channel order != JSON order
        os.remove(os.path.join(tmp, "rex", "valid_1_a_1.npz"))
        assert G._view_gt_volume(job[:4] + (swapped,) + job[5:])["pixel_mismatch"] == [0, 1]
        z = {t: np.load(os.path.join(tmp, t, "valid_1_a_1.npz")) for t in ("rex", "totalseg")}
        boxes = V.volume_crop_boxes(hu)
        assert np.array_equal(z["totalseg"]["crop_boxes"], boxes) and list(z["rex"]["patch_slices"]) == [0, 4, 8]
        for grid in V.GRIDS:
            pt, pc = z["totalseg"][f"patch_g{grid}"], z["totalseg"][f"cls_g{grid}"]
            assert pt.shape == (3, grid * grid, G.NUM_TS) and pc.shape == (D, G.NUM_TS)
            pool = V.TokenPooler(boxes[0], (H, W), grid)
            assert np.allclose(pt[1], pool.classes(ts[4], G.NUM_TS), atol=1e-6)    # column k = label ID k + 1
            assert set(np.flatnonzero(pt[1].sum(0))) <= {19, 39, 59, 79, 99}
            assert np.allclose(pc[4], pt[1].mean(0), atol=1e-6)
            rc = z["rex"][f"cls_g{grid}"]
            assert (rc[2:5, 3] > 0).all() and (rc[4, 10] > 0) and (rc[[0, 1, 5, 6, 7, 8]] == 0).all()
            assert np.allclose(z["rex"][f"patch_g{grid}"][1][:, 3], pool.binary(rex[0, :, :, 4] > 0), atol=1e-6)
    print("ok  ground-truth worker: label IDs, boxes, token labels, ReX channel-order check")


def test_hf_token_order():
    try:
        from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    except ImportError:
        print("--  DINOv2-with-registers token order: skipped (transformers not installed)")
        return
    from utils.hf_backbone_loader import extract_patch_tokens
    cfg = Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=0, num_attention_heads=2,
                                    intermediate_size=64, patch_size=14, image_size=252, num_channels=1,
                                    num_register_tokens=4)
    model = Dinov2WithRegistersModel(cfg).eval()
    emb = model.embeddings
    with torch.no_grad():
        for p in (emb.position_embeddings, emb.cls_token, emb.register_tokens, emb.patch_embeddings.projection.bias):
            p.zero_()
    for i, j in ((0, 0), (5, 13), (17, 1)):
        x = torch.zeros(1, 1, 252, 252)
        x[..., i * 14:(i + 1) * 14, j * 14:(j + 1) * 14] = 1
        with torch.no_grad():
            tok = extract_patch_tokens(model, x, "hf", 4)[0]
        assert tok.shape[0] == 324
        assert torch.nonzero(tok.abs().sum(1) > 1e-6).flatten().tolist() == [i * 18 + j]
    print("ok  DINOv2-with-registers patch tokens (after CLS + 4 registers) are row-major")


# ---------------------------------------------------------------------------
# Real data (after the ground-truth stage)
# ---------------------------------------------------------------------------

def check_real(gt_dir, n_volumes, hu_dir, ts_dir, rex_dir):
    import nibabel as nib
    import extract_model_comparison_groundtruth as G
    with open(os.path.join(gt_dir, "gt_summary.json")) as f:
        summary = json.load(f)
    print(f"gt_summary: {summary['n_written'] + summary['n_existing']}/{summary['n_volumes']} volumes, "
          f"failed {len(summary['failed'])}, ReX pixel-count mismatches {len(summary['rex_pixel_count_mismatch'])}, "
          f"finding-count mismatches {len(summary['rex_finding_count_mismatch'])}")
    assert not summary["failed"] and not summary["rex_pixel_count_mismatch"]
    with open(os.path.join(gt_dir, "volume_names.json")) as f:
        vols = json.load(f)
    pick = vols[::max(1, len(vols) // n_volumes)][:n_volumes]
    lungs = [G.TOTALSEG_CLASSES.index(n) + 1 for n in
             ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
              "lung_middle_lobe_right", "lung_lower_lobe_right")]
    ids = {n: i + 1 for i, n in enumerate(G.TOTALSEG_CLASSES)}
    groups = {"liver": [ids["liver"]], "heart": [ids["heart"]], "aorta": [ids["aorta"]],
              "spine": [i for n, i in ids.items() if n.startswith("vertebrae_") or n == "sacrum"],
              "ribs": [i for n, i in ids.items() if n.startswith("rib_")]}
    pre = V.Cropped256Preprocessor()
    stats, worst = [], 0.0
    for vol in pick:
        base = vol.replace(".nii.gz", "")
        _, pid, scan, _ = base.split("_")[:4]
        hu = np.load(os.path.join(hu_dir, base + ".npy"))
        D, H, W = hu.shape
        gt = {t: np.load(os.path.join(gt_dir, t, base + ".npz")) for t in ("rex", "totalseg")}
        boxes, keep = gt["totalseg"]["crop_boxes"], gt["totalseg"]["patch_slices"]
        for i in range(0, D, V.CHUNK):   # boxes: the embedding loop's torch path
            _, box = pre.process(torch.from_numpy(hu[i:i + V.CHUNK].astype(np.float32))[:, None], return_box=True)
            assert (boxes[i:i + V.CHUNK] == box).all() and (gt["rex"]["crop_boxes"][i:i + V.CHUNK] == box).all()
        ts = np.asarray(nib.load(os.path.join(ts_dir, f"valid_{pid}", f"valid_{pid}_{scan}", vol)).dataobj)
        ts = ts.transpose(2, 0, 1)
        # stored TS patch labels vs the roi_align image path on the 3 kept slices with most classes
        n_lab = [len(np.unique(ts[d])) for d in keep]
        for s in np.argsort(n_lab)[-3:]:
            d = keep[s]
            labs = np.unique(ts[d])
            labs = labs[labs > 0]
            onehot = torch.from_numpy(np.stack([ts[d] == lab for lab in labs]).astype(np.float32))[None]
            for grid in V.GRIDS:
                stored = gt["totalseg"][f"patch_g{grid}"][s]
                err = np.abs(stored[:, labs - 1] - image_path_labels(onehot, boxes[d], grid)).max()
                worst = max(worst, err)
                assert err < 1e-4, (vol, d, grid, err)
                assert stored[:, np.setdiff1d(np.arange(G.NUM_TS), labs - 1)].max() == 0
                assert np.allclose(gt["totalseg"][f"cls_g{grid}"][d], stored.mean(0), atol=1e-6)
        # orientation: masks against the CT itself, with flipped controls
        # body outline: tissue above -500 HU with its holes (lungs, airways) filled, per slice
        from scipy.ndimage import binary_fill_holes
        body = np.stack([binary_fill_holes(sl > -500) for sl in hu])
        rex = np.asarray(nib.load(os.path.join(rex_dir, vol)).dataobj)
        rex = (rex > 0).any(axis=0).transpose(2, 0, 1)
        lung = np.isin(ts, lungs)
        fg = ts > 0
        hu_groups = {}
        for group, ids in groups.items():
            m = np.isin(ts, ids)
            if m.any():
                hu_groups[f"median_hu_{group}"] = float(np.median(hu[m]))
        flip = (lambda a: a[:, ::-1, ::-1])   # 180-degree in-plane rotation
        row = {"ts_in_body": body[fg].mean(), "ts_in_body_flip": flip(body)[fg].mean(),
               "lung_median_hu": float(np.median(hu[lung])), "lung_median_hu_flip": float(np.median(flip(hu)[lung])),
               **hu_groups}
        if rex.any():
            row.update(rex_in_body=body[rex].mean(), rex_in_lung=lung[rex].mean(),
                       rex_in_lung_flip=flip(lung)[rex].mean(), rex_in_lung_zflip=lung[::-1][rex].mean())
        stats.append(row)
    keys = sorted({k for r in stats for k in r})
    print(f"labels vs roi_align image path on {len(pick)} volumes x 3 slices x 2 grids: max err {worst:.1e}")
    print("orientation (mean over volumes):")
    for k in keys:
        vals = [r[k] for r in stats if k in r]
        print(f"   {k:22s} {np.mean(vals):9.3f}   (n={len(vals)})")
    m = {k: np.mean([r[k] for r in stats if k in r]) for k in keys}
    assert m["ts_in_body"] > 0.97 and m["rex_in_body"] > 0.97
    assert m["lung_median_hu"] < -800 and m["lung_median_hu"] < m["lung_median_hu_flip"]
    assert m["rex_in_lung"] > m["rex_in_lung_flip"] and m["rex_in_lung"] > m["rex_in_lung_zflip"]
    assert m["median_hu_spine"] > 100 and m["median_hu_ribs"] > 100      # bone, by name
    assert all(-100 < m[f"median_hu_{g}"] < 300 for g in ("liver", "heart", "aorta"))   # soft tissue / blood
    print("ok  real data: boxes, stored labels and mask orientation")


SYNTHETIC = [test_preprocessor_box, test_body_mask_and_boxes, test_token_pooler_matches_image_path,
             test_totalseg_names, test_view_gt_volume, test_patch_token_order, test_v4_feature_format, test_metrics_match_sklearn,
             test_l2_probe_matches_sklearn, test_patient_folds_and_rule, test_dense_v4_end_to_end, test_dense_v5_end_to_end,
             test_export_scores, test_hf_token_order]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", metavar="GT_DIR", help="check the stored view-aligned ground truth in GT_DIR")
    ap.add_argument("--n-volumes", type=int, default=12)
    ap.add_argument("--hu-dir", help="with --real: CT-RATE validation volumes (.npy, HU)")
    ap.add_argument("--ts-dir", help="with --real: TotalSegmentator masks of the validation scans")
    ap.add_argument("--rex-dir", help="with --real: ReXGroundingCT segmentations")
    ap.add_argument("--skip-synthetic", action="store_true")
    args = ap.parse_args()
    if args.real and not (args.hu_dir and args.ts_dir and args.rex_dir):
        ap.error("--real needs --hu-dir, --ts-dir and --rex-dir")
    if not args.skip_synthetic:
        for t in SYNTHETIC:
            t()
    if args.real:
        check_real(args.real, args.n_volumes, args.hu_dir, args.ts_dir, args.rex_dir)
    print("ALL DENSE-PROBE CHECKS PASSED")
