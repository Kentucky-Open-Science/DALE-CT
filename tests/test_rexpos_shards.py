#!/usr/bin/env python
"""Test for scripts/build_rexpos_shards.py (CPU only, synthetic data; outputs under a temporary
directory, removed at the end).

    python tests/test_rexpos_shards.py

Tiny synthetic shards with the edge cases (underscore and slash keys, upper-case suffix,
meta and suffix-less members, remainder slabs, ReX-positive slabs back to back within a
scan and across scans, z_spacing per scan, two findings on a slice) are built twice: the
outputs must be byte-identical. Every ReX-positive slab of the loader's own pipeline over
the source shards (_build_single_dataset, read once instead of resampled) must come back
from the new shards identical: the same member bytes, decoded npy arrays and json, and the
same transform output before augmentation (raw volumes, TS masks, ReX masks, is_rex_shard,
dataset labels). Reading the new shards in a shuffled order with repeats must re-form
exactly the manifest's slabs, all _slab_is_rex.
"""
import argparse
import glob
import hashlib
import io
import json
import os
import random
import shutil
import sys
import tarfile
import tempfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, REPO)
sys.path.insert(0, SCRIPTS)

import cv2  # noqa: E402
import webdataset as wds  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import build_rexpos_shards as B  # noqa: E402
import dataloaders.datasetloader_web_ctrate as L  # noqa: E402

CONFIG = os.path.join(REPO, "configs", "pretrain", "dale_ct_d2.yaml")


def _cfg(src_dir):
    cfg = OmegaConf.load(CONFIG)
    cfg.dataset.dataset_path = src_dir
    return cfg


def loader_slabs(cfg, urls):
    """CTWebDatasetLoader._build_single_dataset over urls, read once in the given order."""
    loader = L.CTWebDatasetLoader.__new__(L.CTWebDatasetLoader)
    loader.cfg = cfg
    loader.transform = L.CTNormalizeAndAugment(cfg)
    real = wds.WebDataset

    def finite(u, **kw):
        kw.update(resampled=False, shardshuffle=False)
        return real(u, **kw)

    L.wds.WebDataset = finite
    try:
        ds = loader._build_single_dataset(list(urls), getattr(cfg.dataset, "slab_size", 0.0))
    finally:
        L.wds.WebDataset = real
    return loader, ds


def _fields(sample):
    return {k: v for k, v in sample.items() if not k.startswith("__")}


def _same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    return type(a) is type(b) and a == b


def _same_out(a, b):
    for key in ("raw_volumes", "ts_masks", "rex_masks"):
        if len(a[key]) != len(b[key]) or not all(x.dtype == y.dtype and torch.equal(x, y)
                                                 for x, y in zip(a[key], b[key])):
            return False
    if not torch.equal(a["is_rex_shard"], b["is_rex_shard"]) or ("dataset_labels" in a) != ("dataset_labels" in b):
        return False
    return "dataset_labels" not in a or torch.equal(a["dataset_labels"], b["dataset_labels"])


def compare(src_dir, out_dir):
    """Every ReX-positive source slab against its copy in out_dir; returns summary numbers."""
    cfg = _cfg(src_dir)
    src = sorted(glob.glob(os.path.join(src_dir, "rex-shards-*.tar")))
    out = sorted(glob.glob(os.path.join(out_dir, "rex-shards-pos-*.tar")))
    man = json.load(open(os.path.join(out_dir, "manifest.json")))
    by_src = {(e["src_shard"], e["src_keys"][0]): e for e in man["slabs"]}
    by_id = {e["slab_id"]: e for e in man["slabs"]}
    assert len(by_src) == len(by_id) == len(man["slabs"]) == man["counts"]["kept_slabs"]

    loader, ds = loader_slabs(cfg, src)
    orig, n_src_slabs = {}, 0
    for slab in ds:
        n_src_slabs += 1
        if L._slab_is_rex(slab):
            orig[(slab[0]["__url__"].rsplit("/", 1)[-1], slab[0]["__key__"])] = slab
    assert n_src_slabs == man["counts"]["src_slabs"], (n_src_slabs, man["counts"]["src_slabs"])
    assert set(orig) == set(by_src), "kept slabs differ from the pipeline's ReX-positive slabs"

    _, ds_new = loader_slabs(cfg, out)
    seen, scans_per_shard = set(), {}
    for slab in ds_new:
        assert L._slab_is_rex(slab), "slab in the new shards fails _slab_is_rex"
        sid = L._sample_id(slab[0])
        e = by_id[sid]
        seen.add(sid)
        o = orig[(e["src_shard"], e["src_keys"][0])]
        assert [s["__key__"] for s in o] == e["src_keys"]
        ordinal = int(B._scan_id(slab[0]["__key__"]).rsplit(B.TAG, 1)[1])
        assert [s["__key__"] for s in slab] == [B.rexpos_key(k, ordinal) for k in e["src_keys"]]
        assert all(B.rexpos_scan_id(s["__key__"]) == e["scan"] for s in slab)
        for so, sn in zip(o, slab):
            fo, fn = _fields(so), _fields(sn)
            assert set(fo) == set(fn) and all(_same(fo[k], fn[k]) for k in fo), sn["__key__"]
        assert _same_out(loader._transform_with_masks(L._extract_fields(o)),
                         loader._transform_with_masks(L._extract_fields(slab))), sid
        scans_per_shard.setdefault(sid.split(":")[0], []).append(e["scan"])
    assert seen == set(by_id), "slabs missing from the new shards"

    # A resampled stream draws shards in any order, the same one twice in a row included.
    draws = [random.Random(1).choice(out) for _ in range(3 * len(out))]
    draws += [out[0], out[0]]
    _, ds_draw = loader_slabs(cfg, draws)
    n_draw = 0
    for slab in ds_draw:
        e = by_id[L._sample_id(slab[0])]
        assert len(slab) == len(e["src_keys"]) and L._slab_is_rex(slab)
        n_draw += 1
    expect_draw = sum(s["slabs"] for d in draws for s in man["shards"] if s["name"] == os.path.basename(d))
    assert n_draw == expect_draw, (n_draw, expect_draw)
    adjacent = sum(a == b for scans in scans_per_shard.values() for a, b in zip(scans, scans[1:]))
    return man, n_src_slabs, n_draw, adjacent


# ---------------------------------------------------------------- synthetic shards
def _png(arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def _npy(arr):
    b = io.BytesIO()
    np.save(b, arr)
    return b.getvalue()


def _add(tar, name, data, mtime=1773364839.25):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime, ti.uname, ti.gname = len(data), 0o444, mtime, "bigdata", "bigdata"
    tar.addfile(ti, io.BytesIO(data))


def _write_scan(tar, rng, keys, z, active, npy_ext="npy"):
    for i, key in enumerate(keys):
        classes = active.get(i, [])
        meta = {"z_spacing": z, "rex_active_classes": classes, "labels": [float(i % 2)] * 18}
        _add(tar, f"{key}.json", json.dumps(meta).encode())
        _add(tar, f"{key}.mask.png", _png(rng.integers(0, 5, (128, 128), dtype=np.uint8)))
        _add(tar, f"{key}.{npy_ext}", _npy(rng.integers(-1000, 1000, (16, 16), dtype=np.int16)))
        rex = rng.integers(0, 2, (128 * max(len(classes), 1), 128), dtype=np.uint8) * 255
        _add(tar, f"{key}.rex_mask.png", _png(rex if classes else np.zeros((128, 128), np.uint8)))


def write_synthetic(src_dir):
    os.makedirs(src_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    with tarfile.open(os.path.join(src_dir, "rex-shards-w00-000000.tar"), "w", format=tarfile.PAX_FORMAT) as t:
        _add(t, "__meta__", b"skipped by webdataset")
        _add(t, "README", b"no suffix: skipped by webdataset")
        # z 1.0 -> 12-slice slabs [0,12) [12,24) [24,30): all three ReX-positive, back to back
        _write_scan(t, rng, [f"train_1_a_1_{i:04d}" for i in range(30)], 1.0, {0: ["1a"], 12: ["2b"], 24: ["1c", "2h"]})
        # slash keys, z 2.0 -> 6-slice slabs [0,6) [6,8): the remainder is positive
        _write_scan(t, rng, [f"train_2_a_1/{i:04d}" for i in range(8)], 2.0, {3: ["1a"], 6: ["2a"]})
        # upper-case npy suffix; one positive slab
        _write_scan(t, rng, [f"train_3_a_1_{i:04d}" for i in range(12)], 1.0, {0: ["1b"]}, npy_ext="NPY")
    with tarfile.open(os.path.join(src_dir, "rex-shards-w00-000001.tar"), "w", format=tarfile.PAX_FORMAT) as t:
        # z 0.5 -> 24-slice slabs [0,24) [24,30): only the remainder is positive
        _write_scan(t, rng, [f"train_4_a_1_{i:04d}" for i in range(30)], 0.5, {24: ["1d"]})
        # z 3.0 -> 4-slice slabs [0,4) [4,8) [8,9): all positive
        _write_scan(t, rng, [f"train_5_a_1_{i:04d}" for i in range(9)], 3.0, {0: ["1e"], 4: ["1e", "1e"], 8: ["2c"]})
        # z 1.5 -> 8-slice slabs [0,8) [8,10): no finding
        _write_scan(t, rng, [f"train_6_a_1_{i:04d}" for i in range(10)], 1.5, {})
    return 9  # ReX-positive slabs written above


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_synthetic(work):
    src = os.path.join(work, "syn_src")
    n_pos = write_synthetic(src)
    outs = []
    for run in ("a", "b"):
        out = os.path.join(work, f"syn_out_{run}")
        B.main(["--config", CONFIG, "--src_dir", src, "--out_dir", out, "--num_shards", "2", "--max_mbps", "0"])
        outs.append(out)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(outs[0], "*.tar")))
    assert names == ["rex-shards-pos-000000.tar", "rex-shards-pos-000001.tar"], names
    assert all(_sha(os.path.join(outs[0], n)) == _sha(os.path.join(outs[1], n)) for n in names), "not deterministic"
    assert oct(os.stat(outs[0]).st_mode & 0o7777) == "0o2775", oct(os.stat(outs[0]).st_mode)
    man, n_src_slabs, n_draw, _ = compare(src, outs[0])
    c = man["counts"]
    assert c["kept_slabs"] == n_pos and c["src_slabs"] == 3 + 2 + 1 + 2 + 3 + 2 == n_src_slabs, c
    assert c["src_scans"] == 6 and c["kept_scans"] == 5, c
    print(f"synthetic: PASS ({n_pos} kept of {n_src_slabs} slabs, byte-identical rebuild, "
          f"{n_draw} slabs re-formed from shuffled draws with repeats)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory")
    args = ap.parse_args()
    work = tempfile.mkdtemp(prefix="rexpos_test_")
    try:
        test_synthetic(work)
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    print("ALL PASS")


if __name__ == "__main__":
    main()
