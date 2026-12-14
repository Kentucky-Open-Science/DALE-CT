#!/usr/bin/env python
"""Build the pre-filtered ReX-positive slab shards for the fixed ReX slots of DALE-CT-G2, -D1, -D2.

The forced stream (dataset.rex_per_batch) takes ReX-positive slabs only: slabs whose first
slice lists an active ReX finding (_slab_is_rex, the definition that gates the ReX aux
loss). They are ~14% of the slabs in the rex shards, so filtering the rex shards on the fly
reads ~7x the bytes it keeps. This script makes one sequential, rate-capped pass over
<src_dir>/rex-shards-*.tar, groups slices into slabs with the loader's own group_into_slabs
(slab_size / fixed_slices from the training config), keeps the slabs _slab_is_rex accepts
and writes them to <out_dir>/rex-shards-pos-NNNNNN.tar.

Every tar member of a kept slab (npy, json, masks, any other suffix) is copied byte for
byte, with its mode, owner and mtime; only the member name changes. The scan part of each
slice key gets a per-slab tag,
    train_940_a_2_0012.npy  ->  train_940_a_2-rp000042_0012.npy
so every slab is its own scan to group_into_slabs: reading the new shards in any order, the
loader re-forms exactly the original slab (same slices in the same order, same masks and
metadata) and never merges two slabs or splits one. rexpos_scan_id() recovers the source
scan. The names start with rex-shards- so the loader still raises on a sample without
rex_active_classes.

Shuffle (seeded): the source shards are read in a random order, and each run of num_shards
consecutive kept slabs is dealt to the num_shards output shards by a fresh random
permutation. Every output shard is a stratified random sample of the whole set, and
consecutive slabs within a shard are ~num_shards kept slabs apart in the source stream, so
slabs of one scan rarely sit together (2 neighbors among 10,700 slabs in a simulation from
the measured shards; a uniform permutation gave 5). Memory stays at one slab, and nothing
is read twice.

Before renaming the shards into place, the script replays group_into_slabs over each
output shard's member sequence (alone and followed by itself, as a resampled stream can
draw it twice in a row) and checks that it yields the intended slabs, every one
_slab_is_rex. manifest.json is written last: config, seed, commit, counts (source shards,
slices, slabs and scans; kept slabs, slices and scans), bytes read and written, per-shard
sizes and the per-slab map (slab_id as the loader reports it, source shard, source keys,
scan, slab index and first slice within the scan).

    python scripts/build_rexpos_shards.py --config configs/pretrain/dale_ct_d2.yaml \
        --out_dir <dataset_path>_rexpos [--num_shards 256] [--seed 0] [--max_mbps 300]
"""
import argparse
import glob
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from omegaconf import OmegaConf  # noqa: E402
from webdataset.tariterators import base_plus_ext, meta_prefix, meta_suffix  # noqa: E402

from dataloaders.datasetloader_web_ctrate import (  # noqa: E402
    _scan_id, _slab_is_rex, group_into_slabs, json_decoder)

SKIP_META = r"__[^/]*__($|/)"  # webdataset 1.0.2 tar_file_iterator's default skip_meta
TAG = "-rp"
OUT_PATTERN = "rex-shards-pos-{:06d}.tar"
# Extrapolated from 68 of the 428 training rex shards (14.2% of slabs ReX-positive; 14% of
# the scans have no ReX-positive slab).
EXPECTED = {"kept_slabs": 10700, "src_scans": 2690, "kept_scans": 2310}


def rexpos_key(key, ordinal):
    """Key of source slice `key` inside kept slab number `ordinal`: the tag follows the scan part."""
    scan = _scan_id(key)
    return f"{scan}{TAG}{ordinal:06d}{key[len(scan):]}"


def rexpos_scan_id(key):
    """Source scan of a slice key in the rexpos shards: the loader's scan id without the slab tag."""
    return _scan_id(key).rsplit(TAG, 1)[0]


class TokenBucket:
    """Caps the read rate at `rate` bytes/s (burst: a quarter second); rate 0 = no cap."""

    def __init__(self, rate):
        self.rate, self.burst = rate, rate * 0.25
        self.tokens, self.t, self.total = self.burst, time.monotonic(), 0

    def take(self, n):
        self.total += n
        if not self.rate:
            return
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.t) * self.rate) - n
        self.t = now
        if self.tokens < 0:
            time.sleep(-self.tokens / self.rate)
            self.tokens, self.t = 0.0, time.monotonic()


class _MeteredFile(io.RawIOBase):
    """Raw file whose reads pass through the token bucket (and are counted there)."""

    def __init__(self, path, bucket):
        self.f, self.bucket = open(path, "rb", buffering=0), bucket

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        self.bucket.take(n or 0)
        return n

    def seek(self, pos, whence=io.SEEK_SET):
        return self.f.seek(pos, whence)

    def tell(self):
        return self.f.tell()

    def close(self):
        self.f.close()
        super().close()


def iter_samples(path, bucket):
    """One shard's samples as the loader's pipeline forms them (webdataset 1.0.2
    tar_file_iterator + group_by_keys, then the json decoder), with each sample's raw
    members kept for copying. The members are parsed by tarfile as webdataset parses them;
    the file is read front to back in 1 MiB requests through the bucket (seekable mode
    'r:' only to avoid stream mode's buffer copies; it also refuses compressed shards)."""
    url = os.path.basename(path)
    with io.BufferedReader(_MeteredFile(path, bucket), buffer_size=1 << 20) as f:
        stream = tarfile.open(fileobj=f, mode="r:")
        sample = None
        for ti in stream:
            stream.members = []
            fname = ti.name
            if not ti.isreg() or fname is None:
                continue
            if "/" not in fname and fname.startswith(meta_prefix) and fname.endswith(meta_suffix):
                continue
            if re.match(SKIP_META, fname):
                continue
            data = stream.extractfile(ti).read()
            prefix, suffix = base_plus_ext(fname)
            if prefix is None:
                continue
            suffix = suffix.lower()
            if sample is None or prefix != sample["__key__"]:
                if sample is not None:
                    yield sample
                sample = {"__key__": prefix, "__url__": url, "_members": [], "_suffixes": set()}
            if suffix in sample["_suffixes"]:
                raise ValueError(f"{url}:{fname}: duplicate file name in tar file {suffix}")
            sample["_suffixes"].add(suffix)
            sample["_members"].append((ti, data))
            if suffix == "json":
                sample["json"] = json_decoder(data)
        if sample is not None:
            yield sample


def _replay(slabs, slab_size, fixed_slices):
    """group_into_slabs over a shard's written (key, json) sequence, as the loader sees it."""
    seq = [{"__key__": k} if js is None else {"__key__": k, "json": js} for slab in slabs for k, js in slab]
    return list(group_into_slabs(slab_size, fixed_slices)(iter(seq)))


def check_shard(name, slabs, slab_size, fixed_slices):
    expect = [[k for k, _ in slab] for slab in slabs]
    for reps in (1, 2):  # a resampled stream may draw the same shard twice in a row
        groups = _replay(slabs * reps, slab_size, fixed_slices)
        got = [[s["__key__"] for s in g] for g in groups]
        if got != expect * reps:
            raise RuntimeError(f"{name}: group_into_slabs does not re-form the written slabs (x{reps})")
        if not all(_slab_is_rex(g) for g in groups):
            raise RuntimeError(f"{name}: a written slab fails _slab_is_rex")


def git_commit():
    try:
        return subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config: dataset.slab_size, fixed_slices, dataset_path")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--src_dir", default=None, help="default: the config's dataset.dataset_path")
    ap.add_argument("--num_shards", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_mbps", type=float, default=300.0, help="read cap, MB/s (10^6 bytes); 0 = none")
    ap.add_argument("--commit", default=os.environ.get("BUILD_COMMIT") or None)
    args = ap.parse_args(argv)

    cfg = OmegaConf.load(args.config)
    slab_size = getattr(cfg.dataset, "slab_size", 0.0)          # as CTWebDatasetLoader reads them
    fixed_slices = getattr(cfg.dataset, "fixed_slices", None)
    src_dir = args.src_dir or cfg.dataset.dataset_path
    commit = args.commit or git_commit()
    n_out = args.num_shards
    src = sorted(glob.glob(os.path.join(src_dir, "rex-shards-*.tar")))
    if not src:
        raise SystemExit(f"No rex-shards-*.tar in {src_dir}")
    if n_out < 1:
        raise SystemExit("--num_shards must be positive")
    rng = random.Random(args.seed)
    order = list(src)
    rng.shuffle(order)
    src_bytes = {os.path.basename(p): os.path.getsize(p) for p in src}
    total_src = sum(src_bytes.values())

    os.umask(0o002)
    os.makedirs(args.out_dir, exist_ok=True)
    os.chmod(args.out_dir, 0o2775)
    if os.listdir(args.out_dir):
        raise SystemExit(f"{args.out_dir} is not empty; remove it before rebuilding")
    names = [OUT_PATTERN.format(j) for j in range(n_out)]
    partial = [os.path.join(args.out_dir, n + ".partial") for n in names]
    files = [open(p, "wb", buffering=1 << 20) for p in partial]
    tars = [tarfile.open(fileobj=f, mode="w", format=tarfile.PAX_FORMAT) for f in files]

    print(f"Source: {src_dir} ({len(src)} rex shards, {total_src / 1e9:.1f} GB)\nOutput: {args.out_dir} "
          f"({n_out} shards)\nslab_size {slab_size} mm, fixed_slices {fixed_slices}, seed {args.seed}, "
          f"read cap {args.max_mbps:g} MB/s, commit {commit}", flush=True)

    bucket = TokenBucket(args.max_mbps * 1e6)
    t0 = time.monotonic()
    n_slices = n_slabs = n_kept = kept_slices = 0
    payload = [0] * n_out
    scans, kept_scans = set(), set()
    shard_slabs = [[] for _ in range(n_out)]  # per output shard: [(new key, json or None), ...] per slab
    entries, deal = [], []
    for i, path in enumerate(order):
        name, ts, read0, slabs0, kept0 = os.path.basename(path), time.monotonic(), bucket.total, n_slabs, n_kept
        slab_no, slice_no = {}, {}
        for slab in group_into_slabs(slab_size, fixed_slices)(iter_samples(path, bucket)):
            scan = _scan_id(slab[0]["__key__"])
            scans.add(scan)
            n_slabs += 1
            n_slices += len(slab)
            k, first = slab_no.get(scan, 0), slice_no.get(scan, 0)
            slab_no[scan], slice_no[scan] = k + 1, first + len(slab)
            if not _slab_is_rex(slab):
                continue
            if not deal:
                deal = rng.sample(range(n_out), n_out)
            j = deal.pop()
            written = []
            for sample in slab:
                key = sample["__key__"]
                new_key = rexpos_key(key, n_kept)
                assert _scan_id(new_key) == f"{scan}{TAG}{n_kept:06d}", (key, new_key)
                for ti, data in sample["_members"]:
                    out = tarfile.TarInfo(new_key + ti.name[len(key):])
                    out.size, out.mode, out.mtime = len(data), ti.mode, ti.mtime
                    out.uid, out.gid, out.uname, out.gname = ti.uid, ti.gid, ti.uname, ti.gname
                    tars[j].addfile(out, io.BytesIO(data))
                    payload[j] += len(data)
                written.append((new_key, sample.get("json")))
            shard_slabs[j].append(written)
            entries.append({"slab_id": f"{names[j]}:{written[0][0]}", "src_shard": name, "scan": scan,
                            "slab_in_scan": k, "first_slice": first,
                            "src_keys": [s["__key__"] for s in slab]})
            kept_scans.add(scan)
            kept_slices += len(slab)
            n_kept += 1
        el, dt = time.monotonic() - t0, time.monotonic() - ts
        rate = bucket.total / el / 1e6 if el > 0 else 0.0
        eta = (total_src - bucket.total) / (rate * 1e6) / 60 if rate > 0 else float("nan")
        mb = (bucket.total - read0) / 1e6
        print(f"[{i + 1:4d}/{len(order)}] {name}: {mb:.0f} MB in {dt:.1f} s ({mb / max(dt, 1e-9):.0f} MB/s), "
              f"{n_slabs - slabs0} slabs, {n_kept - kept0} kept | read {bucket.total / 1e9:.1f} GB at "
              f"{rate:.0f} MB/s, written {sum(payload) / 1e9:.2f} GB, kept {n_kept}, ETA {eta:.1f} min",
              flush=True)

    for t, f in zip(tars, files):
        t.close()
        f.close()
    if n_kept < 2 * n_out:
        raise SystemExit(f"Only {n_kept} kept slabs for {n_out} shards; need at least 2 per shard")
    for j, name in enumerate(names):
        check_shard(name, shard_slabs[j], slab_size, fixed_slices)
    sizes = []
    for p, name in zip(partial, names):
        os.chmod(p, 0o664)
        os.replace(p, os.path.join(args.out_dir, name))
        sizes.append(os.path.getsize(os.path.join(args.out_dir, name)))
    elapsed = time.monotonic() - t0

    counts = {"src_shards": len(src), "src_slices": n_slices, "src_slabs": n_slabs, "src_scans": len(scans),
              "kept_slabs": n_kept, "kept_slices": kept_slices, "kept_scans": len(kept_scans),
              "kept_slab_share": round(n_kept / max(n_slabs, 1), 5)}
    manifest = {
        "format": "rexpos-v1", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(), "commit": commit, "builder": "scripts/build_rexpos_shards.py",
        "config": args.config, "slab_size_mm": slab_size, "fixed_slices": fixed_slices,
        "predicate": "dataloaders/datasetloader_web_ctrate.py:_slab_is_rex", "key_tag": TAG,
        "seed": args.seed, "num_shards": n_out, "max_mbps": args.max_mbps, "src_dir": src_dir,
        "src_shards": [{"name": os.path.basename(p), "bytes": src_bytes[os.path.basename(p)]} for p in order],
        "counts": counts,
        "bytes": {"src_total": total_src, "read": bucket.total, "payload_written": sum(payload),
                  "files_written": sum(sizes)},
        "elapsed_s": round(elapsed, 1), "read_mbps": round(bucket.total / elapsed / 1e6, 1),
        "shards": [{"name": n, "slabs": len(s), "bytes": b} for n, s, b in zip(names, shard_slabs, sizes)],
        "slabs": entries,
    }
    tmp = os.path.join(args.out_dir, "manifest.json.partial")
    with open(tmp, "w") as f:
        json.dump(manifest, f)
    os.chmod(tmp, 0o664)
    os.replace(tmp, os.path.join(args.out_dir, "manifest.json"))

    per = [len(s) for s in shard_slabs]
    print(f"Read {bucket.total / 1e9:.1f} GB in {elapsed / 60:.1f} min ({manifest['read_mbps']:.0f} MB/s); "
          f"wrote {sum(sizes) / 1e9:.2f} GB in {n_out} shards ({min(per)}-{max(per)} slabs each)")
    print("Counts: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    for key, exp in EXPECTED.items():
        print(f"CROSS-CHECK {key}: {counts[key]} vs ~{exp} expected (ratio {counts[key] / exp:.2f})")
    print("BUILD: DONE", flush=True)


if __name__ == "__main__":
    main()
