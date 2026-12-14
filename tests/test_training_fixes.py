"""CPU checks for the training code: mask loading, guidance modes, fixed-count ReX batches,
the trainable auxiliary head, checkpointing, and the scan-level evaluation scripts.

    python tests/test_training_fixes.py
Needs torch, webdataset, accelerate, timm, opencv, omegaconf and scikit-learn; no data and
no GPU (synthetic shards and a small ViT). The aux-head test trains in two gloo processes
on CPU.
"""
import copy
import errno
import importlib.machinery
import importlib.util
import os
import random
import shutil
import socket
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only, even on a GPU host
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import webdataset as wds  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)  # configs/ and the model registry (configs/models/) are read relative to the repo root
sys.path.insert(0, REPO)
if importlib.util.find_spec("wandb") is None:  # utils.wandb_utils imports wandb; the tests never log
    sys.modules["wandb"] = types.ModuleType("wandb")
    sys.modules["wandb"].__spec__ = importlib.machinery.ModuleSpec("wandb", None)
    sys.modules["wandb"].run = None

from dataloaders.datasetloader_web_ctrate import (  # noqa: E402
    REX_CLASS_TO_IDX, TS_MASK_KEYS, CTNormalizeAndAugment, CTWebDatasetLoader, _extract_fields)
from data.guided_data_augmentation_CT_RATE import BatchedGuidedDataAugmentationDINO_CT  # noqa: E402

def png(a):
    return cv2.imencode(".png", a)[1].tobytes()


def small_cfg(path, **crops):
    cfg = OmegaConf.load(path)
    cfg.train.model_type = "vit_small_patch16_1ch"
    cfg.crops.global_crops_size, cfg.crops.local_crops_size = 64, 32
    for k, v in crops.items():
        if v is None:
            cfg.crops.pop(k, None)
        else:
            cfg.crops[k] = v
    return cfg


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


# ----------------------------------------------------------------------------- loader
def make_sample(key, url, ts=None, rex=None, classes=(), ts_key="mask.png", rex_key="rex_mask.png", meta_extra=None):
    meta = {"z_spacing": 1.0, "rex_active_classes": list(classes)}
    meta.update(meta_extra or {})
    s = {"__key__": key, "__url__": url, "json": meta, "npy": np.zeros((128, 128), np.float16)}
    if ts is not None:
        s[ts_key] = png(ts)
    if rex is not None:
        s[rex_key] = png(rex)
    return s


def decode(samples):
    t = CTNormalizeAndAugment(OmegaConf.create({"dataset": {}}))
    return t(*_extract_fields(samples))


def test_mask_rules():
    std, rexu = "/d/shards-w00-000000.tar", "/d/rex-shards-w00-000000.tar"
    ts = np.zeros((128, 128), np.uint8)
    ts[40:80, 30:90] = 17
    blank = np.zeros((128, 128), np.uint8)
    lesion = blank.copy()
    lesion[50:60, 50:60] = 255
    other = blank.copy()
    other[10:20, 10:20] = 255
    for k in TS_MASK_KEYS:  # new and legacy TS names
        out = decode([make_sample("v_0000", std, ts=ts, rex=blank, ts_key=k)])
        assert torch.equal(out["ts_masks"][0][0], torch.from_numpy(ts).long()), k
    s = make_sample("v_0000", std, ts=ts, rex=blank)
    s["ts.png"] = png(blank)  # mask.png wins over the legacy name
    assert decode([s])["ts_masks"][0].any()
    assert raises(KeyError, lambda: decode([make_sample("v_0000", std, ts=None, rex=blank)]))
    bad = make_sample("v_0000", std, ts=ts, rex=blank)
    bad["mask.png"] = b"not a png"
    assert raises(ValueError, lambda: decode([bad]))
    # ReX: no finding -> zeros, with or without the PNG
    assert not decode([make_sample("v_0000", std, ts=ts, rex=None)])["rex_masks"][0].any()
    assert not decode([make_sample("v_0000", rexu, ts=ts, rex=blank)])["rex_masks"][0].any()
    # finding -> the right channel; legacy key; duplicate classes take the union
    out = decode([make_sample("v_0000", rexu, ts=ts, rex=lesion, classes=["2d"])])
    assert out["rex_masks"][0][0, REX_CLASS_TO_IDX["2d"]].sum() == 100 * 255 and out["is_rex_shard"]
    out = decode([make_sample("v_0000", rexu, ts=ts, rex=lesion, classes=["1a"], rex_key="rex.png")])
    assert out["rex_masks"][0][0, REX_CLASS_TO_IDX["1a"]].any()
    out = decode([make_sample("v_0000", rexu, ts=ts, rex=np.vstack([lesion, other]), classes=["2d", "2d"])])
    assert (out["rex_masks"][0][0, REX_CLASS_TO_IDX["2d"]] > 0).sum() == 200
    # finding without a usable mask -> raise
    assert raises(KeyError, lambda: decode([make_sample("v_0000", rexu, ts=ts, rex=None, classes=["2d"])]))
    assert raises(ValueError, lambda: decode([make_sample("v_0000", rexu, ts=ts, rex=lesion, classes=["2d", "1a"])]))
    assert raises(ValueError, lambda: decode([make_sample("v_0000", rexu, ts=ts, rex=lesion, classes=["9z"])]))
    # rex_active_classes absent: fine for a normal-scan shard, an error in a ReX shard
    s = make_sample("v_0000", std, ts=ts, rex=blank)
    del s["json"]["rex_active_classes"]
    assert not decode([s])["rex_masks"][0].any()
    s["__url__"] = rexu
    assert raises(KeyError, lambda: decode([s]))
    print("ok  mask key resolution and raise/zero rules")


def write_shards(root):
    rng = np.random.default_rng(0)
    with wds.TarWriter(os.path.join(root, "shards-w00-000000.tar")) as w:
        for v in range(2):
            for z in range(12):
                ts = np.zeros((128, 128), np.uint8)
                ts[30:90, 20 + v:100] = 1 + (z % 117)
                w.write({"__key__": f"train_{v}_a_1_{z:04d}", "npy": rng.normal(0, 300, (128, 128)).astype(np.float16),
                         "mask.png": png(ts), "rex_mask.png": png(np.zeros((128, 128), np.uint8)),
                         "json": {"z_spacing": 1.0, "rex_active_classes": []}})
    with wds.TarWriter(os.path.join(root, "rex-shards-w00-000000.tar")) as w:
        for z in range(12):
            ts = np.zeros((128, 128), np.uint8)
            ts[30:90, 20:100] = 5
            classes = ["2d"] if z < 6 else []
            rex = np.zeros((128, 128), np.uint8)
            rex[40:50, 40:50] = 255 if classes else 0
            w.write({"__key__": f"train_9_b_1_{z:04d}", "npy": rng.normal(0, 300, (128, 128)).astype(np.float16),
                     "mask.png": png(ts), "rex_mask.png": png(rex),
                     "json": {"z_spacing": 1.0, "rex_active_classes": classes}})


def test_loader_end_to_end():
    root = tempfile.mkdtemp()
    try:
        _loader_end_to_end(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _loader_end_to_end(root):
    write_shards(root)
    cfg = OmegaConf.load("configs/pretrain/dale_ct_d2.yaml")
    cfg.dataset.dataset_path, cfg.dataset.num_workers, cfg.dataset.shuffle_buffer = root, 1, 4
    cfg.dataset.rex_per_batch = 0  # the natural stream alone, as DALE-CT-U and -G1
    cfg.train.batch_size_per_gpu = 3
    it = iter(CTWebDatasetLoader(cfg).train_loader)
    seen_rex = 0
    for _ in range(4):
        b = next(it)
        for ts, rex, is_rex in zip(b["ts_masks_list"], b["rex_masks_list"], b["is_rex_shard"]):
            assert ts[0].shape == (12, 128, 128) and ts[0].any(), "TS masks must reach the batch"
            assert bool(is_rex) == bool(rex[0].any())
            seen_rex += int(is_rex)
    assert seen_rex > 0
    from lejepa_core.main_lejepa_trainer import Trainer  # the trainer's [mask-check] log on a real batch
    stub = types.SimpleNamespace(accelerator=types.SimpleNamespace(is_main_process=True, process_index=0))
    totals = [0, 0, 0, 0, 0]
    Trainer._log_mask_check(stub, b, 0, totals, last=True)
    assert totals[0] == totals[3] == len(b["ts_masks_list"]) and totals[1] == totals[2] and totals[4] == 0, totals
    print("ok  loader end to end")


def write_fixed_count_shards(root, with_rex=True):
    """Std shards without findings; rex shards whose 12-slice scans (one 12 mm slab each)
    are ReX-positive (finding on slice 0) or negative (a finding on slice 5 only)."""
    rng = np.random.default_rng(1)

    def scan(w, sid, active_z):
        for z in range(12):
            ts = np.zeros((128, 128), np.uint8)
            ts[30:90, 20:100] = 1 + z
            rex = np.zeros((128, 128), np.uint8)
            if z == active_z:
                rex[40:50, 40:50] = 255
            w.write({"__key__": f"{sid}_{z:04d}", "npy": rng.normal(0, 300, (128, 128)).astype(np.float16),
                     "mask.png": png(ts), "rex_mask.png": png(rex),
                     "json": {"z_spacing": 1.0, "rex_active_classes": ["2d"] if z == active_z else []}})
    for s in range(2):
        with wds.TarWriter(os.path.join(root, f"shards-w0{s}-000000.tar")) as w:
            for v in range(3):
                scan(w, f"train_{10 * s + v}_a_1", None)
        if with_rex:
            with wds.TarWriter(os.path.join(root, f"rex-shards-w0{s}-000000.tar")) as w:
                for v in range(4):  # two positive and two negative slabs per rex shard
                    scan(w, f"train_{100 + 10 * s + v}_b_1", 0 if v % 2 == 0 else 5)


def build_rexpos(src, out, accept_all=False):
    """scripts/build_rexpos_shards.py on src's rex shards (accept_all: keep the negative slabs too)."""
    import contextlib
    import io
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import build_rexpos_shards as B
    real = B._slab_is_rex
    if accept_all:
        B._slab_is_rex = lambda slab: True
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            B.main(["--config", "configs/pretrain/dale_ct_d2.yaml", "--src_dir", src, "--out_dir", out,
                    "--num_shards", "2", "--max_mbps", "0"])
    finally:
        B._slab_is_rex = real


def test_fixed_count_loader():
    """dataset.rex_per_batch: every batch = natural slabs + exactly k ReX-positive slabs from
    the pre-filtered shards in dataset.rex_pos_path."""
    import dataloaders.datasetloader_web_ctrate as L
    from torch.utils.data import DataLoader
    root, no_rex, tmp = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
    rexpos, mixed = os.path.join(tmp, "rexpos"), os.path.join(tmp, "mixed")
    real_select = L._slab_is_rex
    try:
        write_fixed_count_shards(root)
        write_fixed_count_shards(no_rex, with_rex=False)
        build_rexpos(root, rexpos)
        build_rexpos(root, mixed, accept_all=True)  # a wrong build: negative slabs inside
        cfg = OmegaConf.load("configs/pretrain/dale_ct_d2.yaml")
        assert cfg.dataset.rex_per_batch == 22 and cfg.train.batch_size_per_gpu == 64
        assert cfg.dataset.rex_pos_path == cfg.dataset.dataset_path + "_rexpos"
        cfg.dataset.dataset_path, cfg.dataset.num_workers, cfg.dataset.rex_num_workers = root, 1, 2
        cfg.dataset.rex_pos_path = rexpos
        cfg.dataset.shuffle_buffer = cfg.dataset.rex_shuffle_buffer = 4
        cfg.train.batch_size_per_gpu, cfg.dataset.rex_per_batch = 6, 2

        def build(**kw):
            c = copy.deepcopy(cfg)
            for k, v in kw.items():
                OmegaConf.update(c, k, v)
            return CTWebDatasetLoader(c).train_loader

        # 12 batches need 24 forced slabs from 4 positive slabs: the resampled stream never runs dry
        from lejepa_core.main_lejepa_trainer import Trainer
        stub = types.SimpleNamespace(accelerator=types.SimpleNamespace(is_main_process=True, process_index=0))
        totals, natural_rex, n_batches = [0, 0, 0, 0, 0], 0, 0
        for b in build():
            slot, is_rex = b["rex_slot"], b["is_rex_shard"]
            assert len(b["volumes_list"]) == len(b["ts_masks_list"]) == len(b["rex_masks_list"]) == 6
            assert slot.tolist() == [False] * 4 + [True] * 2 and bool(is_rex[slot].all())
            for j in (4, 5):  # forced slabs: from the pre-filtered shards, ReX mask on slice 0
                assert b["rex_masks_list"][j][0][0].any() and b["rex_slot_ids"][j - 4].startswith("rex-shards-pos-")
            for j in range(4):
                assert bool(is_rex[j]) == bool(b["rex_masks_list"][j][0][0].any())
            natural_rex += int(is_rex[~slot].sum())
            Trainer._log_mask_check(stub, b, n_batches, totals, last=False)
            n_batches += 1
            if n_batches == 12:
                break
        assert totals[3] == 72 and totals[4] == 24 and totals[2] == 24 + natural_rex, totals
        print(f"ok  rex_per_batch=2 of 6: 12 batches, each 4 natural ({natural_rex} ReX-positive in all) "
              f"+ 2 ReX-positive slots; 24 forced slabs drawn from 4 positive slabs")

        # A negative slab in the pre-filtered shards raises in the forced stream (not skipped);
        # with that check off, the per-batch composition check raises.
        def error_of(loader):
            it = iter(loader)
            try:
                for _ in range(12):
                    next(it)
            except RuntimeError as e:
                return str(e)
        assert "fails _slab_is_rex" in (error_of(build(**{"dataset.rex_pos_path": mixed})) or "")
        L._slab_is_rex = lambda slab: True
        try:
            assert "Fixed-count ReX batch has" in (error_of(build(**{"dataset.rex_pos_path": mixed})) or "")
        finally:
            L._slab_is_rex = real_select

        # Pre-filtered shards that do not match their manifest or this run's slabs: ValueError.
        bad = {}
        for name, edit in (("no_manifest", lambda d: os.remove(os.path.join(d, "manifest.json"))),
                           ("missing_shard", lambda d: os.remove(os.path.join(d, "rex-shards-pos-000001.tar"))),
                           ("resized_shard", lambda d: open(os.path.join(d, "rex-shards-pos-000000.tar"), "ab").write(b"x"))):
            bad[name] = os.path.join(tmp, name)
            shutil.copytree(rexpos, bad[name])
            edit(bad[name])

        # Off (0, DALE-CT-U and -G1): the original DataLoader; inconsistent settings raise.
        off = build(**{"dataset.rex_per_batch": 0})
        assert isinstance(off, DataLoader) and off.batch_size == 6
        for kw in ({"dataset.rex_per_batch": 6}, {"dataset.rex_per_batch": 7}, {"dataset.rex_per_batch": -1},
                   {"dataset.rex_per_batch": 2.5}, {"dataset.rex_ratio": 0.2},
                   {"dataset.natural_rex_mix": False}, {"dataset.gpu_augmentations": False},
                   {"dataset.rex_num_workers": 0}, {"dataset.dataset_path": no_rex},
                   {"dataset.rex_pos_path": None}, {"dataset.slab_size": 6.0}, {"dataset.fixed_slices": 8},
                   *({"dataset.rex_pos_path": d} for d in bad.values())):
            assert raises(ValueError, lambda: build(**kw)), kw
        print("   a negative slab in rex_pos_path raises; rex_per_batch=0 builds the original DataLoader; "
              ">= batch, negative, non-integer, with rex_ratio, without natural_rex_mix / gpu_augmentations / "
              "rex shards / rex_pos_path, a manifest whose slabs or shards differ: ValueError")
    finally:
        L._slab_is_rex = real_select
        for d in (root, no_rex, tmp):
            shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------------- guidance
def synthetic_batch(seed, b=3, d=6, real_masks=True):
    g = torch.Generator().manual_seed(seed)  # images: identical with or without masks
    g_mask = torch.Generator().manual_seed(seed + 1)
    vols, tss, rexs, is_rex = [], [], [], []
    for _ in range(b):
        vols.append([torch.rand(d, 128, 128, generator=g)])
        ts = torch.zeros(d, 128, 128, dtype=torch.long)
        rex = torch.zeros(d, 14, 128, 128, dtype=torch.uint8)
        if real_masks:
            ts[:, 20:110, 30:100] = torch.randint(1, 118, (d, 1, 1), generator=g_mask)
            rex[1:4, 9, 60:70, 60:75] = 255
        tss.append([ts])
        rexs.append([rex])
        is_rex.append(real_masks)
    return vols, tss, rexs, torch.tensor(is_rex)


class CenterRecorder:
    """Wraps the local-crop generator to log (slice, center, guided) per local crop.
    On CPU the augmentor's .to(device) is a no-op, so the slice tensor it passes is a
    view of the slab: its data pointer gives the slice index."""

    def __init__(self, aug):
        self.gen, self.records, self.slab = aug.guided_crop_gen_local, [], None
        self.orig = self.gen.get_params
        self.gen.get_params = self

    def __call__(self, image_tensor, pixel_coords=None):
        out = self.orig(image_tensor, pixel_coords)
        H, W = image_tensor.shape[-2:]
        z = (image_tensor.data_ptr() - self.slab.data_ptr()) // (H * W * image_tensor.element_size())
        self.records.append((int(z), *self.gen.last_center, pixel_coords is not None))
        return out


def test_guidance_modes():
    base = "configs/pretrain/dale_ct_u.yaml"  # guidance_mode: none, no explicit flags
    flags = lambda c: (BatchedGuidedDataAugmentationDINO_CT(c).use_rex_guidance,
                       BatchedGuidedDataAugmentationDINO_CT(c).use_ts_guidance)
    unflag = dict(use_rex_guidance=None, use_ts_guidance=None)
    off = dict(use_rex_guidance=False, use_ts_guidance=False)
    assert flags(small_cfg(base)) == (False, False)
    assert flags(small_cfg(base, guidance_mode="none", **unflag)) == (False, False)
    assert flags(small_cfg(base, guidance_mode="ts", **unflag)) == (False, True)
    assert flags(small_cfg(base, guidance_mode="ts_rex", **unflag)) == (True, True)
    assert flags(small_cfg(base, guidance_mode=None, **off)) == (False, False)  # explicit flags alone are honored
    assert flags(small_cfg(base, guidance_mode=None, **unflag)) == (True, True)  # default without either
    assert flags(small_cfg(base, guidance_mode="none", **off)) == (False, False)  # consistent explicit flags are fine
    assert raises(ValueError, lambda: BatchedGuidedDataAugmentationDINO_CT(small_cfg(base, guidance_mode="ts", **off)))
    assert raises(ValueError, lambda: BatchedGuidedDataAugmentationDINO_CT(small_cfg(base, guidance_mode="rex", **unflag)))
    print("ok  guidance_mode -> flags, conflicts and bad names raise")

    def run(aug, batch):
        random.seed(123)
        torch.manual_seed(123)
        with torch.no_grad():
            return aug(*batch[:3])

    none_aug = BatchedGuidedDataAugmentationDINO_CT(small_cfg(base))
    a, c = run(none_aug, synthetic_batch(1, real_masks=False)), run(none_aug, synthetic_batch(1, real_masks=True))
    for k in ("global_crops", "local_crops"):  # masks change only the (unused) labels, never the crops
        assert all(torch.equal(x, y) for x, y in zip(a[k], c[k]))
    print("ok  guidance_mode=none: the crops do not depend on the masks")

    for mode in ("ts", "ts_rex"):
        aug = BatchedGuidedDataAugmentationDINO_CT(small_cfg(base, guidance_mode=mode, **unflag))
        rec = CenterRecorder(aug)
        random.seed(0)
        torch.manual_seed(0)
        on_ts = on_rex = n_rex = n = 0
        for s in range(40):
            vols, tss, rexs, _ = synthetic_batch(100 + s, b=1)
            rec.slab, rec.records = vols[0][0], []
            with torch.no_grad():
                aug(vols, tss, rexs)
            for z, cy, cx, _ in rec.records:
                cy, cx = min(cy, 127), min(cx, 127)
                n += 1
                on_ts += bool(tss[0][0][z, cy, cx] > 0)
                if rexs[0][0][z].any():
                    n_rex += 1
                    on_rex += bool(rexs[0][0][z, :, cy, cx].any())
        assert on_ts == n, mode
        share = on_rex / n_rex
        assert (share > 0.65) if mode == "ts_rex" else (share < 0.2), (mode, share)
        print(f"ok  guidance_mode={mode}: centers on TS {on_ts}/{n}, on ReX where present {share:.2f}")


# ----------------------------------------------------------------------------- aux head
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_crops(aug, seed):
    vols, tss, rexs, is_rex = synthetic_batch(seed, b=2)
    out = aug(vols, tss, rexs)
    out["global_crops"] = torch.stack(out["global_crops"], dim=1)
    out["local_crops"] = torch.stack(out["local_crops"], dim=1)
    for k in list(out):
        if "ratios" in k and isinstance(out[k], list):
            out[k] = torch.stack(out[k], dim=1)
    out["is_rex_shard"] = is_rex
    return out


def ddp_worker(rank, world, port, model, ckpt_dir):
    import torch.distributed as dist
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from lejepa_core.lejepa_ssl_arch import SSLMetaArch
    from utils.distributed_checkpointer import DistributedCheckpointManager

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      WORLD_SIZE=str(world), LOCAL_RANK=str(rank))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    acc = Accelerator(cpu=True, mixed_precision="no",
                      kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=True)])
    cfg = small_cfg(f"configs/pretrain/dale_ct_{model}.yaml")
    cfg.train.max_iterations, cfg.train.warmup_iterations, cfg.train.batch_size_per_gpu = 20, 2, 2
    cfg.distribution.mixed_precision = "no"

    def build(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed + rank)  # rank-dependent init: the head broadcast must fix it
        return SSLMetaArch(config=cfg, accelerator=acc)

    def flat(m):
        return torch.cat([p.detach().reshape(-1) for p in m.parameters()])

    def same_on_all_ranks(t):
        out = [torch.zeros_like(t) for _ in range(world)]
        dist.all_gather(out, t)
        return all(torch.equal(out[0], o) for o in out)

    ssl = build(42)
    aug = BatchedGuidedDataAugmentationDINO_CT(cfg)
    head = ssl.aux_head
    g0 = {id(p) for p in ssl.optimizer.param_groups[0]["params"]}
    g1 = {id(p) for p in ssl.optimizer.param_groups[1]["params"]}
    assert id(head.ts_head.weight) in g0 and id(head.ts_head.bias) in g1
    assert hasattr(head, "rex_head") == (model == "d2")
    assert same_on_all_ranks(flat(head)), "head init must be broadcast from rank 0"
    w_init = flat(head).clone()
    for it in range(4):
        log, _ = ssl(it, make_crops(aug, seed=1000 * rank + it))  # different data on each rank
    assert ssl.optimizer.param_groups[0]["weight_decay"] == 0.04 and ssl.optimizer.param_groups[1]["weight_decay"] == 0
    assert not torch.equal(w_init, flat(head)), "aux head must train"
    assert same_on_all_ranks(flat(head)), "aux head gradients must be averaged across ranks"
    assert same_on_all_ranks(flat(acc.unwrap_model(ssl.lejepa_model)))
    assert "aux_head_dW_ts_head" in log and ("aux_head_dW_rex_head" in log) == (model == "d2")

    # Checkpoint round trip: a fresh model resumed from iter_4 takes the same next step.
    # (The checkpoint restores rank 0's RNG on every rank, so reseed for the comparison.)
    def next_step(net):
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99 + rank)
        net(4, make_crops(aug, seed=5000 + rank))

    DistributedCheckpointManager(model=ssl, optimizer=ssl.optimizer, save_dir=ckpt_dir, accelerator=acc).save(4)
    next_step(ssl)
    ssl2 = build(7)
    assert not torch.equal(flat(ssl2.aux_head), flat(head))
    mgr = DistributedCheckpointManager(model=ssl2, optimizer=ssl2.optimizer, save_dir=ckpt_dir, accelerator=acc)
    assert mgr.load_latest() == 4
    next_step(ssl2)
    assert torch.equal(flat(ssl2.aux_head), flat(head)), "resumed head (weights + AdamW state) must match"
    assert torch.equal(flat(acc.unwrap_model(ssl2.lejepa_model)), flat(acc.unwrap_model(ssl.lejepa_model)))
    if rank == 0:
        print(f"ok  DALE-CT-{model.upper()}: head in optimizer groups 0/1 (wd 0.04/0), trains, identical across ranks, "
              f"checkpoint round trip reproduces the next step | last log: "
              f"{' '.join(p for p in log.split(chr(9)) if p.startswith('aux'))}")
    resume_failures(rank, ssl, acc, ckpt_dir)
    dist.destroy_process_group()


def resume_failures(rank, ssl, acc, ckpt_dir):
    """A checkpoint that exists but does not load on every rank stops every rank; none
    carries on with fresh or partly loaded state. So does an error while looking for one
    (an NFS error is not "no checkpoint"). No checkpoint: a fresh start."""
    import torch.distributed as dist
    from utils.distributed_checkpointer import DistributedCheckpointManager
    from lejepa_core.main_lejepa_trainer import Trainer
    it_dir = os.path.join(ckpt_dir, "iter_4")
    opt_path = os.path.join(it_dir, "optimizer.pt")
    good_opt = open(opt_path, "rb").read() if rank == 0 else None

    def outcome():
        mgr = DistributedCheckpointManager(model=ssl, optimizer=ssl.optimizer, save_dir=ckpt_dir, accelerator=acc)
        try:
            return mgr.load_latest()
        except RuntimeError as e:
            assert "on every rank" in str(e), e
            return "stopped"

    def on_rank0(fn):
        if rank == 0:
            fn()
        dist.barrier()

    # 1. The review's case: optimizer state saved without the head (model loads, AdamW cannot).
    def drop_head_from_optimizer():
        sd = torch.load(opt_path, weights_only=False)
        order = [p for g in ssl.optimizer.param_groups for p in g["params"]]
        head = {i for i, p in enumerate(order) if any(p is q for q in ssl.aux_head.parameters())}
        for g in sd["param_groups"]:
            g["params"] = [i for i in g["params"] if i not in head]
        sd["state"] = {i: v for i, v in sd["state"].items() if i not in head}
        torch.save(sd, opt_path)
    def restore_optimizer():
        with open(opt_path, "wb") as f:
            f.write(good_opt)
    on_rank0(drop_head_from_optimizer)
    assert outcome() == "stopped"
    on_rank0(restore_optimizer)
    assert outcome() == 4  # the intact file loads again

    # 2. Only rank 1 fails (an unreadable rng.pt there): rank 0 loaded fine, yet both stop.
    real_load = torch.load

    def flaky_load(path, *a, **k):
        if str(path).endswith("rng.pt"):
            raise OSError("simulated read error")
        return real_load(path, *a, **k)
    torch.load = flaky_load if rank == 1 else real_load
    try:
        assert outcome() == "stopped"
    finally:
        torch.load = real_load

    # 3. Rank 1 cannot list the checkpoint directory (an NFS error): both stop, no fresh start.
    real_listdir = os.listdir

    def failing_listdir(path):
        if str(path).startswith(ckpt_dir):
            raise OSError("simulated listing error")
        return real_listdir(path)
    os.listdir = failing_listdir if rank == 1 else real_listdir
    try:
        assert outcome() == "stopped"
    finally:
        os.listdir = real_listdir

    # 3b. An NFS error (ESTALE) on every rank when stat-ing the checkpoint directory, or only its
    #     iter_* entries: both stop. os.path.isdir/exists return False on any OSError, so before
    #     the fix every rank found no checkpoint and resume restarted from iteration 0.
    real_stat = os.stat
    for failing in (lambda p: p == ckpt_dir, lambda p: p.startswith(os.path.join(ckpt_dir, "iter_"))):
        mgr = DistributedCheckpointManager(model=ssl, optimizer=ssl.optimizer, save_dir=ckpt_dir, accelerator=acc)

        def stale_stat(path, *a, **k):
            if failing(str(path)):
                raise OSError(errno.ESTALE, "simulated stale file handle", str(path))
            return real_stat(path, *a, **k)
        os.stat = stale_stat
        try:
            got = mgr.load_latest()
        except RuntimeError as e:
            assert "on every rank" in str(e), e
            got = "stopped"
        finally:
            os.stat = real_stat
        assert got == "stopped", got
    assert outcome() == 4  # readable again: it resumes

    # 4. A truncated model.pt.
    model_path = os.path.join(it_dir, "model.pt")
    on_rank0(lambda: os.truncate(model_path, 1000))
    assert outcome() == "stopped"

    # 5. No checkpoint: a fresh start, from the empty directory created at startup or from no
    #    directory at all. 6. An interrupted newer save (no app_state.pt) is skipped.
    gone = os.path.join(ckpt_dir, "gone")
    mgr = DistributedCheckpointManager(model=ssl, optimizer=ssl.optimizer, save_dir=gone, accelerator=acc)
    on_rank0(lambda: os.rmdir(gone))
    assert mgr.load_latest() == -1
    fresh = os.path.join(ckpt_dir, "fresh")
    mgr = DistributedCheckpointManager(model=ssl, optimizer=ssl.optimizer, save_dir=fresh, accelerator=acc)
    assert mgr.load_latest() == -1
    mgr.save(2)

    def interrupted_save():
        os.makedirs(os.path.join(fresh, "iter_3"))
        shutil.copy(os.path.join(fresh, "iter_2", "model.pt"), os.path.join(fresh, "iter_3"))
    on_rank0(interrupted_save)
    assert mgr.load_latest() == 2

    # The max_train_seconds break is all-reduced: rank 0 past the limit -> both ranks stop.
    for elapsed, want in (((100, 0), True), ((0, 0), False)):
        stub = types.SimpleNamespace(accelerator=acc, max_train_seconds=10.0,
                                     train_start_time=__import__("time").time() - elapsed[rank])
        assert Trainer._time_limit_reached(stub) is want

    # The final save after a resume at max_iter is skipped only if every rank finds the resumed
    # checkpoint complete (all-reduced: the save has barriers). A step since the resume: saved.
    for missing, want in ((([], ["model.safetensors"]), False), (([], []), True)):
        stub = types.SimpleNamespace(accelerator=acc, start_iteration=4,
                                     _missing_checkpoint_files=lambda it: missing[rank])
        assert Trainer._resumed_checkpoint_complete(stub, 4) is want
        assert Trainer._resumed_checkpoint_complete(stub, 5) is False
    if rank == 0:
        print("   resume: optimizer without the head, a read error or a listing error on rank 1 only, an "
              "NFS error (ESTALE) stat-ing the directory or its entries on every rank, a truncated model.pt "
              "-> every rank stops; incomplete newer save skipped; empty or no directory -> fresh start; "
              "max_train_seconds on one rank stops both; resumed at max_iter -> no rank saves again unless "
              "a rank finds a file missing")


def test_aux_head():
    for model in ("d1", "d2"):
        with tempfile.TemporaryDirectory() as ckpt_dir:  # ~300 MB of small-ViT checkpoint
            mp.spawn(ddp_worker, args=(2, free_port(), model, ckpt_dir), nprocs=2, join=True)


def test_final_checkpoint():
    """The final checkpoint is saved once: not again after the loop has saved that iteration,
    nor by a job that resumed at max_iter and finds it complete (a failed second save would
    delete the complete one, and a killed one would leave truncated files). DONE is written only
    when the final checkpoint files exist with non-zero size; otherwise train() raises and
    writes no DONE."""
    import lejepa_core.main_lejepa_trainer as T

    class Manager:  # stands in for both checkpointers: writes the files, or fails like them
        def __init__(self, root, files, fail_at=None, empty=False):
            self.rank_save_dir = self.save_dir = root
            self.files, self.fail_at, self.empty, self.saves, self.scheduler = files, fail_at, empty, [], None

        def save(self, iteration):
            self.saves.append(iteration)
            d = os.path.join(self.save_dir, f"iter_{iteration}")
            os.makedirs(d, exist_ok=True)
            for f in self.files:
                with open(os.path.join(d, f), "wb") as fh:
                    fh.write(b"" if self.empty else b"weights")
            if iteration == self.fail_at:  # the checkpointers' except branch removes the directory
                shutil.rmtree(d)

    class SSL:
        scheduler, early_stop_triggered, optimizer = types.SimpleNamespace(save_best=False), False, None

        def __call__(self, iteration, crops, initialize=False):
            return f"Iter: {iteration}", None

    def batches():
        while True:
            yield {"volumes_list": [], "ts_masks_list": [], "rex_masks_list": []}

    def run(max_iter, freq, fail_at=None, empty=False, start=0, on_disk=()):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "run"))
        train_m = Manager(os.path.join(root, "train_checkpoints"), ["model.pt", "optimizer.pt", "rng.pt", "app_state.pt"])
        model_m = Manager(os.path.join(root, "model_checkpoints"), ["model.safetensors"], fail_at, empty)
        for name in on_disk:  # "train", "model": checkpointers whose iter_<start> a resumed job finds
            m = {"train": train_m, "model": model_m}[name]
            m.save(start)
            m.saves.clear()
        real = T.get_periodic_train_checkpointer, T.get_periodic_backbone_checkpointer_ddp
        T.get_periodic_train_checkpointer = lambda **kw: (start, train_m)
        T.get_periodic_backbone_checkpointer_ddp = lambda **kw: model_m
        tr = T.Trainer.__new__(T.Trainer)
        tr.config = OmegaConf.create({"train": {"max_iterations": max_iter, "saveckp_freq": freq, "model_name": "run",
                                                "mask_check_batches": 0}, "output_folders": {"main_output": root}})
        tr.accelerator = types.SimpleNamespace(is_main_process=True, process_index=0, local_process_index=0,
                                               device="cpu", wait_for_everyone=lambda: None)
        tr.ssl_model, tr.dataset, tr.train_loader, tr.gpu_aug = SSL(), types.SimpleNamespace(), batches(), True
        tr.gpu_augmentor = lambda v, t, r: {"global_crops": [torch.zeros(1, 1, 4, 4)] * 2,
                                            "local_crops": [torch.zeros(1, 1, 2, 2)] * 2}
        tr.dist_type, tr.model_name, tr.gc_freq = T.DistributedType.MULTI_GPU, "run", 50
        tr.model_params = types.SimpleNamespace(timm_arch=True)  # no sample images
        try:
            error = None
            try:
                tr.train()
            except RuntimeError as e:
                error = str(e)
            return train_m.saves, model_m.saves, os.path.exists(os.path.join(root, "run", "DONE")), error
        finally:
            T.get_periodic_train_checkpointer, T.get_periodic_backbone_checkpointer_ddp = real
            shutil.rmtree(root, ignore_errors=True)

    assert run(4, 2) == ([2, 4], [2, 4], True, None)  # before the fix: [2, 4, 4]
    assert run(5, 2) == ([2, 4, 5], [2, 4, 5], True, None)  # the loop did not save iteration 5
    for kw in ({"fail_at": 4}, {"empty": True}):
        saves, model_saves, done, error = run(4, 2, **kw)
        assert saves == [2, 4] and not done and error and "model.safetensors" in error, (kw, saves, done, error)
    # A tail that resumes at max_iter (iter_4 complete, DONE missing) writes DONE without saving
    # iter_4 again; if the backbone weights of iter_4 are missing, it saves them.
    assert run(4, 2, start=4, on_disk=("train", "model")) == ([], [], True, None)  # before: [4], [4]
    assert run(4, 2, start=4, on_disk=("train",)) == ([4], [4], True, None)
    print("ok  final checkpoint saved once (iter 4 of 4 with saves every 2: [2, 4]; 5 of 5: [2, 4, 5]); a "
          "failed or empty final save -> no DONE, train() raises; resumed at max_iter with iter_4 complete "
          "-> DONE, no save; without its backbone weights -> saved once, DONE")


def test_pretrain_configs():
    """The five pretraining configs: the shared schedule, the guidance and aux-head settings
    of each model, checkpoints whose last one falls at max_iterations (so train() skips the
    duplicate final save), and the last 3 train and 3 backbone checkpoints kept."""
    import inspect
    from utils import dino_utils
    want = {  # guidance_mode, rex_per_batch, aux head on, aux ReX targets
        "u": ("none", 0, False, False), "g1": ("ts", 0, False, False), "g2": ("ts_rex", 22, False, False),
        "d1": ("ts_rex", 22, True, False), "d2": ("ts_rex", 22, True, True)}
    for key, (mode, k, aux, rex) in want.items():
        cfg = OmegaConf.load(f"configs/pretrain/dale_ct_{key}.yaml")
        OmegaConf.resolve(cfg)  # the ${oc.env:...} path placeholders resolve
        t = cfg.train
        assert (t.max_iterations, t.batch_size_per_gpu, t.warmup_iterations) == (50000, 64, 5000), key
        assert (t.lr, t.min_lr, t.weight_decay) == (3e-4, 3e-5, 0.04), key
        assert t.saveckp_freq in (1000, 2000) and t.max_iterations % t.saveckp_freq == 0, (key, t.saveckp_freq)
        assert cfg.crops.guidance_mode == mode and cfg.dataset.get("rex_per_batch", 0) == k, key
        if k:
            assert cfg.dataset.rex_pos_path == cfg.dataset.dataset_path + "_rexpos", key
        assert bool(cfg.auxiliary.enable) == aux, key
        if aux:  # D1: TS targets only, at half the weight, so each TS term weighs 0.025 as in D2
            assert (bool(cfg.auxiliary.use_rex), cfg.auxiliary.aux_weight) == (rex, 0.1 if rex else 0.05), key
    for fn in (dino_utils.get_periodic_train_checkpointer, dino_utils.get_periodic_backbone_checkpointer_ddp):
        assert inspect.signature(fn).parameters["max_to_keep"].default == 3, fn.__name__
    print("ok  five pretraining configs: schedule, guidance and aux-head settings per model, "
          "checkpoints dividing max_iterations; the last 3 train and 3 backbone checkpoints kept")


def test_cls_only_extraction():
    """--cls-only saves the same CLS tokens as the full extraction, without the patch array."""
    print("== dense-probe extraction: --cls-only ==")
    import timm
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import ctrate_generate_embeddings_model_comparison as E
    torch.manual_seed(0)
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0,
                              in_chans=1, img_size=256, dynamic_img_size=True).eval()
    spec = {"backbone_type": "timm", "num_register_tokens": 0, "embed_dim": 192}
    g = torch.Generator().manual_seed(1)
    vols = []
    for i, d in enumerate((5, 3)):  # air around a soft-tissue disc, so the body crop finds a body
        v = torch.full((d, 96, 96), -1000.0)
        yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
        disc = (yy - 48) ** 2 + (xx - 48) ** 2 < 35 ** 2
        v[:, disc] = 40.0 + 200.0 * torch.randn(d, int(disc.sum()), generator=g)
        vols.append((v[None], torch.zeros(1), [f"valid_{i}_a_1.npy"]))
    with tempfile.TemporaryDirectory() as tmp:
        full, cls = os.path.join(tmp, "full"), os.path.join(tmp, "cls")
        E.run_embedding_extraction(model, spec, vols, full, slice_batch_size=2)
        E.run_embedding_extraction(model, spec, vols, cls, slice_batch_size=2, cls_only=True)
        for i, d in enumerate((5, 3)):
            a = np.load(os.path.join(full, f"valid_{i}_a_1.npz"))
            b = np.load(os.path.join(cls, f"valid_{i}_a_1.npz"))
            assert set(a.files) == {"cls", "patch"} and set(b.files) == {"cls"}, (a.files, b.files)
            assert b["cls"].shape == (d, 192) and np.array_equal(a["cls"], b["cls"])
        assert E._validate_npz(os.path.join(cls, "valid_0_a_1.npz"), ("cls",))  # rerun skips it
        assert not E._validate_npz(os.path.join(cls, "valid_0_a_1.npz"))  # a full run redoes it
        assert not os.path.exists(os.path.join(cls, "valid_0_a_1.npz"))
    print("   CLS tokens identical to the full extraction; no patch array; reruns skip valid files")


def test_paired_deltas():
    """--pairs planned: missing models skipped (an error with --require-all), raw and Holm
    p-values per task family. --pairs added: raw p-values only."""
    print("== paired bootstrap deltas ==")
    import json
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import paired_bootstrap_deltas as P
    assert np.allclose(P.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert all(len(P.PLANNED_PAIRS[t]) == 15 and len(P.ADDED_PAIRS[t]) == 2 for t in P.TASKS)
    rng = np.random.default_rng(0)
    n, names = 80, [f"vol_{i}" for i in range(80)]
    y = (rng.random((n, 3)) < 0.4).astype(int)
    noise = {"dale_ct_u": 0.9, "dale_ct_g2": 0.5, "dale_ct_d2": 0.45, "curia_2": 0.7}  # G1, D1, baselines absent
    argv = sys.argv

    def run(*args):
        sys.argv = ["paired_bootstrap_deltas.py", *args, "--per-run", per_run, "--workers", "2"]
        try:
            P.main()
        finally:
            sys.argv = argv

    with tempfile.TemporaryDirectory() as per_run:
        for m, sd in noise.items():
            for task, seeds in (("ctrate", [0]), ("rad_frozen", [0, 1]), ("rad_retrained", [0, 1])):
                for seed in seeds:
                    prob = np.clip(y + sd * rng.normal(size=y.shape), 0, None)
                    np.savez(os.path.join(per_run, f"{m}_{task}_seed{seed}.npz"), y_true=y, y_prob=prob)
                    lo, hi = np.percentile(P.resample_scores((m, seed, y, prob, P.TASK_SEED[task]))[2], P.CI, axis=0)
                    json.dump({"test_volume_names": names,
                               "bootstrap": {"macro": {"auroc": [lo[0], hi[0]], "auprc": [lo[1], hi[1]]}}},
                              open(os.path.join(per_run, f"{m}_{task}_seed{seed}.json"), "w"))
        out = os.path.join(per_run, "deltas.json")
        run("--out", out)
        res = json.load(open(out))
        out_added = os.path.join(per_run, "deltas_added.json")
        run("--pairs", "added", "--out", out_added)
        added = json.load(open(out_added))

        # --require-all: a model without per_run results stops the run and nothing is
        # written; with every model of every pair present it changes nothing.
        out_all = os.path.join(per_run, "deltas_require_all.json")
        try:
            run("--require-all", "--out", out_all)
            stopped = None
        except SystemExit as e:
            stopped = str(e.code)
        assert stopped and "dale_ct_g1" in stopped and not os.path.exists(out_all), stopped
        present = [("dale_ct_g2", "dale_ct_u"), ("dale_ct_d2", "dale_ct_u"),
                   ("dale_ct_g2", "curia_2"), ("dale_ct_d2", "curia_2")]
        saved = P.MODELS, P.PLANNED_PAIRS
        P.MODELS, P.PLANNED_PAIRS = ["dale_ct_u", "dale_ct_g2", "dale_ct_d2"], {t: present for t in P.TASKS}
        try:
            run("--require-all", "--out", out_all)
        finally:
            P.MODELS, P.PLANNED_PAIRS = saved
        res_all = json.load(open(out_all))
        res_all["settings"].pop("pairs"), res["settings"].pop("pairs")
        assert res_all == res
    for task in P.TASKS:
        rows = {(r["a"], r["b"]): r for r in res[task]["deltas"]}
        assert set(rows) == set(present), rows.keys()
        for r in rows.values():
            for k in ("auroc", "auprc"):
                assert r[k]["holm_family_size"] == 4 and r[k]["p_holm"] >= r[k]["p_two_sided"]
        assert rows[("dale_ct_g2", "dale_ct_u")]["auroc"]["delta"] > 0
        rows = {(r["a"], r["b"]): r for r in added[task]["deltas"]}
        assert set(rows) == {("dale_ct_d2", "dale_ct_g2")} and "p_holm" not in rows[("dale_ct_d2", "dale_ct_g2")]["auroc"]
    print("   Holm matches a hand computation; with models missing, each task keeps the 4 computable "
          "planned pairs, with raw and Holm p (family of 4); --pairs added gives raw p only; "
          "--require-all stops on a missing model (nothing written) and changes nothing when every "
          "model is present")


def test_aggregate_only():
    """run_error_bars.py aggregate --only: after an earlier full aggregate, re-aggregating only
    the models added since leaves every aggregate file, all_metadata.json included,
    byte-identical to one full run over everything, and does not rewrite the other models'
    files. An unknown model, or a kept file that a full run would now write differently,
    stops the run before it writes anything."""
    print("== error-bars aggregate --only ==")
    import json
    import yaml
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_error_bars as E
    cfg = E.load_config("configs/linear_probes.yaml")
    cfg["bootstrap"]["n_resamples"] = 10
    for k in ("ct_rate_classes", "rad_chestct_classes"):  # 4 classes each: a fast test
        cfg["experiment"][k] = cfg["experiment"][k][:4]
    bs = cfg["bootstrap"]
    old = {"colipri": 1, "curia_2": 2, "dale_ct_u": 2}  # seeds; aggregated by the earlier full run
    new = {"dale_ct_g1": 2, "dale_ct_d1": 2}  # per_run results added since
    rng = np.random.default_rng(0)
    work = tempfile.mkdtemp()
    try:
        src = os.path.join(work, "src")
        os.makedirs(src)
        for arm, n in (("ctrate", 40), ("rad_frozen", 30), ("rad_retrained", 30)):
            names = E.label_names_for(cfg, arm)
            y = (rng.random((n, len(names))) < 0.3).astype(int)
            for model, n_seeds in {**old, **new}.items():
                for seed in range(n_seeds):
                    prob = np.clip(0.4 * y + 0.6 * rng.random(y.shape), 0, 1)
                    pred = (prob > 0.5).astype(int)
                    npz = os.path.join(src, f"{model}_{arm}_seed{seed}.npz")
                    np.savez(npz, y_true=y, y_prob=prob, y_pred=pred)
                    mci, pci = E.bootstrap_ci(y, prob, pred, names, bs["n_resamples"],
                                              E.task_seed_for(cfg, arm), bs["ci_percentiles"])
                    E.write_json(npz[:-4] + ".json", E._per_run_record(
                        cfg, model, arm, seed, {"lr": 0.01, "pooling": "mean"}, [0.5] * len(names),
                        E.compute_metrics(y, prob, pred, names), names, y, [f"vol_{i}" for i in range(n)],
                        mci, pci, bs, npz, 100, 20, n))

        def add_runs(root, models):
            os.makedirs(os.path.join(root, "per_run"), exist_ok=True)
            for f in os.listdir(src):
                if any(f.startswith(m + "_") for m in models):
                    shutil.copy2(os.path.join(src, f), os.path.join(root, "per_run", f))

        def aggregate(root, *only):
            c = copy.deepcopy(cfg)
            c["output"]["root"] = root
            path = os.path.join(root, "config.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(c, f)
            argv = sys.argv
            sys.argv = ["run_error_bars.py", "--config", path, "--mode", "aggregate"] + (["--only", *only] if only else [])
            try:
                E.main()
            finally:
                sys.argv = argv

        def files(root):
            d = os.path.join(root, "aggregate")
            return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))}

        def stops(root, *only):
            before = files(root)
            try:
                aggregate(root, *only)
            except SystemExit as e:
                assert files(root) == before, "a stopped run must write nothing"
                return str(e.code)
            raise AssertionError(f"aggregate --only {only} did not stop")

        full, inc = os.path.join(work, "full"), os.path.join(work, "incremental")
        add_runs(full, {**old, **new})
        aggregate(full)  # one full run over everything
        add_runs(inc, old)
        aggregate(inc)  # the earlier full run
        agg_dir = os.path.join(inc, "aggregate")
        kept = {f: os.stat(os.path.join(agg_dir, f)).st_mtime_ns for f in os.listdir(agg_dir) if f != "all_metadata.json"}
        add_runs(inc, new)
        aggregate(inc, "dale_ct_g1,dale_ct_d1")
        assert files(inc) == files(full) and len(files(full)) == 3 * len({**old, **new}) + 1
        assert all(os.stat(os.path.join(agg_dir, f)).st_mtime_ns == t for f, t in kept.items()), "kept files rewritten"

        assert "no per_run results for ['dale_ct_x']" in stops(inc, "dale_ct_x")
        both_new = ("dale_ct_g1", "dale_ct_d1")
        changed = os.path.join(inc, "per_run", "curia_2_rad_frozen_seed1.json")  # a kept model's result changed
        rec = json.load(open(changed))
        rec["macro"]["auroc"] += 0.01
        E.write_json(changed, rec)
        assert "curia_2/rad_frozen" in stops(inc, *both_new)
        shutil.copy2(os.path.join(src, "curia_2_rad_frozen_seed1.json"), changed)
        npz = os.path.join(inc, "per_run", "dale_ct_u_rad_retrained_seed1.npz")  # gone: a full run writes no CI
        os.rename(npz, npz + ".gone")
        assert "dale_ct_u/rad_retrained" in stops(inc, *both_new)
        os.rename(npz + ".gone", npz)
        pct = bs["ci_percentiles"]
        bs["ci_percentiles"] = [5.0, 95.0]  # the kept CIs used the earlier percentiles
        assert "curia_2/ctrate" in stops(inc, *both_new)
        bs["ci_percentiles"] = pct
        os.remove(os.path.join(agg_dir, "colipri_ctrate.json"))  # never aggregated
        assert "colipri/ctrate" in stops(inc, *both_new)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"ok  --only after an earlier full run: all {3 * len({**old, **new}) + 1} aggregate files "
          f"(all_metadata.json included) byte-identical to one full run, the {len(kept)} kept files not "
          f"rewritten; an unknown model, a changed per_run record, a missing .npz, changed CI "
          f"percentiles or a missing kept file stops it before any write")


def test_probe_split():
    """scripts/build_probe_split.py: the directories it builds from a split file give the
    probe dataloader exactly that file's train / val / test scans (val from the seed-42
    draw of 1,000 patients); a file that disagrees with the draw, or a destination with
    other files, stops it."""
    import pandas as pd
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import build_probe_split as S
    from dataloaders.dataloader_embeddings import _create_ctrate_datasets
    rng = np.random.default_rng(0)
    work = tempfile.mkdtemp()
    try:
        # CT-RATE-style labels: 1,400 training patients with 1-2 scans, 60 validation scans
        train_vols = [f"train_{p}_{s}_1.nii.gz" for p in rng.permutation(np.arange(1, 1401))
                      for s in "ab"[:rng.integers(1, 3)]]
        test_vols = [f"valid_{p}_a_1.nii.gz" for p in range(1, 61)]
        cls = ["c0", "c1"]
        for name, vols in (("train_labels.csv", train_vols), ("valid_labels.csv", test_vols)):
            pd.DataFrame({"VolumeName": vols, **{c: rng.integers(0, 2, len(vols)) for c in cls}}).to_csv(
                os.path.join(work, name), index=False)
        val_pids, _ = S.val_patients(os.path.join(work, "train_labels.csv"))
        subset = [v for v in train_vols if rng.random() < 0.3]  # the probe subset of the training split
        rows = [(v[:-7], "val" if S.patient_id(v) in val_pids else "train") for v in subset]
        rows += [(v[:-7], "test") for v in test_vols[:50]]
        split_csv = os.path.join(work, "split.csv")
        pd.DataFrame(rows, columns=["volume_id", "role"]).assign(experiment="probe").to_csv(split_csv, index=False)
        for d, vols in (("src_train", train_vols), ("src_test", test_vols)):
            os.makedirs(os.path.join(work, d))
            for v in vols:
                np.save(os.path.join(work, d, v[:-7] + ".npy"), rng.random((2, 4), dtype=np.float32))
        args = ["--split-file", split_csv, "--train-labels", os.path.join(work, "train_labels.csv"),
                "--src-train", os.path.join(work, "src_train"), "--src-test", os.path.join(work, "src_test"),
                "--dst-train", os.path.join(work, "dst_train"), "--dst-test", os.path.join(work, "dst_test")]
        S.main(args)
        cfg = {"data": {"train_label_path": os.path.join(work, "train_labels.csv"),
                        "val_label_path": os.path.join(work, "valid_labels.csv"),
                        "train_embedding_dir": os.path.join(work, "dst_train"),
                        "val_embedding_dir": os.path.join(work, "dst_test")},
               "experiment": {"seed": 42, "ct_rate_classes": cls, "num_cache_workers": 1}}
        tr, va, te = _create_ctrate_datasets(cfg)
        want = {r: sorted(v for v, role in rows if role == r) for r in ("train", "val", "test")}
        got = {"train": sorted(tr.names_cache), "val": sorted(va.names_cache), "test": sorted(te.names_cache)}
        assert got == want, {r: (len(got[r]), len(want[r])) for r in want}
        assert all(len(want[r]) for r in want)

        def stops(argv):
            try:
                S.main(argv)
            except SystemExit as e:
                return str(e.code)
            raise AssertionError("build_probe_split did not stop")
        bad = os.path.join(work, "bad.csv")
        flipped = [(v, "train" if r == "val" else r) for v, r in rows]
        pd.DataFrame(flipped, columns=["volume_id", "role"]).to_csv(bad, index=False)
        assert "different role" in stops(["--split-file", bad] + args[2:])
        open(os.path.join(work, "dst_test", "valid_999_a_1.npy"), "w").close()
        assert "outside the split" in stops(args)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"ok  probe split: linked dirs give the dataloader the file's {len(want['train'])} train / "
          f"{len(want['val'])} val / {len(want['test'])} test scans; a file that disagrees with the draw, "
          "or extra files in a destination, stop it")


def test_latent_continuity():
    """scripts/latent_continuity.py on hand-computable scans."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import latent_continuity as C
    # a quarter circle in 16 steps: cosine distances 1 - cos(pi/32) each, first-last distance 1
    th = np.linspace(0, np.pi / 2, 17)[:16]
    th = th / th[-1] * (np.pi / 2)
    arc = np.stack([np.cos(th), np.sin(th)], 1) * 3.0  # scale does not matter
    want = 1.0 / (15 * (1 - np.cos(np.pi / 2 / 15)))
    assert abs(C.continuity(arc) - want) < 1e-8 * want, (C.continuity(arc), want)
    back = np.concatenate([arc, arc[::-1]])  # out and back: first = last
    assert abs(C.continuity(back)) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        np.save(os.path.join(d, "a.npy"), arc)
        np.save(os.path.join(d, "b.npy"), back)
        np.save(os.path.join(d, "short.npy"), arc[:15])  # < 16 slices: skipped
        assert abs(C.main(["--embeddings-dir", d]) - want / 2) < 1e-8 * want
    print("ok  latent continuity: hand-computed arc and out-and-back scans; short scans skipped")


if __name__ == "__main__":
    test_mask_rules()
    test_loader_end_to_end()
    test_fixed_count_loader()
    test_guidance_modes()
    test_aux_head()
    test_final_checkpoint()
    test_pretrain_configs()
    test_cls_only_extraction()
    test_paired_deltas()
    test_aggregate_only()
    test_probe_split()
    test_latent_continuity()
    print("ALL TRAINING CHECKS PASSED")
