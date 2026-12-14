"""
Encoder-view geometry for the dense (slice- and patch-level) probes.
===================================================================

Every model-comparison encoder sees an axial slice through Cropped256Preprocessor
("cropped_256"): a square ROI around the body, resized to 256 x 256 with
torchvision roi_align, then for patch-14 models (DINOv2) nearest-resized to
252 x 252. Patch labels have to be computed on that same view, so this module
holds both halves:

  * Cropped256Preprocessor: the preprocessing of
    ctrate_generate_embeddings_model_comparison.py (which re-exports it), with the
    square-ROI arithmetic in square_box() so the box can be recorded.
  * TokenPooler: maps a full-resolution label slice onto the token grid of that
    view. It applies the same linear resampling as the image (roi_align bilinear
    weights for the recorded box, the nearest 256 -> 252 resize, then a mean over
    each patch), so a token's value is the fraction of its view footprint covered
    by each class.

The embedding loop computes one box per chunk of CHUNK slices (the body mask is
OR-ed over the chunk), so volume_crop_boxes() reproduces that chunking. The probe
loader checks that the boxes stored with the labels equal the boxes stored with
the features, for every slice.
"""

import numpy as np
import torch

CHUNK = 256          # slices per preprocessing chunk (embedding --slice-batch-size)
ROI_SIZE = 256       # roi_align output size (cropped_256)
# token grid -> (final view size, patch size): 16 x 16 patches of a 256 view (patch-16
# LeJEPA models), 18 x 18 patches of the 252 view (patch-14 DINOv2).
GRIDS = {16: (256, 16), 18: (252, 14)}


# ---------------------------------------------------------------------------
# Preprocessing (cropped_256)
# ---------------------------------------------------------------------------

class Cropped256Preprocessor:
    """
    Body-cropped square ROI, resized to 256x256, normalized.
    Matches the cropped_256 method from MultiMethodProcessor.
    """

    def __init__(self, clip_min=-997.0, clip_max=888.0, mean_hu=-142.39, std_hu=360.97):
        self.clip_min = clip_min
        self.clip_max = clip_max
        range_val = clip_max - clip_min if (clip_max - clip_min) > 0 else 1.0
        self.norm_mean = (mean_hu - clip_min) / range_val
        self.norm_std = std_hu / range_val

    def normalize(self, volume):
        """Z-score normalization."""
        volume = torch.clamp(volume, self.clip_min, self.clip_max)
        range_val = self.clip_max - self.clip_min
        volume = (volume - self.clip_min) / (range_val if range_val > 0 else 1.0)
        volume = (volume - self.norm_mean) / self.norm_std
        return volume

    def compute_body_mask(self, slices):
        """GPU-batched morphological body masking."""
        solid_tissue = (slices > -500).float()
        kernel_size = 25
        pad = kernel_size // 2
        eroded = 1.0 - torch.nn.functional.max_pool2d(
            1.0 - solid_tissue, kernel_size=kernel_size, stride=1, padding=pad
        )
        body_mask = torch.nn.functional.max_pool2d(
            eroded, kernel_size=kernel_size, stride=1, padding=pad
        ) > 0.5
        return body_mask

    def get_global_bbox(self, body_mask):
        """Find a single global square bounding box from body masks."""
        B, C, H, W = body_mask.shape
        global_body_mask = body_mask.any(dim=0, keepdim=True)

        rows = global_body_mask.any(dim=3).squeeze(1)
        cols = global_body_mask.any(dim=2).squeeze(1)
        valid = rows.any(dim=1)

        rmin = torch.argmax(rows.float(), dim=1)
        rmax = H - 1 - torch.argmax(torch.flip(rows, dims=[1]).float(), dim=1)
        cmin = torch.argmax(cols.float(), dim=1)
        cmax = W - 1 - torch.argmax(torch.flip(cols, dims=[1]).float(), dim=1)

        rmin = torch.where(valid, rmin, torch.zeros_like(rmin))
        rmax = torch.where(valid, rmax, torch.full_like(rmax, H - 1))
        cmin = torch.where(valid, cmin, torch.zeros_like(cmin))
        cmax = torch.where(valid, cmax, torch.full_like(cmax, W - 1))

        return rmin, rmax, cmin, cmax

    def square_box(self, rmin, rmax, cmin, cmax, H, W):
        """Square ROI around the bbox, shifted inside the image: rows
        [sq_rmin, sq_rmax), cols [sq_cmin, sq_cmax), as passed to roi_align."""
        bbox_h = rmax - rmin + 1
        bbox_w = cmax - cmin + 1
        side = torch.max(bbox_h, bbox_w)

        center_r = (rmin + rmax) // 2
        center_c = (cmin + cmax) // 2

        sq_rmin = center_r - side // 2
        sq_cmin = center_c - side // 2

        sq_rmin = torch.clamp(sq_rmin, min=0)
        sq_rmax = sq_rmin + side
        overflow_r = sq_rmax - H
        sq_rmin = torch.where(overflow_r > 0, sq_rmin - overflow_r, sq_rmin)
        sq_rmax = torch.where(overflow_r > 0, torch.full_like(sq_rmax, H), sq_rmax)
        sq_rmin = torch.clamp(sq_rmin, min=0)

        sq_cmin = torch.clamp(sq_cmin, min=0)
        sq_cmax = sq_cmin + side
        overflow_c = sq_cmax - W
        sq_cmin = torch.where(overflow_c > 0, sq_cmin - overflow_c, sq_cmin)
        sq_cmax = torch.where(overflow_c > 0, torch.full_like(sq_cmax, W), sq_cmax)
        sq_cmin = torch.clamp(sq_cmin, min=0)
        return sq_rmin, sq_rmax, sq_cmin, sq_cmax

    def crop_square_roi(self, slices, rmin, rmax, cmin, cmax, target_size):
        """Crop a square ROI and resize to target_size."""
        import torchvision
        B = slices.shape[0]
        H, W = slices.shape[2], slices.shape[3]

        sq_rmin, sq_rmax, sq_cmin, sq_cmax = self.square_box(rmin, rmax, cmin, cmax, H, W)

        batch_idx = torch.arange(B, device=slices.device).unsqueeze(1).float()
        boxes = torch.cat([
            batch_idx,
            sq_cmin.repeat(B, 1).float(),
            sq_rmin.repeat(B, 1).float(),
            sq_cmax.repeat(B, 1).float(),
            sq_rmax.repeat(B, 1).float()
        ], dim=1).to(dtype=slices.dtype)

        resized = torchvision.ops.roi_align(
            slices, boxes,
            output_size=(target_size, target_size),
            spatial_scale=1.0,
            aligned=True
        )
        return resized

    def process(self, slices, target_size=256, patch_aligned_target=None, return_box=False):
        """
        Apply cropped_256 preprocessing to a chunk of slices.

        Args:
            slices: Input tensor [B, C, H, W]
            target_size: Initial resize target (e.g., 256)
            patch_aligned_target: If set, does a second nearest-neighbor
                resize to this size to ensure divisibility by patch_size.
                E.g., 252 for patch_size=14 models (252 = 18*14).
            return_box: also return the chunk's ROI as ints (r0, r1, c0, c1).
        """
        body_mask = self.compute_body_mask(slices)
        rmin, rmax, cmin, cmax = self.get_global_bbox(body_mask)
        cropped = self.crop_square_roi(slices, rmin, rmax, cmin, cmax, target_size)
        normalized = self.normalize(cropped)

        # Patch-aligned resize for models with patch_size that doesn't divide target_size
        # (e.g., patch_size=14 doesn't divide 256; resize 256→252 via nearest)
        if patch_aligned_target is not None and patch_aligned_target != target_size:
            normalized = torch.nn.functional.interpolate(
                normalized,
                size=(patch_aligned_target, patch_aligned_target),
                mode='nearest',
            )

        if return_box:
            H, W = slices.shape[2], slices.shape[3]
            box = [int(v) for v in self.square_box(rmin, rmax, cmin, cmax, H, W)]
            return normalized, box
        return normalized


# ---------------------------------------------------------------------------
# Crop boxes without a GPU
# ---------------------------------------------------------------------------

def body_mask_np(hu):
    """Cropped256Preprocessor.compute_body_mask for a [B, H, W] HU array, on CPU.

    The 25 x 25 max-pools are run as two 1-D running maxima. For 0/1 inputs this is
    exact: max_pool2d pads with -inf, and zero padding gives the same maximum because
    every window contains its (in-image) center.
    """
    from scipy.ndimage import maximum_filter1d

    def pool(x):
        x = maximum_filter1d(x, 25, axis=1, mode="constant", cval=0)
        return maximum_filter1d(x, 25, axis=2, mode="constant", cval=0)

    eroded = 1 - pool((~(hu > -500)).astype(np.uint8))   # 1 - maxpool(1 - solid)
    return pool(eroded) > 0


def volume_crop_boxes(hu, chunk=CHUNK):
    """[D, 4] int32 (r0, r1, c0, c1): the roi_align box of every slice of a [D, H, W]
    HU volume, with the embedding loop's chunking (one box per `chunk` slices)."""
    pre = Cropped256Preprocessor()
    D, H, W = hu.shape
    boxes = np.zeros((D, 4), np.int32)
    for i in range(0, D, chunk):
        body = torch.from_numpy(body_mask_np(hu[i:i + chunk]))[:, None]
        rmin, rmax, cmin, cmax = pre.get_global_bbox(body)
        boxes[i:i + chunk] = [int(v) for v in pre.square_box(rmin, rmax, cmin, cmax, H, W)]
    return boxes


def patch_slice_indices(n_slices, step):
    """Slices that get patch tokens and patch labels: 0, step, 2*step, ..."""
    return np.arange(0, n_slices, step, dtype=np.int32)


# ---------------------------------------------------------------------------
# Labels on the token grid
# ---------------------------------------------------------------------------

def _roi_align_axis(lo, hi, n_in, n_out=ROI_SIZE):
    """[n_out, n_in] weights of torchvision.ops.roi_align along one axis for the box
    [lo, hi) (aligned=True, spatial_scale=1, sampling_ratio=-1), mirroring the
    kernel's float32 sample positions. roi_align is separable: its 2-D weights are
    the outer product of the row and column weights."""
    f = np.float32
    start = f(lo) - f(0.5)
    length = (f(hi) - f(0.5)) - start
    bin_size = length / f(n_out)
    grid = max(int(np.ceil(length / f(n_out))), 1)
    w = np.zeros((n_out, n_in), np.float64)
    for o in range(n_out):
        for i in range(grid):
            y = start + f(o) * bin_size + f(i + 0.5) * bin_size / f(grid)
            if y < -1.0 or y > n_in:
                continue
            y = max(y, f(0))
            y_low = int(y)
            if y_low >= n_in - 1:
                y_low = y_high = n_in - 1
                y = f(y_low)
            else:
                y_high = y_low + 1
            ly = y - f(y_low)
            w[o, y_low] += (f(1) - ly) / grid
            w[o, y_high] += ly / grid
    return w


def axis_weights(lo, hi, n_in, grid):
    """[grid, n_in]: weight of each input pixel (along one axis) in each token row
    (or column) of the encoder view for the box [lo, hi)."""
    final, patch = GRIDS[grid]
    w = _roi_align_axis(lo, hi, n_in)
    if final != ROI_SIZE:   # F.interpolate(mode='nearest'): src = min(floor(dst * in/out), in - 1)
        scale = np.float32(ROI_SIZE) / np.float32(final)
        src = np.minimum(np.floor(np.arange(final, dtype=np.float32) * scale), ROI_SIZE - 1)
        w = w[src.astype(np.int64)]
    return w.reshape(grid, patch, n_in).mean(axis=1)


def _support(w):
    """Row-wise nonzero columns of w as padded (index, weight) arrays."""
    nz = [np.flatnonzero(row) for row in w]
    width = max(len(n) for n in nz)
    idx = np.zeros((len(nz), width), np.int64)
    val = np.zeros((len(nz), width), np.float64)
    for g, n in enumerate(nz):
        idx[g, :len(n)] = n
        val[g, :len(n)] = w[g, n]
    return idx, val


class TokenPooler:
    """Label coverage per token of a G x G encoder view, for one box and image shape.

    Token t = i * G + j is row i, column j of the patch grid, the row-major order of
    ViT patch tokens. Weights of a token sum to 1, so values are area fractions of
    the token's footprint in the (resampled) view.
    """

    def __init__(self, box, shape, grid):
        r0, r1, c0, c1 = (int(v) for v in box)
        H, W = shape
        iy, wy = _support(axis_weights(r0, r1, H, grid))
        ix, wx = _support(axis_weights(c0, c1, W, grid))
        self.n_tokens = grid * grid
        src = iy[:, None, :, None] * W + ix[None, :, None, :]       # [G, G, Ly, Lx]
        self.src = src.reshape(-1)
        self.w = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(-1)
        self.tok = np.repeat(np.arange(self.n_tokens), src.shape[2] * src.shape[3])

    def classes(self, label2d, n_classes):
        """Integer label map (0 = background, 1..n_classes) -> [T, n_classes] coverage."""
        lab = label2d.reshape(-1)[self.src].astype(np.int64)
        out = np.bincount(self.tok * (n_classes + 1) + lab, weights=self.w,
                          minlength=self.n_tokens * (n_classes + 1))
        return out.reshape(self.n_tokens, n_classes + 1)[:, 1:]

    def binary(self, mask2d):
        """Boolean mask -> [T] coverage."""
        return np.bincount(self.tok, weights=self.w * mask2d.reshape(-1)[self.src],
                           minlength=self.n_tokens)
