"""Compact end-to-end watermark restoration network.

The student is intentionally independent of the large restoration models.  It
uses both the observed pixels and the inverse-composited pixels so it can
distinguish compression residue from genuine comic detail.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path
import json
import os

import cv2
import numpy as np
from scipy import ndimage

from .core import adaptive_lama_weight, large_scale_structure, template, right_template

TILE_H = 112
TILE_W = 256
_MODEL = None
_MODELS = {}
_FEATURES = {}
_GATES = {}


def _torch():
    try:
        import torch
        from torch import nn
        import torch.nn.functional as F
    except Exception as exc:
        raise RuntimeError("单模型模式需要安装 PyTorch：pip install 'jm-watermark-remover[lama]'") from exc
    return torch, nn, F


def _classes():
    torch, nn, F = _torch()

    class ResBlock(nn.Module):
        def __init__(self, c: int, d: int = 1, norm: str = "none"):
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 3, padding=d, dilation=d)
            self.c2 = nn.Conv2d(c, c, 3, padding=d, dilation=d)
            self.use_norm = norm == "group"
            if self.use_norm:
                self.n1 = nn.GroupNorm(4, c)
                self.n2 = nn.GroupNorm(4, c)

        def forward(self, x):
            if self.use_norm:
                z = self.c1(F.silu(self.n1(x)))
                z = self.c2(F.silu(self.n2(z)))
            else:
                z = self.c2(F.silu(self.c1(x)))
            return x + z * 0.2

    class SepBlock(nn.Module):
        def __init__(self, c: int, d: int = 1):
            super().__init__()
            self.dw1 = nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c)
            self.pw1 = nn.Conv2d(c, c, 1)
            self.dw2 = nn.Conv2d(c, c, 3, padding=d, dilation=d, groups=c)
            self.pw2 = nn.Conv2d(c, c, 1)

        def forward(self, x):
            z = self.pw1(F.silu(self.dw1(x)))
            z = self.pw2(F.silu(self.dw2(z)))
            return x + z * 0.2

    class StudentNet(nn.Module):
        def __init__(self, c: int = 48, n: int = 12, arch: str = "full", in_channels: int = 20, norm: str = "none", head: str = "residual"):
            super().__init__()
            self.arch = arch
            pattern = [1, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 1, 1]
            ds = (pattern * ((n + len(pattern) - 1) // len(pattern)))[:n]
            if arch.startswith("pix"):
                self.r = int(arch[3:] or "1")
                self.inp = nn.Conv2d(in_channels * self.r * self.r, c, 1)
            else:
                self.r = 1
                self.inp = nn.Conv2d(in_channels, c, 3, padding=1)
            block_type = SepBlock if arch == "sep" else ResBlock
            self.blocks = nn.ModuleList([block_type(c, ds[i]) if arch == "sep" else block_type(c, ds[i], norm) for i in range(n)])
            out_channels = (9 if head == "hybridatt" else 6 if head == "attenuate" else 3) * self.r * self.r
            self.out = nn.Conv2d(c, out_channels, 1 if arch.startswith("pix") else 3, padding=0 if arch.startswith("pix") else 1)

        def forward(self, x):
            if self.arch.startswith("pix"):
                z = self.inp(F.pixel_unshuffle(x, self.r))
            else:
                z = self.inp(x)
            for block in self.blocks:
                z = block(z)
            z = self.out(z)
            if self.arch.startswith("pix"):
                z = F.pixel_shuffle(z, self.r)
            return z


    return StudentNet


_STRUCT_CACHE: dict = {}
_STRUCT_CACHE_ORDER: list = []


def structure_features_tile(inverse_tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return structural feature channels and the exact-detail loss mask for a tile.

    These cheap, hand-crafted measurements expose the same periodic/line/contour
    evidence used by the hybrid teacher.  Providing them explicitly lets the
    compact student stay small instead of spending its limited receptive field
    rediscovering Fourier peaks and elongated structures.

    The same inverse tile is analyzed both for the model input and for the
    surface-correction structure gate, so results are memoized by content hash;
    cached entries are the identical arrays, making the reuse bit-exact.
    """
    key = (inverse_tile.shape, str(inverse_tile.dtype), hash(inverse_tile.tobytes()))
    cached = _STRUCT_CACHE.get(key)
    if cached is not None:
        return cached
    result = _structure_features_tile_impl(inverse_tile)
    _STRUCT_CACHE[key] = result
    _STRUCT_CACHE_ORDER.append(key)
    while len(_STRUCT_CACHE_ORDER) > 8:
        _STRUCT_CACHE.pop(_STRUCT_CACHE_ORDER.pop(0), None)
    return result


def _structure_features_tile_impl(inverse_tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = np.zeros((5, inverse_tile.shape[0], inverse_tile.shape[1]), np.float32)
    detail_out = np.zeros(inverse_tile.shape[:2], np.float32)
    roi = inverse_tile[-70:, :230].astype(np.float32)
    try:
        _weight, peaks, energy, spectral_detail, ridge_detail = adaptive_lama_weight(roi, return_details=True)
        large_detail = large_scale_structure(roi)
        detail = spectral_detail | ridge_detail | large_detail
        exact_detail = spectral_detail
        final_weight = 1.0 - detail.astype(np.float32)
        final_weight = np.clip(ndimage.gaussian_filter(final_weight, 0.25), 0.0, 1.0).astype(np.float32)
        roi_features = np.stack(
            [
                np.clip(peaks / 30.0, 0.0, 1.0),
                np.clip(energy / 30.0, 0.0, 1.0),
                ridge_detail.astype(np.float32),
                large_detail.astype(np.float32),
                final_weight,
            ]
        ).astype(np.float32)
        # Exact compressed targets are needed only where the teacher historically
        # had to sacrifice the inverse: spectrally coherent halftone/text microstructure.
        # Ridges and large contours are already preserved by the teacher through
        # inverse+CNN sources, so using exact noisy targets there makes distillation
        # unnecessarily conservative.
        detail_mask = np.clip(ndimage.gaussian_filter(exact_detail.astype(np.float32), 0.5), 0.0, 1.0).astype(np.float32)
        features[:, -70:, :230] = roi_features
        detail_out[-70:, :230] = detail_mask
    except Exception:
        pass
    return features, detail_out


def compression_noise_features_tile(inverse_tile: np.ndarray) -> np.ndarray:
    """Cheap local compression-noise evidence for the student.

    The network could in principle estimate these high-pass statistics itself,
    but making them explicit is important at this very small parameter budget:
    the correct residual is near zero for already-clean inverse pixels and much
    stronger for JPEG/WebP compressed inputs even when the watermark template is
    identical.
    """
    out = np.zeros((6, inverse_tile.shape[0], inverse_tile.shape[1]), np.float32)
    roi = inverse_tile[-70:, :230].astype(np.float32)
    try:
        lum = roi.mean(axis=2)
        hp_l = np.abs(lum - ndimage.gaussian_filter(lum, 0.8))
        noise_l = ndimage.gaussian_filter(hp_l, 1.0)
        chroma = roi - lum[..., None]
        hp_c = np.abs(chroma - ndimage.gaussian_filter(chroma, 0.8, axes=(0, 1)))
        noise_c = ndimage.gaussian_filter(hp_c.mean(axis=2), 1.0)
        # Watermark noise appears only inside the alpha footprint, while genuine
        # film/print grain continues into the watermark-free margins.  Expose both
        # the margin level and the local excess explicitly: small networks are poor
        # at discovering this division/calibration problem from raw pixels alone.
        margin = np.zeros_like(lum, dtype=bool)
        margin[:18, :] = True
        margin[:, 205:] = True
        margin_noise = float(np.percentile(noise_l[margin], 60)) if np.any(margin) else 0.0
        excess = noise_l / (margin_noise + 0.5)
        gx = ndimage.sobel(lum, axis=1)
        gy = ndimage.sobel(lum, axis=0)
        grad = np.sqrt(gx * gx + gy * gy)
        flat = grad <= np.percentile(grad, 55)
        flat_p90 = float(np.percentile(hp_l[flat], 90)) if np.any(flat) else 0.0
        alpha_core = np.zeros_like(lum, dtype=bool)
        th, tw = template().shape
        alpha_core[-th:, :tw] = template().alpha > 0.02
        inner_noise = float(np.percentile(noise_l[alpha_core], 60)) if np.any(alpha_core) else 0.0
        residue_ratio = inner_noise / (margin_noise + 0.5)
        roi_features = np.stack(
            [
                np.sqrt(np.clip(noise_l / 4.0, 0.0, 1.0)),
                np.sqrt(np.clip(noise_c / 2.0, 0.0, 1.0)),
                np.full_like(lum, np.sqrt(np.clip(flat_p90 / 3.0, 0.0, 1.0)), dtype=np.float32),
                np.full_like(lum, np.sqrt(np.clip(margin_noise / 4.0, 0.0, 1.0)), dtype=np.float32),
                np.sqrt(np.clip(excess / 3.0, 0.0, 1.0)),
                np.full_like(lum, np.sqrt(np.clip(residue_ratio / 3.0, 0.0, 1.0)), dtype=np.float32),
            ]
        ).astype(np.float32)
        out[:, -70:, :230] = roi_features
    except Exception:
        pass
    return out


def inverse_watermark_noise_ratio(tile: np.ndarray, variant: str = "left") -> float:
    """Estimate excess watermark-core noise relative to nearby watermark-free margins."""
    try:
        roi = tile[-70:, :230 if variant == "left" else 246].astype(np.float32)
        lum = roi.mean(axis=2)
        hp = np.abs(lum - ndimage.gaussian_filter(lum, 0.8))
        noise = ndimage.gaussian_filter(hp, 1.0)
        margin = np.zeros_like(lum, dtype=bool)
        margin[:18, :] = True
        t = template() if variant == "left" else right_template()
        alpha = np.zeros_like(lum, dtype=bool)
        th, tw = t.shape
        alpha[-th:, :tw] = t.alpha > 0.02
        if variant == "left":
            margin[:, 205:] = True
        if not np.any(margin) or not np.any(alpha):
            return 0.0
        margin_noise = float(np.percentile(noise[margin], 60))
        inner_noise = float(np.percentile(noise[alpha], 60))
        return inner_noise / (margin_noise + 0.5)
    except Exception:
        return 1.0


def _surface_alpha(shape: tuple[int, int], variant: str = "left") -> np.ndarray:
    ph, pw = shape
    if variant == "right":
        from .core import right_template

        t = right_template()
    else:
        t = template()
    th, tw = t.shape
    ah, aw = min(th, ph), min(tw, pw)
    alpha = np.zeros((ph, pw), np.float32)
    alpha[-ah:, :aw] = t.alpha[-ah:, :aw]
    return alpha


def _fit_polynomial_surface(img: np.ndarray, alpha: np.ndarray, degree: int = 2, iterations: int = 3) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    xn = xx / max(float(w), 1.0) * 2.0 - 1.0
    yn = yy / max(float(h), 1.0) * 2.0 - 1.0
    terms = [np.ones_like(xn), xn, yn]
    if degree >= 2:
        terms += [xn * xn, xn * yn, yn * yn]
    if degree >= 3:
        terms += [xn**3, xn * xn * yn, xn * yn * yn, yn**3]
    design = np.stack([term.ravel() for term in terms], axis=1)
    outside = (alpha < 0.01).astype(np.float32)
    base_weight = np.maximum((1.0 - np.clip(alpha, 0.0, 1.0)) ** 5, outside * 0.95)
    fitted = np.zeros_like(img, dtype=np.float32)
    residual = np.zeros((h, w), np.float32)
    for channel in range(3):
        values = img[:, :, channel].astype(np.float32)
        weights = np.sqrt(base_weight.ravel()) + 1e-6
        coef = np.zeros(design.shape[1], np.float32)
        fit = np.zeros((h, w), np.float32)
        for _ in range(max(1, int(iterations))):
            weighted_a = design * weights[:, None]
            weighted_v = values.ravel() * weights
            coef = np.linalg.lstsq(weighted_a, weighted_v, rcond=None)[0]
            fit = (design @ coef).reshape(h, w)
            err = np.abs(values - fit)
            if np.any(outside > 0):
                scale = max(1.0, float(np.percentile(err[outside > 0], 70)) * 1.8)
            else:
                scale = 1.0
            robust = 1.0 / (1.0 + (err / scale) ** 2)
            weights = np.sqrt((base_weight * robust).ravel()) + 1e-6
        fitted[:, :, channel] = fit
        residual = np.maximum(residual, np.abs(values - fit))
    return fitted, residual


def _masked_mean(values: np.ndarray, valid: np.ndarray, kernel_size: int) -> np.ndarray:
    valid32 = valid.astype(np.float32)
    numerator = cv2.boxFilter(values * valid32, -1, (kernel_size, kernel_size))
    denominator = cv2.boxFilter(valid32, -1, (kernel_size, kernel_size))
    return numerator / np.maximum(denominator, 1e-3)


def _diffuse_fill(img: np.ndarray, mask: np.ndarray, scale: int = 2, iterations: int = 300, edge_k: float = 8.0, data_weight: np.ndarray | float = 0.0) -> np.ndarray:
    """Fill or regularize a smooth low-frequency surface by edge-aware diffusion."""
    h, w = img.shape[:2]
    scale = max(1, int(scale))
    sw, sh = max(2, w // scale), max(2, h // scale)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    small_mask = cv2.resize(mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.25
    if not np.any(small_mask) or not np.any(~small_mask):
        return img.astype(np.float32).copy()

    guide = cv2.GaussianBlur(small.mean(axis=2), (0, 0), 0.5)
    grad_x = cv2.Sobel(guide, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    grad_y = cv2.Sobel(guide, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    grad = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    conductance = np.exp(-((grad / max(float(edge_k), 1e-3)) ** 2)).astype(np.float32) + 1e-3

    def neighbor(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
        padding = ((1, 1), (1, 1)) if arr.ndim == 2 else ((1, 1), (1, 1), (0, 0))
        padded = np.pad(arr, padding, mode="edge")
        yy, xx = 1 + dy, 1 + dx
        return padded[yy : yy + sh, xx : xx + sw]

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    weights = []
    weight_sum = np.zeros_like(conductance)
    for dy, dx in directions:
        near = neighbor(conductance, dy, dx)
        weight = (conductance + near) * 0.5
        weights.append((dy, dx, weight))
        weight_sum += weight

    if isinstance(data_weight, np.ndarray):
        small_data_weight = cv2.resize(data_weight.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small_data_weight = np.full((sh, sw), float(data_weight), np.float32)
    small_data_weight = np.clip(small_data_weight, 0.0, 1.0)

    original = small.copy()
    if os.environ.get("JM_SURFACE_MEDIAN_ANCHOR", "1") != "0":
        # The data-fidelity anchor exists to preserve each region's own color,
        # not its noise.  Anchoring to the raw pixels re-introduces the very
        # compression noise the diffusion is meant to remove; a 3x3 median keeps
        # flat-region colors and true edges while discarding zero-mean noise.
        for channel in range(3):
            original[:, :, channel] = cv2.medianBlur(small[:, :, channel], 3)
    # The diffusion iteration is a Jacobi solver for a linear system whose fixed
    # point is the harmonic-interpolated surface.  300 iterations converge to it
    # within 1e-4 (far below uint8 quantization), so solve the sparse system
    # directly instead: same result, much faster.  `iterations` is retained in
    # the signature for backward compatibility.
    del iterations
    from scipy import sparse as _sparse
    from scipy.sparse.linalg import splu as _splu

    wsum_safe = np.maximum(weight_sum, 1e-8)
    yy, xx = np.mgrid[0:sh, 0:sw]
    yf = yy.ravel()
    xf = xx.ravel()
    pf = yf * sw + xf
    maskflat = small_mask.ravel()
    midx = np.flatnonzero(maskflat)
    n_masked = int(midx.shape[0])
    pos = np.full(sh * sw, -1, np.int64)
    pos[midx] = np.arange(n_masked)

    rows = []
    cols = []
    vals = []
    bconst = np.zeros((n_masked, 3), np.float32)

    dm = small_data_weight.reshape(-1)[midx].astype(np.float64)
    rows.extend(range(n_masked))
    cols.extend(range(n_masked))
    vals.extend([1.0] * n_masked)
    for dy, dx, weight in weights:
        ny = np.clip(yf + dy, 0, sh - 1)
        nx = np.clip(xf + dx, 0, sw - 1)
        q = ny * sw + nx
        wf = (weight.ravel() / wsum_safe.ravel()).astype(np.float64)
        coeffm = wf[midx] * (1.0 - dm)
        qm = q[midx]
        pm = pf[midx]
        is_self = qm == pm
        qpos = pos[qm]
        is_masked = qpos >= 0
        # masked neighbor (excluding self): off-diagonal entry
        off = is_masked & ~is_self
        idx_off = np.flatnonzero(off)
        rows.extend(idx_off)
        cols.extend(qpos[off])
        vals.extend(-coeffm[off])
        # self neighbor (edge replication at the border): diagonal contribution
        idx_self = np.flatnonzero(is_self)
        rows.extend(idx_self)
        cols.extend(idx_self)
        vals.extend(-coeffm[is_self])
        # unmasked neighbor: fixed boundary value becomes a constant term
        un = ~is_masked & ~is_self
        idx_un = np.flatnonzero(un)
        if idx_un.size:
            flat_small = small.reshape(-1, 3)
            bconst[idx_un] += (coeffm[un])[:, None] * flat_small[qm[un]]
    om = original.reshape(-1, 3)[midx]
    bconst += dm[:, None] * om

    amat = _sparse.csr_matrix((vals, (rows, cols)), shape=(n_masked, n_masked))
    solved = _splu(amat.tocsc()).solve(bconst)
    values = small.copy()
    values.reshape(-1, 3)[midx] = solved.astype(np.float32)

    out = np.zeros_like(img, dtype=np.float32)
    post_smooth = max(0.0, float(os.environ.get("JM_SURFACE_FILL_SMOOTH", "0")))
    for channel in range(3):
        filled = cv2.resize(values[:, :, channel], (w, h), interpolation=cv2.INTER_CUBIC)
        if post_smooth:
            filled = ndimage.gaussian_filter(filled, post_smooth)
        out[:, :, channel] = filled
    return out


def smooth_surface_correction(inverse: np.ndarray, restored: np.ndarray, variant: str = "left") -> np.ndarray:
    """Remove watermark-shaped low-frequency residue only from provably smooth areas.

    Flat saturated colors are the hardest case for a compact neural corrector:
    compression clipping creates a colored low-frequency ghost that is not well
    represented as independent pixel noise.  Membrane diffusion reconstructs the
    smooth surface there, while fit-error, edge and structure gates protect
    complex art.
    """
    if os.environ.get("JM_STUDENT_SURFACE", "1") == "0":
        return restored
    h, w = restored.shape[:2]
    ph, pw = min(80, h), min(240, w)
    if ph < 24 or pw < 80:
        return restored
    inverse = inverse.astype(np.float32)
    out = restored.astype(np.float32).copy()
    probe = inverse[h - ph : h, :pw]
    patch = out[h - ph : h, :pw]
    alpha = _surface_alpha((ph, pw), variant)
    outside = alpha < 0.01
    if int(np.count_nonzero(outside)) < 100:
        return restored

    probe_fit, _ = _fit_polynomial_surface(probe, alpha)
    low_residual = np.zeros((ph, pw), np.float32)
    for channel in range(3):
        low_residual = np.maximum(
            low_residual,
            np.abs(
                ndimage.gaussian_filter(probe[:, :, channel], 2.0)
                - ndimage.gaussian_filter(probe_fit[:, :, channel], 2.0)
            ),
        )
    fit_error = float(np.percentile(low_residual[outside], 85))
    center = float(os.environ.get("JM_SURFACE_ERR_CENTER", "20"))
    width = max(0.1, float(os.environ.get("JM_SURFACE_ERR_WIDTH", "4")))
    global_confidence = np.clip((center - fit_error) / width, 0.0, 1.0)
    strength = float(os.environ.get("JM_SURFACE_STRENGTH", "1"))
    # Smoothness alone is not enough: a clean uncompressed inverse is often
    # smooth too, but then there is no compression residue to remove.  Compare
    # watermark-core noise with nearby watermark-free margins and use it as a
    # necessity gate.  This keeps ideal/uncompressed inputs essentially intact
    # while leaving the real WebP/JPEG chains at full strength.
    residue_ratio = inverse_watermark_noise_ratio(probe)
    residue_center = float(os.environ.get("JM_SURFACE_RESIDUE_CENTER", "0.75"))
    residue_width = max(0.05, float(os.environ.get("JM_SURFACE_RESIDUE_WIDTH", "0.5")))
    residue_confidence = float(np.clip((residue_ratio - residue_center) / residue_width, 0.0, 1.0))
    strength *= residue_confidence
    if strength <= 0:
        return restored

    support_sigma = float(os.environ.get("JM_SURFACE_SUPPORT_SIGMA", "1.0"))
    halo_sigma = float(os.environ.get("JM_SURFACE_HALO_SIGMA", "2.0"))
    halo_gain = float(os.environ.get("JM_SURFACE_HALO_GAIN", "0.75"))
    support = np.clip(ndimage.gaussian_filter((alpha > 0.015).astype(np.float32), support_sigma), 0.0, 1.0)
    halo = np.clip(ndimage.gaussian_filter((alpha > 0.002).astype(np.float32), halo_sigma), 0.0, 1.0) * halo_gain
    support = np.maximum(support, halo)
    structure_weight = np.ones((ph, pw), np.float32)
    if os.environ.get("JM_SURFACE_STRUCTURE_GATE", "1") != "0":
        # Analyze the whole surface patch rather than only the canonical 70 px
        # watermark ROI.  The canonical feature map is zero above that ROI;
        # treating those zeros as genuine detail creates a sharp horizontal
        # confidence boundary and a visible seam roughly one kernel-width later.
        th, tw = min(TILE_H, h), min(TILE_W, w)
        tile = np.rint(restored[h - th : h, :tw]).clip(0, 255).astype(np.uint8)
        structural, _detail = structure_features_tile(tile)
        sub = structural[4, -70:, :230]
        structure_weight = np.empty((ph, pw), np.float32)
        y0 = max(0, ph - 70)
        x1 = min(pw, 230)
        structure_weight[y0:, :x1] = sub[-(ph - y0) :, :x1]
        if y0:
            structure_weight[:y0, :x1] = structure_weight[y0 : y0 + 1, :x1]
        if x1 < pw:
            structure_weight[:, x1:] = structure_weight[:, x1 - 1 : x1]

    valid_context = (alpha < 0.01).astype(np.float32)
    structure_context = _masked_mean(structure_weight, valid_context, 31)
    map_smooth = max(0.0, float(os.environ.get("JM_SURFACE_MAP_SMOOTH", "1.5")))
    if map_smooth:
        structure_context = ndimage.gaussian_filter(structure_context, map_smooth)

    luminance = patch.mean(axis=2)
    grad_x = np.abs(cv2.Sobel(luminance, cv2.CV_32F, 1, 0)) * 0.125
    grad_y = np.abs(cv2.Sobel(luminance, cv2.CV_32F, 0, 1)) * 0.125
    gradient = (grad_x + grad_y) * valid_context
    edge_radius = max(1, int(os.environ.get("JM_SURFACE_EDGE_RADIUS", "7")))
    edge_risk = cv2.dilate(gradient, np.ones((edge_radius, edge_radius), np.uint8))
    edge_center = float(os.environ.get("JM_SURFACE_EDGE_CENTER", "18"))
    edge_width = max(0.1, float(os.environ.get("JM_SURFACE_EDGE_WIDTH", "10")))
    edge_confidence = np.clip((edge_center - edge_risk) / edge_width, 0.0, 1.0)
    noise = np.abs(luminance - ndimage.gaussian_filter(luminance, 1.2))
    noise_context = _masked_mean(noise, valid_context, 21)
    noise_center = float(os.environ.get("JM_SURFACE_NOISE_CENTER", "6"))
    noise_width = max(0.1, float(os.environ.get("JM_SURFACE_NOISE_WIDTH", "4")))
    noise_confidence = np.clip((noise_center - noise_context) / noise_width, 0.0, 1.0)
    base_confidence = edge_confidence * noise_confidence
    warm = np.maximum(
        patch[:, :, 0] - patch[:, :, 1:].max(axis=2),
        np.minimum(patch[:, :, 0], patch[:, :, 1]) - patch[:, :, 2],
    )
    warm_center = float(os.environ.get("JM_SURFACE_WARM_CENTER", "80"))
    warm_width = max(0.1, float(os.environ.get("JM_SURFACE_WARM_WIDTH", "50")))
    warm_confidence = np.clip((warm - warm_center) / warm_width, 0.0, 1.0)
    smooth_confidence = base_confidence * np.sqrt(np.clip(structure_context, 0.0, 1.0))
    if os.environ.get("JM_SURFACE_SMOOTH", "1") == "0":
        smooth_confidence = np.zeros_like(smooth_confidence)
    warm_confidence = base_confidence * warm_confidence
    if os.environ.get("JM_SURFACE_WARM", "1") == "0":
        warm_confidence = np.zeros_like(warm_confidence)
    local_confidence = np.maximum(smooth_confidence, warm_confidence)
    confidence_map = np.maximum(global_confidence, local_confidence)
    if map_smooth:
        confidence_map = ndimage.gaussian_filter(confidence_map, map_smooth)
    if float(np.max(confidence_map)) <= 0:
        return restored

    mask_threshold = float(os.environ.get("JM_SURFACE_MASK_THRESHOLD", "0.01"))
    narrow_fill_mask = (alpha > mask_threshold).astype(np.uint8)
    narrow_fill_mask = cv2.dilate(narrow_fill_mask, np.ones((3, 3), np.uint8), iterations=int(os.environ.get("JM_SURFACE_MASK_DILATE", "2"))) > 0
    fill_mask = narrow_fill_mask.copy()
    broad_gain = float(os.environ.get("JM_SURFACE_BROAD_GAIN", "1"))
    roi_window = None
    broad_components = None
    broad_labels = None
    if broad_gain > 0:
        # Narrow letter-hole filling removes the watermark-shaped component but
        # leaves the surrounding flat-field compression noise untouched, which
        # reads as clouds and seams at high zoom.  In provably smooth areas,
        # reconstruct the whole lower-left surface instead; the top/right margin
        # remains unmasked as boundary context even when the ROI is uniform.
        roi_window = np.zeros((ph, pw), np.float32)
        ry = max(0, ph - 70)
        rx = min(pw, 230)
        roi_window[ry:, :rx] = 1.0
        roi_window = np.clip(ndimage.gaussian_filter(roi_window, 2.0), 0.0, 1.0)
        broad_mask = (confidence_map > float(os.environ.get("JM_SURFACE_BROAD_MASK_CONF", "0.35"))) & (roi_window > 0.35)
        close_radius = int(os.environ.get("JM_SURFACE_BROAD_CLOSE", "3"))
        if close_radius > 1 and np.any(broad_mask):
            kernel = np.ones((close_radius, close_radius), np.uint8)
            broad_mask = cv2.morphologyEx(broad_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
            broad_mask &= roi_window > 0.2
        if np.any(broad_mask):
            count, labels = cv2.connectedComponents(broad_mask.astype(np.uint8), connectivity=8)
            broad_components = count - 1
            broad_labels = labels
            fill_mask = fill_mask | broad_mask

    def diffuse(mask):
        # Broad regions are noisy observations of a real surface, not unknown
        # inpainting holes.  Keep a small data-fidelity term there so diffusion
        # cannot average two independent flat colors across a real edge; the
        # narrow watermark core remains pure inpainting because its pixels are
        # contaminated by the watermark residue itself.
        data_weight = np.zeros((ph, pw), np.float32)
        broad_extra = mask & ~narrow_fill_mask
        data_weight[broad_extra] = float(os.environ.get("JM_SURFACE_BROAD_DATA_WEIGHT", "0.18"))
        return _diffuse_fill(
            patch,
            mask,
            scale=int(os.environ.get("JM_SURFACE_DIFFUSE_SCALE", "2")),
            iterations=int(os.environ.get("JM_SURFACE_DIFFUSE_ITERS", "300")),
            edge_k=float(os.environ.get("JM_SURFACE_EDGE_K", "8")),
            data_weight=data_weight,
        )

    detail_sigma = max(0.5, float(os.environ.get("JM_SURFACE_DETAIL_SIGMA", "2.0")))
    highpass = np.zeros_like(patch)
    for channel in range(3):
        low = ndimage.gaussian_filter(patch[:, :, channel], detail_sigma)
        highpass[:, :, channel] = patch[:, :, channel] - low
    hp_floor = float(os.environ.get("JM_SURFACE_HP_FLOOR", "0.0"))
    detail_gain = np.maximum(1.0 - structure_context, np.full_like(structure_context, hp_floor))

    correction_center = float(os.environ.get("JM_SURFACE_CORRECTION_CENTER", "28"))
    correction_width = max(0.1, float(os.environ.get("JM_SURFACE_CORRECTION_WIDTH", "14")))

    def compose(fitted):
        corrected_candidate = fitted + highpass * detail_gain[..., None]
        magnitude = np.abs(corrected_candidate - patch).max(axis=2)
        confidence = np.clip((correction_center - magnitude) / correction_width, 0.0, 1.0)
        return corrected_candidate, magnitude, confidence

    fitted = diffuse(fill_mask)
    corrected, correction_magnitude, correction_confidence = compose(fitted)
    broad_score_map = np.zeros((ph, pw), np.float32)
    broad_active_mask = np.zeros((ph, pw), bool)
    if broad_gain > 0 and roi_window is not None and broad_labels is not None:
        # Broad correction must be all-or-nothing within each connected smooth
        # surface.  A global pass/fail test is too conservative for normal comic
        # panels (one real edge otherwise disables every independent flat region),
        # while pixel-wise activation produces stripes.  Evaluate each connected
        # component, discard only unreliable ones, then recompute diffusion with
        # just the reliable regions so a bad region cannot contaminate good ones.
        mag_center = float(os.environ.get("JM_SURFACE_BROAD_MAG_CENTER", "6.0"))
        mag_width = max(0.1, float(os.environ.get("JM_SURFACE_BROAD_MAG_WIDTH", "3.0")))
        min_score = float(os.environ.get("JM_SURFACE_BROAD_MIN_SCORE", "0.25"))
        min_area = int(os.environ.get("JM_SURFACE_BROAD_COMPONENT_MIN_AREA", "350"))
        for label in range(1, broad_components + 1):
            component = (broad_labels == label) & broad_mask
            if int(np.count_nonzero(component)) < min_area:
                continue
            gate_weights = roi_window * confidence_map * component
            weight_sum = float(gate_weights.sum())
            if weight_sum <= 1e-6:
                continue
            broad_magnitude = float((correction_magnitude * gate_weights).sum() / weight_sum)
            component_score = float(np.clip((mag_center - broad_magnitude) / mag_width, 0.0, 1.0))
            if component_score >= min_score:
                broad_active_mask |= component
                broad_score_map[component] = component_score
        if np.any(broad_active_mask):
            active_fill = narrow_fill_mask | broad_active_mask
            if not np.array_equal(active_fill, fill_mask):
                fill_mask = active_fill
                fitted = diffuse(fill_mask)
                corrected, correction_magnitude, correction_confidence = compose(fitted)
        else:
            fill_mask = narrow_fill_mask
            fitted = diffuse(fill_mask)
            corrected, correction_magnitude, correction_confidence = compose(fitted)
    projection_gain = float(os.environ.get("JM_SURFACE_TEMPLATE_PROJ", "1"))
    if projection_gain > 0 and np.any(broad_active_mask) and broad_labels is not None:
        # Even data-fitted diffusion deliberately keeps part of the observed
        # surface.  Remove only the alpha-shaped component of the remaining
        # discrepancy, independently for each coherent surface component.  This
        # attacks the visible watermark ghost without the global whitening/
        # darkening artifacts of an unconstrained template subtraction.
        projected = corrected.copy()
        alpha2 = alpha * alpha
        for label in range(1, broad_components + 1):
            component = (broad_labels == label) & broad_active_mask & (alpha > 0.004)
            if int(np.count_nonzero(component)) < 80:
                continue
            weights = alpha2 * component
            denominator = float(weights.sum())
            if denominator <= 1e-6:
                continue
            for channel in range(3):
                discrepancy = corrected[:, :, channel] - fitted[:, :, channel]
                coefficient = float((discrepancy * weights).sum() / denominator)
                coefficient = float(np.clip(coefficient, -12.0, 12.0))
                projected[:, :, channel] -= projection_gain * coefficient * alpha * component
        corrected = projected
        correction_magnitude = np.abs(corrected - patch).max(axis=2)
        correction_confidence = np.clip((correction_center - correction_magnitude) / correction_width, 0.0, 1.0)
    blend2d = support * confidence_map * correction_confidence * strength
    if np.any(broad_score_map) and roi_window is not None:
        broad_blend = roi_window * confidence_map * broad_score_map * strength * broad_gain
        blend2d = np.maximum(blend2d, broad_blend)
    blend = np.clip(blend2d, 0.0, 1.0)[..., None]
    debug_path = os.environ.get("JM_SURFACE_DEBUG", "")
    if debug_path:
        np.savez_compressed(
            debug_path,
            confidence=confidence_map.astype(np.float16),
            residue_ratio=np.array(residue_ratio, dtype=np.float32),
            residue_confidence=np.array(residue_confidence, dtype=np.float32),
            structure=structure_weight.astype(np.float16),
            structure_context=structure_context.astype(np.float16),
            fill_mask=fill_mask.astype(np.uint8),
            broad_active=broad_active_mask.astype(np.uint8),
            broad_score=broad_score_map.astype(np.float16),
            correction_confidence=correction_confidence.astype(np.float16),
            blend=blend[:, :, 0].astype(np.float16),
            patch=patch.astype(np.float16),
            corrected=corrected.astype(np.float16),
        )
    out[h - ph : h, :pw] = patch * (1.0 - blend) + corrected * blend
    return out


def student_model_path() -> Path:
    return Path(str(resources.files("jm_watermark_remover.data") / "student.onnx"))


_FEATURE_ARRAYS = {}
_ONNX_MODELS = {}


def _feature_arrays(tile_h: int = TILE_H, tile_w: int = TILE_W, variant: str = "left"):
    key = (int(tile_h), int(tile_w), variant)
    if key in _FEATURE_ARRAYS:
        return _FEATURE_ARRAYS[key]
    if variant == "right":
        from .core import right_template

        t = right_template()
    else:
        t = template()
    th, tw = t.shape
    feat = np.zeros((5, 112, 256), np.float32)
    feat[0, -th:, :tw] = t.alpha
    alpha = np.zeros((112, 256), np.float32)
    alpha[-th:, :tw] = t.alpha
    gx = ndimage.sobel(alpha, axis=1)
    gy = ndimage.sobel(alpha, axis=0)
    feat[1] = np.sqrt(gx * gx + gy * gy)
    support = (t.alpha > 0.002).astype(np.uint8)
    support = cv2.dilate(support, np.ones((3, 3), np.uint8), iterations=8).astype(np.float32)
    supfull = np.zeros((112, 256), np.float32)
    supfull[-th:, :tw] = support
    feat[2] = supfull
    ys = np.linspace(-1, 1, 112, dtype=np.float32)
    xs = np.linspace(-1, 1, 256, dtype=np.float32)
    feat[3] = ys[:, None]
    feat[4] = xs[None, :]
    feat = feat[:, -tile_h:, :tile_w]
    gatefull = np.zeros((112, 256), np.float32)
    gatefull[-th:, :tw] = support
    gate = np.clip(ndimage.gaussian_filter(gatefull, 0.8), 0, 1)[-tile_h:, :tile_w]
    _FEATURE_ARRAYS[key] = (feat, gate)
    return feat, gate


def _feature_tensors(torch, tile_h: int = TILE_H, tile_w: int = TILE_W, variant: str = "left"):
    key = (int(tile_h), int(tile_w), variant)
    if key in _FEATURES:
        return _FEATURES[key], _GATES[key]
    feat, gate = _feature_arrays(tile_h, tile_w, variant)
    feat_t = torch.from_numpy(feat[None]).float()
    gate_t = torch.from_numpy(gate[None, None]).float()
    _FEATURES[key] = feat_t
    _GATES[key] = gate_t
    return feat_t, gate_t


def load_student_model(path: str | Path | None = None):
    global _MODEL
    torch, _, _ = _torch()
    model_path = Path(path) if path is not None else student_model_path()
    cache_key = str(model_path)
    if path is None and _MODEL is not None:
        return _MODEL
    if cache_key in _MODELS:
        return _MODELS[cache_key]
    if not model_path.exists():
        raise FileNotFoundError(f"单模型文件不存在：{model_path}")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})
    StudentNet = _classes()
    model = StudentNet(cfg.get("channels", 48), cfg.get("blocks", 12), cfg.get("arch", "full"), cfg.get("in_channels", 20), cfg.get("norm", "none"), cfg.get("head", "residual"))
    model._jm_config = cfg
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _MODELS[cache_key] = model
    if path is None:
        _MODEL = model
    return model


def _prepare_input(observed: np.ndarray, recovered: np.ndarray, cfg: dict, variant: str = "left"):
    tile_cfg = cfg.get("tile", [TILE_H, TILE_W])
    tile_h, tile_w = int(tile_cfg[0]), int(tile_cfg[1])
    feat, _gate = _feature_arrays(tile_h, tile_w, variant)
    h, _w = recovered.shape[:2]
    crop_h = min(int(tile_h), h)
    crop_w = min(int(tile_w), int(recovered.shape[1]))
    crop = np.rint(recovered[h - crop_h : h, :crop_w]).clip(0, 255).astype(np.uint8)
    obcrop = np.rint(observed[h - crop_h : h, :crop_w]).clip(0, 255).astype(np.uint8)
    sh, sw = crop.shape[:2]
    pad_top = max(0, tile_h - sh)
    pad_right = max(0, tile_w - sw)
    if pad_top or pad_right:
        crop = cv2.copyMakeBorder(crop, pad_top, 0, 0, pad_right, cv2.BORDER_REFLECT)
        obcrop = cv2.copyMakeBorder(obcrop, pad_top, 0, 0, pad_right, cv2.BORDER_REFLECT)
    surface_input = bool(cfg.get("surface_input", False))
    surf = None
    if surface_input:
        surface_flag = os.environ.get("JM_STUDENT_SURFACE")
        os.environ["JM_STUDENT_SURFACE"] = "1"
        try:
            surf = smooth_surface_correction(crop.astype(np.float32), crop.astype(np.float32))
        finally:
            if surface_flag is None:
                os.environ.pop("JM_STUDENT_SURFACE", None)
            else:
                os.environ["JM_STUDENT_SURFACE"] = surface_flag
        surf = np.rint(surf).clip(0, 255).astype(np.uint8).astype(np.float32).transpose(2, 0, 1) / 255.0
    structural, _detail = structure_features_tile(crop)
    base_channels = 18 if surface_input else 15
    expected_struct_channels = int(cfg.get("in_channels", 20)) - base_channels
    if structural.shape[0] < expected_struct_channels:
        noise_features = compression_noise_features_tile(crop)
        needed = expected_struct_channels - structural.shape[0]
        structural = np.concatenate([structural, noise_features[:needed]], axis=0)
    ob = obcrop.astype(np.float32).transpose(2, 0, 1) / 255.0
    x = crop.astype(np.float32).transpose(2, 0, 1) / 255.0
    yy = np.arange(tile_h, dtype=np.float32)[:, None]
    phase = float(h % 16)
    ph = np.zeros((4, tile_h, tile_w), np.float32)
    ph[0] = np.sin(2 * np.pi * (yy + phase) / 8)
    ph[1] = np.cos(2 * np.pi * (yy + phase) / 8)
    ph[2] = np.sin(2 * np.pi * (yy + phase) / 16)
    ph[3] = np.cos(2 * np.pi * (yy + phase) / 16)
    parts = [ob, x, feat, structural.astype(np.float32), ph]
    if surf is not None:
        parts.append(surf)
    inp = np.concatenate(parts, axis=0)[None].astype(np.float32)
    return inp, (h, sh, sw, pad_top)


def _insert_prediction(recovered: np.ndarray, pred: np.ndarray, meta) -> np.ndarray:
    h, sh, sw, pad_top = meta
    pcrop = pred[0].transpose(1, 2, 0) * 255.0
    pcrop = pcrop[pad_top : pad_top + sh, :sw]
    out = recovered.astype(np.float32).copy()
    out[h - sh : h, :sw] = pcrop
    return out


def load_onnx_student_model(path: str | Path):
    model_path = Path(path)
    cache_key = str(model_path)
    if cache_key in _ONNX_MODELS:
        return _ONNX_MODELS[cache_key]
    if not model_path.exists():
        raise FileNotFoundError(f"单模型 ONNX 文件不存在：{model_path}")
    try:
        import onnxruntime as ort
    except Exception as exc:
        raise RuntimeError("ONNX 单模型模式需要安装 onnxruntime") from exc
    cfg = json.load(open(str(model_path) + ".json"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("JM_ONNX_THREADS", "2"))
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    _ONNX_MODELS[cache_key] = (session, cfg)
    return session, cfg


def _attenuate_right(recovered: np.ndarray, corrected: np.ndarray, inp: np.ndarray, cfg) -> np.ndarray:
    """Compression-aware gate for right-watermark inputs.

    The watermark noise ratio cannot separate lossless from compressed inputs
    when the content near the corner is itself noisy (halftone/texture), but
    the compression-strength input channel can: lossless reads ~0.10 at p80,
    real compressed inputs 0.27+.
    """
    nstruct = int(cfg.get("in_channels", 29)) - 18
    comp = inp[0, 11:11 + nstruct][5]
    p80 = float(np.percentile(comp, 80))
    w = min(max((p80 - 0.15) / 0.15, 0.0), 1.0)
    if w <= 0.0:
        return recovered.astype(np.float32).copy()
    if w >= 1.0:
        return corrected
    return recovered.astype(np.float32) * (1.0 - w) + corrected.astype(np.float32) * w


def _attenuate_lossless(recovered: np.ndarray, corrected: np.ndarray, noise_ratio: float) -> np.ndarray:
    """Fade the correction out for near-lossless inputs.

    Without compression noise the alpha inversion is already mathematically
    exact, so any learned correction can only inject error.  The noise ratio
    is ~0.6 median for lossless inputs and ~2-3+ for compressed ones; ramp
    the correction in between 0.8 and 1.6.
    """
    if noise_ratio >= 1.6:
        return corrected
    w = min(max((noise_ratio - 0.8) / 0.8, 0.0), 1.0)
    if w <= 0.0:
        return recovered.astype(np.float32).copy()
    return recovered.astype(np.float32) * (1.0 - w) + corrected.astype(np.float32) * w


def student_right_model_path() -> Path:
    from importlib import resources

    return Path(str(resources.files("jm_watermark_remover.data") / "student_right.onnx"))


def correct_with_student(observed: np.ndarray, recovered: np.ndarray, model_path: str | Path | None = None, variant: str = "left") -> np.ndarray:
    """Restore the bottom-left tile with the compact end-to-end network."""
    skip_ratio = float(os.environ.get("JM_STUDENT_SKIP_RATIO", "0"))
    probe = recovered[-min(112, recovered.shape[0]) :, : min(256, recovered.shape[1])]
    noise_ratio = inverse_watermark_noise_ratio(probe, variant)
    if skip_ratio > 0 and noise_ratio < skip_ratio:
        return recovered.astype(np.float32).copy()
    if model_path is not None:
        resolved_path = Path(model_path)
    elif variant == "right" and student_right_model_path().exists():
        resolved_path = student_right_model_path()
    else:
        resolved_path = student_model_path()
    if resolved_path.suffix.lower() == ".onnx":
        session, cfg = load_onnx_student_model(resolved_path)
        inp, meta = _prepare_input(observed, recovered, cfg, variant)
        pred = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: inp})[0]
        corrected = smooth_surface_correction(recovered, _insert_prediction(recovered, pred, meta), variant)
        if variant == "right":
            return _attenuate_right(recovered, corrected, inp, cfg)
        return _attenuate_lossless(recovered, corrected, noise_ratio)

    torch, _, _ = _torch()
    model = load_student_model(model_path)
    cfg = getattr(model, "_jm_config", {})
    inp, meta = _prepare_input(observed, recovered, cfg, variant)
    input_t = torch.from_numpy(inp).float()
    x = input_t[:, 3:6]
    feat = input_t[:, 6:11]
    structural_channels = int(cfg.get("in_channels", 20)) - (18 if bool(cfg.get("surface_input", False)) else 15)
    structural = input_t[:, 11 : 11 + structural_channels]
    tile_cfg = cfg.get("tile", [TILE_H, TILE_W])
    _feat, gate = _feature_tensors(torch, int(tile_cfg[0]), int(tile_cfg[1]), variant)
    with torch.no_grad():
        raw = model(input_t)
        if cfg.get("head", "residual") in {"attenuate", "hybridatt"}:
            hp = x - torch.nn.functional.avg_pool2d(x, 5, 1, 2)
            fw = structural[:, 4:5]
            if structural.shape[1] > 5:
                comp = structural[:, 5:6].clamp(0.0, 1.0) ** 2
                compfac = 0.15 + 0.85 * comp
            else:
                compfac = torch.ones_like(fw) * 0.35
            prior = 1.1 * feat[:, 0:1] * compfac * (0.45 + 0.55 * fw)
            amount = torch.clamp(prior + float(cfg.get("amount_scale", 0.5)) * torch.tanh(raw[:, :3]), 0.0, float(cfg.get("amount_max", 0.8)))
            bias = float(cfg.get("bias_scale", 0.08)) * torch.tanh(raw[:, 3:6])
            residual = -(amount * hp + bias)
            if cfg.get("head", "residual") == "hybridatt":
                detail = float(cfg.get("detail_scale", 0.10)) * torch.tanh(raw[:, 6:9])
                residual = residual + detail
        else:
            residual = raw
        residual = residual * float(cfg.get("residual_scale", 1.0))
        pred = torch.clamp(x + residual * gate, 0, 1)
    corrected = smooth_surface_correction(recovered, _insert_prediction(recovered, pred.numpy(), meta), variant)
    if variant == "right":
        return _attenuate_right(recovered, corrected, inp, cfg)
    return _attenuate_lossless(recovered, corrected, noise_ratio)
