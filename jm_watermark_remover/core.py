from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.resources import files
import os
from pathlib import Path
import shutil
import urllib.request
import warnings

import bm3d
import cv2
import numpy as np
from PIL import Image
from scipy import fft as scipy_fft
from scipy import ndimage
from scipy.fft import dctn, idctn

TEMPLATE_WIDTH = 230
TEMPLATE_HEIGHT = 70
DEFAULT_THRESHOLD = 0.30
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LAMA_MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
LAMA_MODEL_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"


@dataclass(frozen=True)
class Template:
    alpha: np.ndarray
    color: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.alpha.shape


@dataclass
class Detection:
    score: float
    beta: float
    watermarked: bool


@dataclass
class ProcessResult:
    input_path: Path
    output_path: Path | None
    detection: Detection
    changed: bool
    copied: bool = False
    error: str | None = None


def load_template() -> Template:
    path = files("jm_watermark_remover.data").joinpath("watermark.npz")
    with path.open("rb") as f:
        data = np.load(f)
        alpha = np.asarray(data["alpha"], dtype=np.float32)
        color = np.asarray(data["color"], dtype=np.float32)
    if color.ndim == 2:
        color = np.repeat(color[..., None], 3, axis=2)
    return Template(np.clip(alpha, 0, 1), np.clip(color, 0, 255))


_TEMPLATE: Template | None = None


def template() -> Template:
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = load_template()
    return _TEMPLATE


def as_rgb_array(image: Image.Image) -> np.ndarray:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def watermark_roi(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    th, tw = template().shape
    if h < th or w < tw:
        raise ValueError(f"image too small for watermark ROI: {w}x{h}")
    return arr[h - th : h, 0:tw]


def load_right_template() -> Template:
    path = files("jm_watermark_remover.data").joinpath("right_template.npz")
    with path.open("rb") as f:
        data = np.load(f)
        alpha = np.asarray(data["alpha"], dtype=np.float32)
        color = np.asarray(data["color"], dtype=np.float32)
    if color.ndim == 2:
        color = np.repeat(color[..., None], 3, axis=2)
    return Template(np.clip(alpha, 0, 1), np.clip(color, 0, 255))


_RIGHT_TEMPLATE: Template | None = None


def right_template() -> Template:
    global _RIGHT_TEMPLATE
    if _RIGHT_TEMPLATE is None:
        _RIGHT_TEMPLATE = load_right_template()
    return _RIGHT_TEMPLATE


def detect_watermark(arr: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> Detection:
    """Score the fixed bottom-left watermark using median-background residual correlation."""
    try:
        roi = watermark_roi(arr).astype(np.float32)
    except ValueError:
        return Detection(0.0, 0.0, False)

    t = template()
    alpha = t.alpha
    wm_gray = t.color.mean(axis=2)
    gray = roi.mean(axis=2)
    background = ndimage.median_filter(gray, size=15, mode="nearest")

    residual = gray - background
    expected = alpha * (wm_gray - background)
    mask = alpha > 0.03
    r = residual[mask]
    e = expected[mask]
    if r.size < 20 or float(np.std(r)) < 1e-6 or float(np.std(e)) < 1e-6:
        return Detection(0.0, 0.0, False)

    centered_r = r - float(np.mean(r))
    centered_e = e - float(np.mean(e))
    denom = float(np.linalg.norm(centered_r) * np.linalg.norm(centered_e))
    score = 0.0 if denom == 0 else float(np.dot(centered_r, centered_e) / denom)
    eden = float(np.dot(e, e))
    beta = 0.0 if eden == 0 else float(np.dot(r, e) / eden)
    return Detection(score, beta, score >= threshold)


_RIGHT_SHIFT = 238  # np.roll shift mapping the flush-right margin-8 ROI onto the left ROI


def _shift_template(t: Template, dx: int) -> Template:
    if dx == 0:
        return t
    alpha = np.roll(t.alpha, dx, axis=1)
    color = np.roll(t.color, dx, axis=1)
    if dx > 0:
        alpha[:, :dx] = 0
        color[:, :dx] = 0
    else:
        alpha[:, dx:] = 0
        color[:, dx:] = 0
    return Template(alpha, color)


def _right_inversion_drop(gray: np.ndarray, roi: np.ndarray, t: Template) -> float:
    background = ndimage.median_filter(gray, size=15, mode="nearest")
    residual = gray - background
    mask = t.alpha > 0.03
    inside = float(np.abs(residual[mask]).mean())
    a3 = t.alpha[..., None]
    rec = np.clip((roi - a3 * t.color) / np.maximum(1.0 - a3, 0.15), 0, 255)
    gray2 = rec.mean(axis=2)
    bg2 = ndimage.median_filter(gray2, size=15, mode="nearest")
    return inside - float(np.abs(gray2 - bg2)[mask].mean())


def _scale_template(t: Template, scale: float, dx: int) -> Template:
    """Rescale the right template (bottom-right anchored in its canvas) and shift."""
    th, tw = t.shape
    if abs(scale - 1.0) < 1e-9:
        return _shift_template(t, dx)
    try:
        import cv2
    except Exception:
        return _shift_template(t, dx)
    sw = max(8, int(round(tw * scale)))
    sh = max(8, int(round(th * scale)))
    a = cv2.resize(t.alpha, (sw, sh), interpolation=cv2.INTER_LINEAR)
    c = cv2.resize(t.color, (sw, sh), interpolation=cv2.INTER_LINEAR)
    if c.ndim == 2:
        c = np.repeat(c[..., None], 3, axis=2)
    canvas_a = np.zeros((th, tw), np.float32)
    canvas_c = np.zeros((th, tw, 3), np.float32)
    ph = min(sh, th)
    pw = min(sw, tw)
    y0 = th - ph
    x0 = tw - pw
    canvas_a[y0 : y0 + ph, x0 : x0 + pw] = a[sh - ph : sh, sw - pw : sw]
    canvas_c[y0 : y0 + ph, x0 : x0 + pw] = c[sh - ph : sh, sw - pw : sw]
    return _shift_template(Template(canvas_a, canvas_c), dx)


def fit_right_watermark(arr: np.ndarray) -> tuple[int, float, float]:
    """Fit scale and horizontal offset of the flush-right watermark by inversion drop.

    Returns (dx, drop, scale).  The drop signal is a sharp alignment quality
    measure: correct inversion removes masked residual energy, misalignment
    injects artifacts instead.
    """
    h, w = arr.shape[:2]
    t = right_template()
    th, tw = t.shape
    if h < th or w < tw:
        return 0, 0.0, 1.0
    roi = arr[h - th : h, w - tw : w].astype(np.float32)
    gray = roi.mean(axis=2)
    best = (0, -1e9, 1.0)
    # coarse pass: nominal scale, position scan
    for dx in (-4, 0, 4):
        drop = _right_inversion_drop(gray, roi, _shift_template(t, dx))
        if drop > best[1]:
            best = (dx, drop, 1.0)
    # scale refinement around the best position
    dx0 = best[0]
    for scale in (0.95, 1.05, 0.9, 1.1):
        drop = _right_inversion_drop(gray, roi, _scale_template(t, scale, dx0))
        if drop > best[1]:
            best = (dx0, drop, scale)
    # fine position pass at the winning scale
    s0 = best[2]
    for dx in (dx0 - 2, dx0 + 2):
        drop = _right_inversion_drop(gray, roi, _scale_template(t, s0, dx))
        if drop > best[1]:
            best = (dx, drop, s0)
    return best


def detect_watermark_right(arr: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> Detection:
    """Detect the bottom-right bold variant of the transparent watermark.

    The right-corner rendering uses the same jmcomic artwork but bold solid
    letters at moderate alpha (~0.35 max).  Inverting with the extracted right
    template removes the masked residual energy on genuine watermarks while
    *injecting* artifacts on clean content, so the energy drop is a robust
    zero-false-positive signal.  The fitted horizontal offset is attached as
    ``.dx`` for the removal pipeline.
    """
    h, w = arr.shape[:2]
    t = right_template()
    th, tw = t.shape
    if h < th or w < tw:
        return Detection(0.0, 0.0, False)
    dx, drop, scale = fit_right_watermark(arr)
    det = Detection(drop / 4.0, drop, drop > 2.0)
    det.dx = dx
    det.scale = scale
    det.shift = 246
    return det


def _shift_right_watermark(arr: np.ndarray, shift: int = _RIGHT_SHIFT) -> np.ndarray:
    return np.roll(arr, shift, axis=1)


def inverse_alpha(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    """Undo one or more repeated alpha compositing passes in the fixed ROI."""
    t = template()
    out = arr.astype(np.float32).copy()
    roi = watermark_roi(out).astype(np.float32)
    passes = max(1, int(passes))
    alpha2d = 1.0 - np.power(1.0 - t.alpha, passes)
    alpha = alpha2d[..., None]
    color = t.color
    recovered = (roi - alpha * color) / np.maximum(1.0 - alpha, 1e-5)
    h, w = arr.shape[:2]
    th, tw = t.shape
    out[h - th : h, 0:tw] = np.clip(recovered, 0, 255)
    return out


def inverse_alpha_right(arr: np.ndarray, dx: int = 0, scale: float = 1.0) -> np.ndarray:
    """Undo the flush-right bold watermark compositing with the extracted template."""
    t = _scale_template(right_template(), scale, dx)
    out = arr.astype(np.float32).copy()
    h, w = arr.shape[:2]
    th, tw = t.shape
    roi = arr[h - th : h, w - tw : w].astype(np.float32)
    a3 = t.alpha[..., None]
    recovered = (roi - a3 * t.color) / np.maximum(1.0 - a3, 0.15)
    out[h - th : h, w - tw : w] = np.clip(recovered, 0, 255)
    return out


def inverse_alpha_adaptive(arr: np.ndarray, repeat_threshold: float = 0.4) -> tuple[np.ndarray, int]:
    """Invert extra watermark applications when the first inverse still correlates strongly."""
    recovered = inverse_alpha(arr, passes=1)
    passes = 1
    while passes < 3:
        score = detect_watermark(np.rint(recovered).clip(0, 255).astype(np.uint8)).score
        if score < repeat_threshold:
            break
        passes += 1
        recovered = inverse_alpha(arr, passes=passes)
    return recovered, passes


def project_jpeg_luma(arr: np.ndarray, qtable: np.ndarray) -> np.ndarray:
    """Project the inverse-composited bottom-left JPEG blocks back onto the JPEG coefficient lattice."""
    h, w = arr.shape[:2]
    th, tw = template().shape
    if h < th or w < tw:
        return arr.astype(np.float32)

    q = np.asarray(qtable, dtype=np.float32).reshape(8, 8)
    if not np.all(np.isfinite(q)) or np.any(q <= 0):
        return arr.astype(np.float32)

    out = arr.astype(np.float32).copy()
    roi_top = h - th
    ystart = (roi_top // 8) * 8
    xend = min(w, 232)
    region = out[ystart:h, :xend]
    r = region[..., 0]
    g = region[..., 1]
    b = region[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    ph = (-luma.shape[0]) % 8
    pw = (-luma.shape[1]) % 8
    padded = np.pad(luma, ((0, ph), (0, pw)), mode="edge") if ph or pw else luma.copy()
    projected = padded.copy()
    for yy in range(0, padded.shape[0], 8):
        for xx in range(0, padded.shape[1], 8):
            block = padded[yy : yy + 8, xx : xx + 8] - 128.0
            coef = dctn(block, type=2, norm="ortho")
            coef = np.round(coef / q) * q
            projected[yy : yy + 8, xx : xx + 8] = idctn(coef, type=2, norm="ortho") + 128.0

    valid_height = h - ystart
    delta = projected[:valid_height, :xend] - luma
    mask = np.zeros_like(delta, dtype=np.float32)
    mask[roi_top - ystart :, :tw] = 1.0
    adjusted = region + (delta * mask)[..., None]
    out[ystart:h, :xend] = adjusted
    return np.clip(out, 0, 255).astype(np.float32)


def _median_smooth(recovered: np.ndarray, size: int = 9) -> np.ndarray:
    return ndimage.median_filter(recovered, size=(size, size, 1), mode="nearest")


def _local_std(gray: np.ndarray, size: int = 7) -> np.ndarray:
    mean = ndimage.uniform_filter(gray, size=size, mode="nearest")
    sqmean = ndimage.uniform_filter(gray * gray, size=size, mode="nearest")
    return np.sqrt(np.maximum(sqmean - mean * mean, 0))


def _bm3d_luma(base: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """BM3D on luminance only; applies the luminance delta equally to RGB."""
    gray = base.astype(np.float32).mean(axis=2)
    denoised = bm3d.bm3d(gray / 255.0, sigma.astype(np.float32) / 255.0, profile="np") * 255.0
    return np.clip(base.astype(np.float32) + (denoised - gray)[..., None], 0, 255)


def _flat_regions(recovered: np.ndarray) -> np.ndarray:
    """Find smooth areas where conservative inpainting will not erase real detail."""
    alpha = template().alpha
    gray = recovered.mean(axis=2)
    highpass = gray - ndimage.gaussian_filter(gray, 3, mode="nearest")
    valid = (alpha < 0.02).astype(np.float32)

    size = 31
    count = ndimage.uniform_filter(valid, size=size, mode="nearest") * size * size
    energy = ndimage.uniform_filter(highpass * highpass * valid, size=size, mode="nearest") * size * size
    texture = np.sqrt(np.maximum(energy / np.maximum(count, 1), 0))

    flat = texture < 6.0
    flat = ndimage.binary_opening(flat, structure=np.ones((3, 3)))
    flat = ndimage.binary_closing(flat, structure=np.ones((5, 5)))
    labels, count = ndimage.label(flat)
    keep = np.zeros_like(flat)
    for index in range(1, count + 1):
        component = labels == index
        if int(component.sum()) >= 300:
            keep |= component
    return keep


def _flat_fill(base: np.ndarray) -> np.ndarray:
    alpha = template().alpha
    mask = (alpha > 0.005).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=4)
    return cv2.inpaint(base, mask, 10, cv2.INPAINT_TELEA).astype(np.float32)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_lama_model_path() -> Path:
    configured = os.environ.get("JM_LAMA_MODEL")
    if configured:
        return Path(configured).expanduser()
    cache_override = os.environ.get("JM_WATERMARK_REMOVER_CACHE")
    if cache_override:
        return Path(cache_override).expanduser() / "big-lama.pt"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "jm-watermark-remover" / "big-lama.pt"


def configure_torch_threads(torch) -> None:
    """Apply an optional worker-thread override without clobbering caller settings."""
    raw = os.environ.get("JM_TORCH_THREADS", "")
    if not raw:
        return
    try:
        torch.set_num_threads(max(1, int(raw)))
    except ValueError:
        pass


def ensure_lama_model(model_path: str | Path | None = None) -> Path:
    path = Path(model_path).expanduser() if model_path is not None else default_lama_model_path()
    if path.exists():
        digest = _sha256_file(path)
        if digest == LAMA_MODEL_SHA256:
            return path
        raise RuntimeError(f"LaMa model hash mismatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    try:
        urllib.request.urlretrieve(LAMA_MODEL_URL, tmp)
        if _sha256_file(tmp) != LAMA_MODEL_SHA256:
            raise RuntimeError("downloaded LaMa model failed SHA-256 verification")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


_LAMA_MODEL = None
_LAMA_MODEL_PATH: Path | None = None
_LAMA_DEVICE = None


def load_lama_model(model_path: str | Path | None = None):
    global _LAMA_MODEL, _LAMA_MODEL_PATH, _LAMA_DEVICE
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("LaMa hybrid mode requires torch; install jm-watermark-remover[lama]") from exc
    requested = Path(model_path).expanduser() if model_path is not None else default_lama_model_path()
    if _LAMA_MODEL is not None and _LAMA_MODEL_PATH == requested:
        return _LAMA_MODEL
    path = ensure_lama_model(requested)
    configure_torch_threads(torch)

    configured_device = os.environ.get("JM_LAMA_DEVICE", "auto").lower()
    if configured_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(configured_device)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        try:
            model = torch.jit.load(str(path), map_location=device).eval()
        except RuntimeError:
            if device.type != "cuda":
                raise
            device = torch.device("cpu")
            model = torch.jit.load(str(path), map_location=device).eval()
    _LAMA_MODEL = model
    _LAMA_MODEL_PATH = path
    _LAMA_DEVICE = device
    return model


def _lama_inpaint_crop(
    recovered: np.ndarray,
    *,
    model_path: str | Path | None = None,
    alpha_threshold: float = 0.005,
    dilation: int = 2,
    mask_roi: np.ndarray | None = None,
) -> np.ndarray:
    """Run LaMa on a fixed bottom-left context crop and return the float crop."""
    import torch

    h, w = recovered.shape[:2]
    # LaMa only needs enough context around the fixed-size bottom-left
    # watermark.  A 160x320 input is visually equivalent to the original
    # 256x512 context on validation pages but several times cheaper on CPU.
    bottom_context = 32
    crop_h = min(160 - bottom_context, h)
    crop_w = min(320, w)
    y0 = h - crop_h
    crop = np.rint(recovered[y0:h, :crop_w]).clip(0, 255).astype(np.uint8)

    if mask_roi is None:
        alpha = template().alpha
        wm = (alpha > alpha_threshold).astype(np.uint8)
        if dilation > 0:
            wm = cv2.dilate(wm, np.ones((3, 3), np.uint8), iterations=dilation)
    else:
        wm = np.asarray(mask_roi, dtype=np.uint8)
        if wm.shape != template().shape:
            raise ValueError(f"mask_roi shape must be {template().shape}, got {wm.shape}")

    pad_bottom = 160 - crop_h
    pad_w = 320 - crop_w
    if pad_bottom or pad_w:
        crop = cv2.copyMakeBorder(crop, 0, pad_bottom, 0, pad_w, cv2.BORDER_REFLECT)
    mask = np.zeros((160, 320), np.uint8)
    roi_top_in_crop = h - template().shape[0] - y0
    mask[roi_top_in_crop : roi_top_in_crop + template().shape[0], : template().shape[1]] = wm

    model = load_lama_model(model_path)
    device = _LAMA_DEVICE
    img = (torch.from_numpy(crop).float().permute(2, 0, 1)[None] / 255.0).to(device)
    mt = torch.from_numpy(mask[None, None].astype(np.float32)).to(device)
    with torch.no_grad():
        out = model(img, mt)[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0
    return out[:crop_h, :crop_w].astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    ex = np.exp(x[~positive])
    out[~positive] = ex / (1.0 + ex)
    return out


def spectral_maps(gray: np.ndarray, patch: int = 32, stride: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local spectral peakedness and detrended texture energy.

    Periodic halftones, lines and lettering produce narrow spectral peaks and high
    energy. Skin grain, bokeh and other stochastic texture are comparatively
    diffuse, which makes them safe for generative inpainting.
    """
    gray = gray.astype(np.float32)
    ph, pw = gray.shape
    pad = patch // 2
    padded = np.pad(gray, pad, mode="edge")
    ys = list(range(0, ph, stride))
    xs = list(range(0, pw, stride))
    window_1d = np.hanning(patch).astype(np.float32)
    window = np.outer(window_1d, window_1d)
    yy, xx = np.indices((patch, patch))
    cy = cx = (patch - 1) / 2
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    band = (radius >= 5) & (radius <= 14)
    design = np.c_[xx.ravel(), yy.ravel(), np.ones(patch * patch)]
    design_pinv = np.linalg.pinv(design)
    # Batched detrending in low-rank form: coef = pinv @ v then v - design @ coef,
    # two small matmuls instead of the dense projection matrix (which is 1024x1024
    # per patch and would dominate the entire cost).
    peaks_small = np.zeros((len(ys), len(xs)), np.float32)
    energy_small = np.zeros_like(peaks_small)

    windows = np.lib.stride_tricks.sliding_window_view(padded, (patch, patch))
    windows = windows[::stride, ::stride]
    ny, nx = windows.shape[:2]
    flat = windows.reshape(ny * nx, patch * patch).astype(np.float32)
    coef = flat @ design_pinv.astype(np.float32).T
    flat = flat - coef @ design.astype(np.float32).T
    patches = flat.reshape(ny * nx, patch, patch)
    patches = patches - patches.mean(axis=(1, 2), keepdims=True)
    # scipy's pocketfft build is vectorized across the batch and 5x faster than
    # np.fft for this shape, with an identical output layout.
    spectrum = scipy_fft.fftshift(scipy_fft.fft2(patches * window), axes=(1, 2))
    power = np.abs(spectrum) ** 2
    values = power[:, band]
    peaks_all = values.max(axis=1) / np.maximum(values.mean(axis=1), 1e-9)
    # Parseval-normalized energy inside the structural frequency band.  A
    # broad shading gradient can have high total spatial variance while
    # still being safe for inpainting; only band-limited energy indicates
    # halftones, lettering, noise-like texture or fine line work.
    energy_all = np.sqrt(values.sum(axis=1) / float(patch**4))
    peaks_small = peaks_all.reshape(ny, nx)[: len(ys), : len(xs)]
    energy_small = energy_all.reshape(ny, nx)[: len(ys), : len(xs)]

    peaks = cv2.resize(peaks_small, (pw, ph), interpolation=cv2.INTER_LINEAR)
    energy = cv2.resize(energy_small, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return peaks.astype(np.float32), energy.astype(np.float32)


def oscillation_maps(gray: np.ndarray, patch: int = 32, stride: int = 4) -> np.ndarray:
    """Estimate local ordered-texture oscillation from small-lag autocorrelation.

    Fine comic halftone is often low contrast after compression, so a pure
    Fourier-energy threshold misses it even though destroying the lattice is
    very visible.  Ordered dots have a distinctive negative correlation at a
    half-period lag followed by a positive correlation near the full period;
    stochastic grain and smooth shading instead decay monotonically.
    """
    gray = gray.astype(np.float32)
    ph, pw = gray.shape
    pad = patch // 2
    padded = np.pad(gray, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (patch, patch))
    windows = windows[::stride, ::stride]
    ny, nx = windows.shape[:2]
    patches = windows.reshape(ny * nx, patch * patch).astype(np.float32, copy=True)

    yy, xx = np.indices((patch, patch))
    design = np.c_[xx.ravel(), yy.ravel(), np.ones(patch * patch)].astype(np.float32)
    design_pinv = np.linalg.pinv(design).astype(np.float32)
    coef = patches @ design_pinv.T
    patches -= coef @ design.T
    patches -= patches.mean(axis=1, keepdims=True)
    variance = np.mean(patches * patches, axis=1) + 1e-9
    patches3 = patches.reshape(-1, patch, patch)
    best = np.zeros(len(patches), np.float32)

    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        corr = []
        for k in range(1, 7):
            oy = dy * k
            ox = dx * k
            if ox >= 0:
                aa = patches3[:, oy:, ox:]
                bb = patches3[:, : patch - oy, : patch - ox]
            else:
                aa = patches3[:, oy:, :ox]
                bb = patches3[:, : patch - oy, -ox:]
            corr.append(np.mean(aa * bb, axis=(1, 2)) / variance)
        corr = np.stack(corr, axis=1)
        for k in range(1, 4):
            negative = np.maximum(0.0, -corr[:, k - 1])
            positive = corr[:, k : min(6, 2 * k + 3)].max(axis=1)
            score = np.sqrt(negative * np.maximum(0.0, positive))
            best = np.maximum(best, score.astype(np.float32))

    best[variance < 4.0] = 0.0
    small = best.reshape(ny, nx)
    return cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def vesselness(gray: np.ndarray, sigmas: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0), beta: float = 0.7, c: float = 12.0) -> np.ndarray:
    """Multi-scale Hessian ridge response for thin coherent lines."""
    gray = gray.astype(np.float32)
    out = np.zeros_like(gray, dtype=np.float32)
    for sigma in sigmas:
        hxx = ndimage.gaussian_filter(gray, sigma, order=(0, 2), mode="nearest") * sigma * sigma
        hxy = ndimage.gaussian_filter(gray, sigma, order=(1, 1), mode="nearest") * sigma * sigma
        hyy = ndimage.gaussian_filter(gray, sigma, order=(2, 0), mode="nearest") * sigma * sigma
        trace = hxx + hyy
        diff = np.sqrt((hxx - hyy) ** 2 + 4 * hxy * hxy)
        l1 = (trace - diff) / 2
        l2 = (trace + diff) / 2
        smaller = np.minimum(np.abs(l1), np.abs(l2))
        larger = np.maximum(np.abs(l1), np.abs(l2))
        ratio = smaller / np.maximum(larger, 1e-6)
        magnitude = np.sqrt(smaller * smaller + larger * larger)
        response = np.exp(-(ratio * ratio) / (2 * beta * beta)) * (1 - np.exp(-(magnitude * magnitude) / (2 * c * c)))
        out = np.maximum(out, response.astype(np.float32))
    return out


def coherent_ridge_detail(
    gray: np.ndarray,
    *,
    threshold: float = 0.2,
    min_length: int = 18,
    dilation: int = 1,
) -> np.ndarray:
    """Keep only elongated vessel components, rejecting isolated compression speckles."""
    response = vesselness(gray)
    ridges = response > threshold
    ridges = ndimage.binary_closing(ridges, structure=np.ones((3, 3)), iterations=1)
    labels, count = ndimage.label(ridges, structure=np.ones((3, 3)))
    valid = np.zeros_like(ridges)
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        size = len(xs)
        if size < 8:
            continue
        length = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        if length >= min_length:
            valid |= labels == index
    if dilation:
        valid = ndimage.binary_dilation(valid, structure=np.ones((3, 3)), iterations=dilation)
    return valid.astype(np.float32)


def large_scale_structure(
    roi: np.ndarray,
    *,
    sigma: float = 4.0,
    low_threshold: float = 5.0,
    high_threshold: float = 15.0,
    min_length: int = 12,
    dilation: int = 2,
) -> np.ndarray:
    """Detect blurred continuous-tone object contours in the watermark ROI.

    A relatively large scale is intentional: stochastic skin grain and watermark
    compression residue mostly disappear after the blur, while soft silhouettes,
    fabric boundaries and large line art remain.  Keeping those structures out of
    LaMa's mask prevents the inpainter from replacing faithful inverse-alpha
    content with invented smooth color.
    """
    x = np.rint(roi).clip(0, 255).astype(np.uint8)
    if sigma:
        x = cv2.GaussianBlur(x, (0, 0), float(sigma))
    edges = np.zeros(x.shape[:2], np.uint8)
    for channel in range(3):
        edges = np.maximum(
            edges,
            cv2.Canny(x[:, :, channel], float(low_threshold), float(high_threshold)),
        )
    edges = edges > 0
    edges = ndimage.binary_closing(edges, structure=np.ones((3, 3)), iterations=1)

    labels, count = ndimage.label(edges, structure=np.ones((3, 3)))
    valid = np.zeros_like(edges)
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        if len(xs) < 5:
            continue
        length = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        if length >= min_length:
            valid |= labels == index
    if dilation:
        valid = ndimage.binary_dilation(valid, structure=np.ones((3, 3)), iterations=dilation)
    return valid


def adaptive_lama_weight(
    recovered_roi: np.ndarray,
    *,
    energy_cut: float = 7.0,
    alpha_energy_boost: float = 3.0,
    peak_cut: float = 12.0,
    blur: float = 0.25,
    return_details: bool = False,
) -> tuple[np.ndarray, ...]:
    """Return LaMa weight plus spectral peak/energy maps.

    High-frequency periodic/structured detail is protected when it is both
    spectrally coherent and energetic.  Thin low-contrast line work often has
    little Fourier energy, so elongated Hessian ridges are protected as a
    second, complementary detail class.
    """
    gray = recovered_roi.astype(np.float32).mean(axis=2)
    peaks, energy = spectral_maps(gray, patch=32, stride=4)
    alpha = template().alpha
    alpha_scale = alpha / max(float(alpha.max()), 1e-6)
    effective_energy_cut = float(energy_cut) + float(alpha_energy_boost) * alpha_scale
    spectral_detail = (peaks > float(peak_cut)) & (energy > effective_energy_cut)
    if os.environ.get("JM_OSCILLATION_PROTECT", "1") != "0":
        oscillation = oscillation_maps(gray)
        oscillating_detail = oscillation > 0.25
        # Low-contrast ordered halftone can have little band-limited Fourier energy
        # while still being visually fragile.  Treat autocorrelation-confirmed
        # oscillation as strong periodic structure independent of that energy cut.
        spectral_detail = spectral_detail | oscillating_detail
        energy = np.maximum(energy, oscillating_detail.astype(np.float32) * 20.0)
    ridge_detail = coherent_ridge_detail(gray) > 0.5
    detail = spectral_detail | ridge_detail
    weight = 1.0 - detail.astype(np.float32)
    if blur:
        weight = ndimage.gaussian_filter(weight, float(blur))
    weight = np.clip(weight, 0.0, 1.0).astype(np.float32)
    if return_details:
        return weight, peaks, energy, spectral_detail, ridge_detail
    return weight, peaks, energy


def random_aware_lama_mask(
    weight: np.ndarray,
    peaks: np.ndarray,
    *,
    alpha_threshold: float = 0.005,
    narrow_dilation: int = 2,
    wide_dilation: int = 16,
    random_peak_cut: float = 11.0,
) -> np.ndarray:
    """Build a content-aware LaMa mask for the watermark ROI.

    Structured detail gets only a narrow hole so LaMa cannot overwrite it.
    Non-random smooth areas use a wider hole to cover compression halos. Fully
    structureless random texture uses the complete watermark rectangle, avoiding
    watermark-shaped context leakage without hallucinating coherent objects.
    """
    alpha = template().alpha
    base = (alpha > alpha_threshold).astype(np.uint8)
    narrow = cv2.dilate(base, np.ones((3, 3), np.uint8), iterations=narrow_dilation)
    wide = cv2.dilate(base, np.ones((3, 3), np.uint8), iterations=wide_dilation)
    smooth = weight > 0.5
    if os.environ.get("JM_SAFE_LAMA_MASK", "1") != "0":
        # A wide smooth-region hole may otherwise spill across nearby text or
        # line art: the hole is placed in black/flat pixels, but its dilated
        # footprint still covers the protected object and LaMa hallucinates
        # fragments there.  Keep only narrow holes in the neighborhood of
        # coherent detail; flat regions distant from detail still use wide holes.
        detail = weight < 0.5
        near_detail = cv2.dilate(detail.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=wide_dilation) > 0
        smooth = smooth & ~near_detail
    random = smooth & (peaks < random_peak_cut)
    mask = np.where(smooth, wide, narrow).astype(np.uint8)
    mask[random] = 1
    return mask


_CORRECTION_MODEL = None


def load_correction_model():
    """Load the small packaged residual-correction network."""
    global _CORRECTION_MODEL
    if _CORRECTION_MODEL is not None:
        return _CORRECTION_MODEL

    import torch
    from torch import nn

    class ResBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.c2 = nn.Conv2d(channels, channels, 3, padding=1)

        def forward(self, x):
            return x + self.c2(torch.nn.functional.silu(self.c1(x))) * 0.2

    class CorrectionNet(nn.Module):
        def __init__(self, channels=32, blocks=6):
            super().__init__()
            self.inp = nn.Conv2d(6, channels, 3, padding=1)
            self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(blocks)])
            self.out = nn.Conv2d(channels, 3, 3, padding=1)

        def forward(self, x):
            z = self.inp(x)
            for block in self.blocks:
                z = block(z)
            return self.out(z)

    path = files("jm_watermark_remover.data").joinpath("corrnet.pt")
    with path.open("rb") as f:
        checkpoint = torch.load(f, map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {})
    model = CorrectionNet(config.get("channels", 32), config.get("blocks", 6))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _CORRECTION_MODEL = model
    return model


def _correction_crop(recovered: np.ndarray, height: int = 112, width: int = 256):
    """Return a fixed-size bottom-left crop plus padding/alignment metadata."""
    h, w = recovered.shape[:2]
    crop_h = min(int(height), h)
    crop_w = min(int(width), w)
    crop = np.rint(recovered[h - crop_h : h, :crop_w]).clip(0, 255).astype(np.uint8)
    pad_top = int(height) - crop_h
    pad_right = int(width) - crop_w
    if pad_top or pad_right:
        crop = cv2.copyMakeBorder(crop, pad_top, 0, 0, pad_right, cv2.BORDER_REFLECT)
    return crop, crop_h, crop_w, pad_top


def _paste_correction_crop(recovered: np.ndarray, corrected: np.ndarray, crop_h: int, crop_w: int, pad_top: int) -> np.ndarray:
    out = recovered.astype(np.float32).copy()
    valid = corrected[pad_top : pad_top + crop_h, :crop_w]
    h, _ = recovered.shape[:2]
    out[h - crop_h : h, :crop_w] = valid
    return out


def _correct_inverse_compression_small(recovered: np.ndarray) -> np.ndarray:
    """Correct compression residue with the small packaged residual network.

    The network is trained only on the watermark support.  Its zero-initialized
    output layer and explicit gate keep untouched context pixel-identical.
    """
    import torch

    h, w = recovered.shape[:2]
    if h < template().shape[0] or w < template().shape[1]:
        return recovered.astype(np.float32)

    model = load_correction_model()
    configure_torch_threads(torch)
    t = template()
    th, tw = t.shape
    crop, crop_h, crop_w, pad_top = _correction_crop(recovered)
    x = torch.from_numpy(crop).float().permute(2, 0, 1)[None] / 255.0

    feat = np.zeros((3, 112, 256), np.float32)
    feat[0, -th:, :tw] = t.alpha
    ys = np.linspace(-1, 1, 112, dtype=np.float32)
    xs = np.linspace(-1, 1, 256, dtype=np.float32)
    feat[1] = ys[:, None]
    feat[2] = xs[None, :]
    feat_torch = torch.from_numpy(feat)[None]

    support = (t.alpha > 0.002).astype(np.uint8)
    support = cv2.dilate(support, np.ones((3, 3), np.uint8), iterations=3).astype(np.float32)
    gate = np.zeros((1, 112, 256), np.float32)
    gate[0, -th:, :tw] = support
    gate_torch = torch.from_numpy(gate)[None]

    with torch.no_grad():
        pred = torch.clamp(x + model(torch.cat([x, feat_torch], 1)) * gate_torch, 0, 1)[0]
    corrected = pred.permute(1, 2, 0).numpy() * 255.0
    return _paste_correction_crop(recovered, corrected, crop_h, crop_w, pad_top)


def _correct_inverse_compression_drunet(recovered: np.ndarray) -> np.ndarray:
    """Correct compression residue with the pretrained DRUNet deblocking model.

    DRUNet's fourth input is a noise-level map.  The watermark inverse has
    little extra noise away from the glyphs and much stronger residue where
    alpha is high, so a spatially varying map works better than one global
    quality factor.
    """
    import torch

    from . import drunet

    h, w = recovered.shape[:2]
    if h < template().shape[0] or w < template().shape[1]:
        return recovered.astype(np.float32)

    model = drunet.load_model()
    device = drunet.device()
    configure_torch_threads(torch)
    t = template()
    th, tw = t.shape
    crop, crop_h, crop_w, pad_top = _correction_crop(recovered)
    x = torch.from_numpy(crop).float().permute(2, 0, 1)[None] / 255.0

    alpha_scale = t.alpha / max(float(t.alpha.max()), 1e-6)
    level = np.full((112, 256), 0.10, dtype=np.float32)
    level[-th:, :tw] += 0.22 * alpha_scale
    noise_map = torch.from_numpy(level)[None, None].float()

    x = x.to(device)
    noise_map = noise_map.to(device)
    with torch.no_grad():
        pred = torch.clamp(model(torch.cat([x, noise_map], 1)), 0, 1)[0]
    corrected = pred.permute(1, 2, 0).detach().cpu().numpy() * 255.0
    return _paste_correction_crop(recovered, corrected, crop_h, crop_w, pad_top)


def _correct_inverse_compression_scunet(recovered: np.ndarray) -> np.ndarray:
    """Denoise the inverse crop with the pretrained SCUNet real-image model.

    SCUNet is used only as a selectively fused source inside the hybrid
    pipeline: it is excellent on soft continuous-tone regions but too
    aggressive for halftone or saturated comic detail to be a global correction.
    """
    import torch

    from . import scunet

    h, w = recovered.shape[:2]
    if h < template().shape[0] or w < template().shape[1]:
        return recovered.astype(np.float32)

    model = scunet.load_model()
    device = scunet.device()
    configure_torch_threads(torch)
    crop, crop_h, crop_w, pad_top = _correction_crop(recovered)
    x = torch.from_numpy(crop).float().permute(2, 0, 1)[None] / 255.0
    x = x.to(device)
    with torch.no_grad():
        pred = torch.clamp(model(x), 0, 1)[0]
    corrected = pred.permute(1, 2, 0).detach().cpu().numpy() * 255.0
    return _paste_correction_crop(recovered, corrected, crop_h, crop_w, pad_top)


def correct_inverse_compression(recovered: np.ndarray, method: str = "auto") -> np.ndarray:
    """Correct compression residue in the inverse-composited bottom-left crop."""
    if method == "none":
        return recovered.astype(np.float32)
    if method == "small":
        return _correct_inverse_compression_small(recovered)
    if method == "scunet":
        return _correct_inverse_compression_scunet(recovered)
    try:
        return _correct_inverse_compression_drunet(recovered)
    except Exception:
        return _correct_inverse_compression_small(recovered)


def _watermark_support_weight(dilation: int = 8) -> np.ndarray:
    support = (template().alpha > 0.002).astype(np.uint8)
    support = cv2.dilate(support, np.ones((3, 3), np.uint8), iterations=dilation)
    weight = ndimage.gaussian_filter(support.astype(np.float32), 1.5)
    return np.clip(weight, 0.0, 1.0)


def hybrid_lama_roi(
    recovered: np.ndarray,
    *,
    strength: float = 9.0,
    model_path: str | Path | None = None,
    energy_cut: float = 7.0,
    correction: str = "auto",
) -> np.ndarray:
    """Blend inverse restoration with content-aware LaMa inpainting."""
    del strength  # Kept in the public signature for backward compatibility.
    roi = watermark_roi(recovered)
    inverse = np.rint(roi).clip(0, 255).astype(np.float32)
    weight2d, peaks, energy, spectral_detail, ridge_detail = adaptive_lama_weight(
        roi,
        energy_cut=energy_cut,
        return_details=True,
    )

    # Inverse alpha preserves meaningful large-scale shapes far better than
    # generative inpainting, but it also amplifies compression noise.  Use the
    # correction network as the reference image for large-scale contour
    # detection, then protect those contours and correct non-periodic detail.
    # Very energetic periodic halftone is the one class left on the exact
    # inverse because the CNN can subtly alter its microtexture.
    inverse_source = inverse
    large_detail = np.zeros_like(spectral_detail)
    scunet_trust = np.zeros_like(weight2d)
    scu_inverse = None
    try:
        corrected_full = correct_inverse_compression(recovered, method=correction)
        corrected = watermark_roi(corrected_full)
        large_detail = large_scale_structure(corrected)
        detail = spectral_detail | ridge_detail | large_detail
        weight2d = 1.0 - detail.astype(np.float32)
        weight2d = np.clip(ndimage.gaussian_filter(weight2d, 0.25), 0.0, 1.0).astype(np.float32)

        strong_periodic = spectral_detail & (energy > 18.0)
        # Even nominally smooth regions benefit from CNN preconditioning:
        # otherwise narrow LaMa holes can copy amplified compression grains back
        # into the inpainted result.  Only confirmed energetic periodic texture
        # Dense periodic halftone keeps half of the mathematically exact
        # inverse: measured against exact compressed targets, an even blend
        # reduces watermark-amplified noise while preserving the lattice better
        # than either extreme.  Other structured regions remain protected by the
        # later detail weights.
        halftone_inverse_keep = float(os.environ.get("JM_HALFTONE_INVERSE_KEEP", "0.5"))
        cnn_detail = 1.0 - halftone_inverse_keep * strong_periodic.astype(np.float32)
        cnn_weight = ndimage.gaussian_filter(cnn_detail, 0.5)[..., None]
        cnn_inverse = np.rint(corrected).clip(0, 255).astype(np.float32)
        inverse_source = inverse * (1.0 - cnn_weight) + cnn_inverse * cnn_weight

        if correction == "auto":
            try:
                scu_full = _correct_inverse_compression_scunet(recovered)
                scu_corrected = watermark_roi(scu_full)
                scu_inverse = np.rint(scu_corrected).clip(0, 255).astype(np.float32)
                # Trust SCUNet only where its very-low-frequency structure agrees
                # with DRUNet. The long blur keeps benign noise removal from
                # looking like structural damage, while color shifts and the
                # destruction of halftone or comic detail still reject it.
                difference = np.mean(np.abs(scu_inverse - cnn_inverse), axis=2)
                low_difference = ndimage.gaussian_filter(difference, 10.0)
                trust = np.clip((5.0 - low_difference) / 2.0, 0.0, 1.0).astype(np.float32)

                # Beneficial watermark removal makes the SCUNet/DRUNet difference
                # concentrated in the alpha shape.  The plain agreement gate above
                # unfortunately distrusts exactly those pixels.  When the global
                # shape correlation is clearly positive, interpret that difference
                # as cleanup rather than damage and restore trust in non-periodic
                # regions.  Negative or near-zero correlation occurs in halftone,
                # saturated lettering, and other cases where SCUNet is destructive.
                try:
                    alpha_low = ndimage.gaussian_filter(template().alpha, 10.0)
                    av = (alpha_low - alpha_low.mean()).ravel()
                    dv = (low_difference - low_difference.mean()).ravel()
                    corr = float((av * dv).sum() / max(float(np.sqrt((av * av).sum() * (dv * dv).sum())), 1e-9))
                    shape_conf = float(np.clip((corr - 0.2) / 0.2, 0.0, 1.0))
                    boost = shape_conf * (~strong_periodic).astype(np.float32)
                    trust = np.maximum(trust, boost.astype(np.float32))
                except Exception:
                    pass
                trust = np.clip(ndimage.gaussian_filter(trust, 0.7), 0.0, 1.0)
                trust *= float(os.environ.get("JM_SCUNET_TRUST_SCALE", "1.0"))
                inverse_source = inverse_source * (1.0 - trust[..., None]) + scu_inverse * trust[..., None]
                scunet_trust = trust if os.environ.get("JM_SCUNET_FINAL", "1") != "0" else np.zeros_like(trust)
            except Exception:
                pass
    except Exception:
        inverse_source = inverse

    preconditioned = recovered.astype(np.float32).copy()
    th, tw = template().shape
    preconditioned[-th:, :tw] = inverse_source
    mask = random_aware_lama_mask(weight2d, peaks)
    crop = _lama_inpaint_crop(preconditioned, model_path=model_path, mask_roi=mask)
    h, _ = recovered.shape[:2]
    crop_y0 = h - crop.shape[0]
    roi_y0 = h - th - crop_y0
    lama = crop[roi_y0 : roi_y0 + th, :tw]
    # SCUNet supplies a strong independent restoration, but generative LaMa is
    # often cleaner on truly flat or smooth content.  Rather than globally
    # trusting either model, use their low-frequency consensus as a local
    # plausibility test for the inpainting result.
    if scu_inverse is not None and os.environ.get("JM_LAMA_CONSENSUS", "1") != "0":
        # Validate generative inpainting against the independent SCUNet
        # restoration.  Large low-frequency disagreement usually means LaMa has
        # hallucinated nearby colored/detail content into a flat region (or has
        # invented texture), while small disagreement means both restorations
        # describe the same underlying surface and LaMa's cleaner fill is safe.
        lama_diff = np.mean(np.abs(lama.astype(np.float32) - scu_inverse), axis=2)
        lama_diff = ndimage.gaussian_filter(lama_diff, 4.0)
        lama_conf = np.clip((14.0 - lama_diff) / 10.0, 0.0, 1.0).astype(np.float32)
        lama_conf = np.clip(ndimage.gaussian_filter(lama_conf, 0.5), 0.0, 1.0)
    else:
        lama_conf = np.ones_like(weight2d)
    if os.environ.get("JM_USE_SCUNET_FINAL_GATE", "0") != "0":
        scu_gate = 1.0 - scunet_trust
    else:
        scu_gate = np.ones_like(scunet_trust)
    final_weight2d = weight2d * scu_gate * lama_conf
    weight = final_weight2d[..., None]
    return np.rint(inverse_source * (1.0 - weight) + lama * weight).clip(0, 255).astype(np.uint8)


def denoise_recovered_roi(recovered: np.ndarray, mode: str = "bm3d", strength: float = 9.0) -> np.ndarray:
    """Remove compression residue while preserving halftones and line detail."""
    base = np.rint(recovered).clip(0, 255).astype(np.uint8)
    if mode == "none":
        return base
    if mode == "median":
        return np.rint(_median_smooth(recovered, 9)).clip(0, 255).astype(np.uint8)

    if mode == "bm3d":
        sigma = 4.0 + template().alpha * float(np.clip(strength, 1, 30)) * 1.5
        smooth = _bm3d_luma(base, sigma)
    elif mode == "nlm":
        h = float(np.clip(strength, 1, 30))
        smooth = cv2.fastNlMeansDenoisingColored(base, None, h, h, 7, 21).astype(np.float32)
    elif mode == "adaptive":
        smooth = base.astype(np.float32)
    else:
        raise ValueError(f"unknown denoise mode: {mode}")

    blended = smooth.copy()
    if mode in {"nlm", "adaptive"}:
        inv_std = _local_std(recovered.mean(axis=2), 7)
        med = _median_smooth(recovered, 9)
        mask = template().alpha > 0.02
        flat = (inv_std < 10) & mask
        blended[flat] = med[flat]
        weight = np.clip((24.0 - inv_std) / 18.0, 0.0, 1.0) * mask
        weight = np.power(weight, 1.6)
        blended = blended * (1 - weight[..., None]) + med * weight[..., None]

    if mode == "bm3d":
        flat_regions = _flat_regions(recovered)
        flat_weight = np.zeros_like(template().alpha, dtype=np.float32)
        if flat_regions.any():
            surface = _flat_fill(base).astype(np.float32)
            fill_weight = ndimage.gaussian_filter(flat_regions.astype(np.float32), 1.2)
            blended = blended * (1 - fill_weight[..., None]) + surface * fill_weight[..., None]
            expanded_flat = ndimage.binary_dilation(flat_regions, structure=np.ones((3, 3)), iterations=2)
            flat_weight = ndimage.gaussian_filter(expanded_flat.astype(np.float32), 1.0)

        lowpass = ndimage.gaussian_filter(blended, (2.5, 2.5, 0))
        detail = blended - lowpass
        threshold = max(1.0, float(np.clip(strength, 1, 30)) * 0.55)
        threshold = threshold * (1.0 + 1.3 * flat_weight)[..., None]
        shrunk = np.maximum(np.abs(detail) - threshold, 0) / (np.abs(detail) + 1e-6)
        alpha = template().alpha
        near_watermark = ndimage.binary_dilation(alpha > 0.002, structure=np.ones((3, 3)), iterations=2)
        weight = np.maximum(np.clip(alpha * 4, 0, 1), near_watermark.astype(np.float32) * 0.7)
        weight = ndimage.gaussian_filter(weight, 0.8)[..., None]
        filtered = lowpass + detail * (1 - weight) + detail * shrunk * weight
        blended = blended * (1 - weight) + filtered * weight
    return np.rint(blended).clip(0, 255).astype(np.uint8)


def remove_watermark(
    arr: np.ndarray,
    denoise: str = "student",
    strength: float = 9.0,
    jpeg_qtable: np.ndarray | None = None,
    lama_model: str | Path | None = None,
    energy_cut: float = 7.0,
    correction: str = "auto",
    student_model: str | Path | None = None,
    student_passes: int = 1,
) -> np.ndarray:
    t = template()
    out = arr.copy()
    h, w = arr.shape[:2]
    th, tw = t.shape
    recovered, _ = inverse_alpha_adaptive(arr)
    if denoise == "student":
        from .student import correct_with_student

        # inversion is pointwise inside the template ROI and the correction
        # network only reads the bottom-left corner context, so a corner crop
        # is mathematically identical to processing full-image float32 copies
        crop_h = min(256, h)
        crop_w = min(512, w)
        # the model input encodes a JPEG block-grid phase derived from the image
        # height modulo 16; keep the crop bottom aligned to that grid
        crop_h += (h - crop_h) % 16
        obs_crop = arr[h - crop_h :, :crop_w].astype(np.float32)
        rec_crop, _ = inverse_alpha_adaptive(arr[h - crop_h :, :crop_w])
        restored = rec_crop.astype(np.float32)
        for _ in range(max(1, int(student_passes))):
            restored = correct_with_student(obs_crop, restored, student_model)
        final = arr.copy()
        copy_h = min(128, h)
        copy_w = min(320, w)
        paste = rec_crop.astype(np.float32)
        paste[-copy_h:, :copy_w] = restored[-copy_h:, :copy_w]
        final[h - crop_h :, :crop_w] = np.rint(paste).clip(0, 255).astype(np.uint8)
        return final
    if jpeg_qtable is not None:
        recovered = project_jpeg_luma(recovered, jpeg_qtable)

    hybrid_modes = {"auto", "hybrid", "lama"}
    cleaned = None
    if denoise in hybrid_modes:
        try:
            cleaned = hybrid_lama_roi(
                recovered,
                strength=strength,
                model_path=lama_model,
                energy_cut=energy_cut,
                correction=correction,
            )
        except Exception:
            if denoise != "auto":
                raise
    if cleaned is None:
        cleaned = denoise_recovered_roi(watermark_roi(recovered), mode="bm3d" if denoise == "auto" else denoise, strength=strength)

    original_roi = watermark_roi(arr).astype(np.float32)
    support = _watermark_support_weight()[..., None]
    final_roi = cleaned.astype(np.float32) * support + original_roi * (1.0 - support)
    out[h - th : h, 0:tw] = np.rint(final_roi).clip(0, 255).astype(np.uint8)
    return out


def output_format_for(path: Path, image_format: str) -> str:
    if image_format != "original":
        return image_format.upper().replace("JPG", "JPEG")
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "JPEG"
    if ext == ".png":
        return "PNG"
    if ext == ".webp":
        return "WEBP"
    return "PNG"


def save_output(arr: np.ndarray, path: Path, image_format: str = "png", quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr, "RGB")
    fmt = output_format_for(path, image_format)
    kwargs = {}
    if fmt == "PNG":
        # Lossless either way; level 4 halves encode time for ~3% larger files.
        kwargs["compress_level"] = int(os.environ.get("JM_PNG_COMPRESS_LEVEL", "4"))
    if fmt in {"JPEG", "WEBP"}:
        kwargs["quality"] = quality
    if fmt == "JPEG":
        kwargs["subsampling"] = 0
        kwargs["optimize"] = True
    img.save(path, format=fmt, **kwargs)


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    force: bool = False,
    denoise: str = "student",
    strength: float = 9.0,
    copy_unmarked: bool = True,
    image_format: str = "png",
    quality: int = 95,
    jpeg_project: bool = False,
    lama_model: str | Path | None = None,
    energy_cut: float = 7.0,
    correction: str = "auto",
    student_model: str | Path | None = None,
    student_passes: int = 1,
) -> ProcessResult:
    src = Path(input_path)
    dst = Path(output_path)
    try:
        with Image.open(src) as im:
            arr = as_rgb_array(im)
            qtable = None
            if jpeg_project and im.format == "JPEG":
                q0 = im.quantization.get(0)
                if q0 is not None and len(q0) == 64:
                    qtable = np.asarray(q0, dtype=np.float32)
        detection = detect_watermark(arr, threshold)
        right = False
        if not detection.watermarked and not force:
            right_detection = detect_watermark_right(arr, threshold)
            if right_detection.watermarked:
                detection = right_detection
                right = True
        if not detection.watermarked and not force:
            copied = False
            out = None
            if copy_unmarked:
                copy_dst = dst if dst.suffix.lower() == src.suffix.lower() else dst.with_suffix(src.suffix.lower())
                copy_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, copy_dst)
                copied = True
                out = copy_dst
            return ProcessResult(src, out, detection, changed=False, copied=copied)
        if right and denoise == "student":
            from .student import correct_with_student

            rdx = getattr(detection, "dx", 0)
            rscale = getattr(detection, "scale", 1.0)
            hh, ww = arr.shape[:2]
            copy_h = min(128, hh)
            copy_w = min(320, ww)
            # process only the corner crop instead of rolling full-image float32
            # copies (each roll cost ~75MB peak on large pages).  inversion is
            # pointwise inside the template window, so cropping is exact.
            crop_h = min(256, hh)
            crop_w = min(512, ww)
            crop_h += (hh - crop_h) % 16
            obs_crop = arr[hh - crop_h :, ww - crop_w :].astype(np.float32)
            rec_crop = inverse_alpha_right(arr[hh - crop_h :, ww - crop_w :], rdx, rscale)
            # flip horizontally so the flush-right watermark sits bottom-left,
            # matching the correction network's expected input layout
            obs_flip = np.ascontiguousarray(obs_crop[:, ::-1])
            rec_flip = np.ascontiguousarray(rec_crop[:, ::-1])
            restored = correct_with_student(obs_flip, rec_flip, student_model, variant="right")
            final = rec_flip.copy()
            final[-copy_h:, :copy_w] = restored[-copy_h:, :copy_w]
            cleaned = arr.copy()
            paste = np.rint(final[:, ::-1]).clip(0, 255).astype(np.uint8)
            cleaned[hh - crop_h :, ww - crop_w :] = paste
        else:
            work = _shift_right_watermark(arr, getattr(detection, "shift", _RIGHT_SHIFT)) if right else arr
            cleaned = remove_watermark(
                work,
                denoise=denoise,
                strength=strength,
                jpeg_qtable=qtable,
                lama_model=lama_model,
                energy_cut=energy_cut,
                correction=correction,
                student_model=student_model,
                student_passes=student_passes,
            )
            if right:
                cleaned = np.roll(cleaned, -getattr(detection, "shift", _RIGHT_SHIFT), axis=1)
        save_output(cleaned, dst, image_format=image_format, quality=quality)
        return ProcessResult(src, dst, detection, changed=True)
    except Exception as exc:
        return ProcessResult(src, None, Detection(0.0, 0.0, False), changed=False, error=str(exc))
