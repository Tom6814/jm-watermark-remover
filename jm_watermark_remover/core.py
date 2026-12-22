from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
import shutil

import bm3d
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import dctn, idctn

TEMPLATE_WIDTH = 230
TEMPLATE_HEIGHT = 70
DEFAULT_THRESHOLD = 0.30
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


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
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def watermark_roi(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    th, tw = template().shape
    if h < th or w < tw:
        raise ValueError(f"image too small for watermark ROI: {w}x{h}")
    return arr[h - th : h, 0:tw]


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


def inverse_alpha(arr: np.ndarray) -> np.ndarray:
    """Undo observed = original*(1-a)+watermark*a in the fixed ROI."""
    t = template()
    out = arr.astype(np.float32).copy()
    roi = watermark_roi(out).astype(np.float32)
    alpha = t.alpha[..., None]
    color = t.color
    recovered = (roi - alpha * color) / np.maximum(1.0 - alpha, 1e-5)
    h, w = arr.shape[:2]
    th, tw = t.shape
    out[h - th : h, 0:tw] = np.clip(recovered, 0, 255)
    return out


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
    filled = cv2.inpaint(base, mask, 8, cv2.INPAINT_TELEA)
    smooth = cv2.fastNlMeansDenoisingColored(filled, None, 15, 15, 7, 21).astype(np.float32)
    return ndimage.gaussian_filter(smooth, (3.0, 3.0, 0))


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
    denoise: str = "bm3d",
    strength: float = 9.0,
    jpeg_qtable: np.ndarray | None = None,
) -> np.ndarray:
    t = template()
    out = arr.copy()
    h, w = arr.shape[:2]
    th, tw = t.shape
    recovered = inverse_alpha(arr)
    if jpeg_qtable is not None:
        recovered = project_jpeg_luma(recovered, jpeg_qtable)
    cleaned = denoise_recovered_roi(watermark_roi(recovered), mode=denoise, strength=strength)
    out[h - th : h, 0:tw] = cleaned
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
    denoise: str = "bm3d",
    strength: float = 9.0,
    copy_unmarked: bool = True,
    image_format: str = "png",
    quality: int = 95,
    jpeg_project: bool = True,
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
        cleaned = remove_watermark(arr, denoise=denoise, strength=strength, jpeg_qtable=qtable)
        save_output(cleaned, dst, image_format=image_format, quality=quality)
        return ProcessResult(src, dst, detection, changed=True)
    except Exception as exc:
        return ProcessResult(src, None, Detection(0.0, 0.0, False), changed=False, error=str(exc))
