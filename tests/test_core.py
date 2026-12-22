import numpy as np

from jm_watermark_remover.core import detect_watermark, remove_watermark, template


def synthetic(background_value=32, shape=(320, 480)):
    base = np.zeros(shape + (3,), dtype=np.float32)
    base[:] = background_value
    xgrad = np.linspace(0, 40, shape[1], dtype=np.float32)[None, :, None]
    base += xgrad

    t = template()
    h, w = shape
    th, tw = t.shape
    marked = base.copy()
    roi = marked[h - th : h, :tw]
    marked[h - th : h, :tw] = roi * (1 - t.alpha[..., None]) + t.color * t.alpha[..., None]
    return (
        np.rint(base).clip(0, 255).astype(np.uint8),
        np.rint(marked).clip(0, 255).astype(np.uint8),
    )


def test_detects_synthetic_watermark():
    _, marked = synthetic()
    d = detect_watermark(marked)
    assert d.score > 0.75
    assert d.watermarked


def test_inverse_is_near_exact_without_compression():
    original, marked = synthetic()
    clean = remove_watermark(marked, denoise="none")
    t = template()
    th, tw = t.shape
    diff = clean[-th:, :tw].astype(np.int16) - original[-th:, :tw].astype(np.int16)
    assert np.mean(np.abs(diff)) < 1.0
    assert np.max(np.abs(diff)) <= 3


def test_no_watermark_scores_low_on_noiseless_flat_image():
    arr = np.full((200, 300, 3), 180, dtype=np.uint8)
    assert detect_watermark(arr).score == 0
