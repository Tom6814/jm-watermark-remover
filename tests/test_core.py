import numpy as np

from jm_watermark_remover.core import _correction_crop, _paste_correction_crop, adaptive_lama_weight, detect_watermark, inverse_alpha_adaptive, random_aware_lama_mask, remove_watermark, spectral_maps, oscillation_maps, template


def synthetic(background_value=32, shape=(320, 480), passes=1):
    base = np.zeros(shape + (3,), dtype=np.float32)
    base[:] = background_value
    xgrad = np.linspace(0, 40, shape[1], dtype=np.float32)[None, :, None]
    base += xgrad

    t = template()
    h, w = shape
    th, tw = t.shape
    marked = base.copy()
    roi = marked[h - th : h, :tw]
    for _ in range(passes):
        roi = roi * (1 - t.alpha[..., None]) + t.color * t.alpha[..., None]
    marked[h - th : h, :tw] = roi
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


def test_adaptive_inverse_detects_double_watermark():
    original, marked = synthetic(passes=2)
    recovered, passes = inverse_alpha_adaptive(marked)
    assert passes == 2
    assert detect_watermark(np.rint(recovered).clip(0, 255).astype(np.uint8)).score < 0.2
    t = template()
    th, tw = t.shape
    diff = recovered[-th:, :tw] - original[-th:, :tw].astype(np.float32)
    assert np.mean(np.abs(diff)) < 1.0


def test_spectral_feature_shapes_and_ranges():
    gray = np.random.default_rng(1).normal(128, 8, (70, 230)).astype(np.float32)
    peaks, energy = spectral_maps(gray)
    assert peaks.shape == (70, 230)
    assert energy.shape == (70, 230)
    assert np.isfinite(peaks).all()
    assert np.isfinite(energy).all()
    assert energy.min() >= 0


def test_periodic_detail_gets_more_inverse_protection_than_random_noise():
    yy, xx = np.indices((70, 230))
    random = np.random.default_rng(2).normal(128, 10, (70, 230)).astype(np.float32)
    periodic = (128 + 55 * np.sin(xx * 1.7 + yy * 0.4)).astype(np.float32)
    rw, rp, re = adaptive_lama_weight(np.repeat(random[..., None], 3, axis=2))
    pw, pp, pe = adaptive_lama_weight(np.repeat(periodic[..., None], 3, axis=2))
    assert rw.mean() > pw.mean()
    assert pe.mean() > re.mean()

    mask = random_aware_lama_mask(rw, rp)
    assert mask.shape == template().shape
    assert set(np.unique(mask)).issubset({0, 1})


def test_low_contrast_checkerboard_oscillation_is_detected():
    yy, xx = np.indices((70, 230))
    checker = (128 + 8 * ((xx + yy) % 3 == 0) - 3 * ((xx + yy) % 3 != 0)).astype(np.float32)
    random = np.random.default_rng(4).normal(128, 8, (70, 230)).astype(np.float32)
    assert oscillation_maps(checker).mean() > 0.25
    assert oscillation_maps(random).mean() < 0.1


def test_correction_crop_reflects_short_and_narrow_images():
    arr = np.arange(95 * 240 * 3, dtype=np.uint8).reshape(95, 240, 3)
    crop, crop_h, crop_w, pad_top = _correction_crop(arr)
    assert crop.shape == (112, 256, 3)
    assert (crop_h, crop_w) == (95, 240)
    assert pad_top == 17
    np.testing.assert_array_equal(crop[pad_top:, :crop_w], arr)
    restored = _paste_correction_crop(arr.astype(np.float32), crop.astype(np.float32), crop_h, crop_w, pad_top)
    assert restored.shape == arr.shape
    np.testing.assert_allclose(restored, arr.astype(np.float32))
