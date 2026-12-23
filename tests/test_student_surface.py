"""Regression tests for the component-wise data-fitted surface correction."""
import sys
import numpy as np
import pytest

sys.path.insert(0, str(__file__).rsplit("/tests/", 1)[0])

from jm_watermark_remover.student import smooth_surface_correction
from jm_watermark_remover.core import template


def _make_flat_pair(noise_inside=4.0, noise_outside=0.4, seed=0):
    """Gray left / white right panel split by a vertical black edge."""
    rng = np.random.default_rng(seed)
    img = np.zeros((112, 256, 3), np.float32)
    img[:, :128] = 130.0
    img[:, 128:] = 250.0
    img[:, 126:130] = 15.0  # hard black separator
    roi = np.zeros((112, 256), bool)
    t = template()
    roi[-70:, :230] = t.alpha > 0.02
    noise = rng.normal(0, noise_outside, img.shape[:2])
    noise[roi] = rng.normal(0, noise_inside, int(roi.sum()))
    img += noise[..., None]
    return np.clip(img, 0, 255).astype(np.float32)


def test_clean_uncompressed_input_is_untouched():
    # Without compression residue the necessity gate must keep the surface
    # essentially identical: there is nothing to remove.
    img = _make_flat_pair(noise_inside=0.4, noise_outside=0.35)
    out = smooth_surface_correction(img, img)
    assert np.abs(out - img).max() < 0.5


def test_compressed_flat_colors_are_preserved_not_blended():
    # The classic failure of pure inpainting was averaging the gray and white
    # panels into a muddy mid-tone.  Data-fitted diffusion must keep each
    # region's mean while reducing noise.
    img = _make_flat_pair()
    out = smooth_surface_correction(img, img)
    left_in, left_out = img[-60:, 20:110].mean(), out[-60:, 20:110].mean()
    right_in, right_out = img[-60:, 150:220].mean(), out[-60:, 150:220].mean()
    assert abs(left_out - left_in) < 6.0
    assert abs(right_out - right_in) < 6.0
    # noise reduction inside the flat gray area
    assert out[-60:, 20:110].std() < img[-60:, 20:110].std()


def test_surface_output_is_finite_and_shaped():
    rng = np.random.default_rng(3)
    img = np.clip(rng.normal(128, 40, (112, 256, 3)), 0, 255).astype(np.float32)
    out = smooth_surface_correction(img, img)
    assert out.shape == img.shape
    assert np.isfinite(out).all()
