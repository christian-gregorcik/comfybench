import numpy as np
import pytest
from PIL import Image, ImageFilter

from comfybench import metrics


def solid(hexcol, size=64):
    return Image.new("RGB", (size, size), "#" + hexcol.lstrip("#"))


def test_delta_e_zero_for_same_color():
    assert metrics.color_delta_e(solid("c8102e"), "#c8102e") < 0.5


def test_delta_e_large_for_other_color():
    assert metrics.color_delta_e(solid("1f4e9c"), "#c8102e") > 40


def test_dominant_color_ignores_minority():
    img = solid("ffffff", 100)
    img.paste(solid("c8102e", 30), (0, 0))  # 9 % röd, resten vit
    assert np.allclose(metrics.dominant_color(img), [255, 255, 255], atol=2)


def test_sharpness_drops_when_blurred():
    rng = np.random.default_rng(1)
    noisy = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    assert metrics.sharpness(noisy.filter(ImageFilter.GaussianBlur(3))) < metrics.sharpness(noisy) / 10


def test_hash_identical_and_different():
    a = Image.linear_gradient("L").convert("RGB")
    b = a.transpose(Image.Transpose.ROTATE_90)
    assert metrics.hamming(metrics.ahash(a), metrics.ahash(a)) == 0
    assert metrics.hamming(metrics.ahash(a), metrics.ahash(b)) > 50


def test_ssim_bounds():
    a = Image.linear_gradient("L").convert("RGB")
    assert metrics.ssim_gray(a, a) == pytest.approx(1.0)
    assert metrics.ssim_gray(a, a.transpose(Image.Transpose.FLIP_TOP_BOTTOM)) < 0.5


def test_bad_hex_rejected():
    with pytest.raises(ValueError):
        metrics.hex_to_rgb("#fff")


def test_product_color_ignores_white_background():
    img = solid("ffffff", 100)
    img.paste(solid("c8102e", 30), (35, 35))  # liten röd produkt på vit bakgrund
    assert metrics.color_delta_e(img, "#c8102e") < 3
    assert np.allclose(metrics.dominant_color(img), [255, 255, 255], atol=2)
