import numpy as np
import pytest
from PIL import Image, ImageFilter

from comfybench import metrics


def solid(hexcol, size=64):
    return Image.new("RGB", (size, size), "#" + hexcol.lstrip("#"))


def product_on(background, product, size=100, box=30):
    img = solid(background, size)
    img.paste(solid(product, box), ((size - box) // 2, (size - box) // 2))
    return img


def test_delta_e_zero_for_same_colour():
    assert metrics.color_delta_e(solid("c8102e"), "#c8102e") < 0.5


def test_delta_e_large_for_other_colour():
    assert metrics.color_delta_e(solid("1f4e9c"), "#c8102e") > 40


def test_small_product_on_white_is_measured_not_the_background():
    assert metrics.color_delta_e(product_on("ffffff", "c8102e"), "#c8102e") < 3


def test_product_on_coloured_background_is_found():
    # A blue mug on a brown wooden table: the table fills the border, so the mask finds the mug.
    img = product_on("8b5a2b", "1f4e9c")
    assert metrics.color_delta_e(img, "#1f4e9c") < 3


def test_vignette_is_not_mistaken_for_the_product():
    # Regression: a light grey centre fading to darker edges, with a red shoe touching the right edge.
    # Comparing with the border colour picked the light centre (delta E 82 on a real sd-turbo image).
    size = 128
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2) / (size / 2)
    grey = (235 - 60 * r.clip(0, 1))[..., None].repeat(3, axis=2)
    px = grey.astype(np.uint8)
    px[40:90, 70:128] = (200, 20, 30)
    img = Image.fromarray(px)
    assert metrics.color_delta_e(img, "#c8141e") < 5


def test_product_in_a_corner_on_a_wooden_table():
    # Regression: a blue mug touching the top-left corner of a brown table. A rule based on how
    # much a colour touches the edge picked the table instead of the mug.
    rng = np.random.default_rng(3)
    brightness = 1 + rng.normal(0, 0.25, (128, 128, 1))  # wood grain: lighter and darker brown
    px = np.array([110.0, 75.0, 50.0]) * brightness
    px[:40, :45] = (95, 140, 185)
    img = Image.fromarray(px.clip(0, 255).astype(np.uint8))
    assert metrics.color_delta_e(img, "#5f8cb9") < 6
    assert 0.08 < metrics.coverage(img) < 0.14


def test_white_product_on_grey_falls_back_to_border_comparison():
    assert metrics.coverage(product_on("808080", "ffffff", box=50)) > 0.2


def test_coverage_reflects_product_size():
    assert metrics.coverage(product_on("ffffff", "c8102e", box=30)) == pytest.approx(0.09, abs=0.02)
    assert metrics.coverage(product_on("ffffff", "c8102e", box=80)) == pytest.approx(0.64, abs=0.03)
    assert metrics.coverage(solid("ffffff")) == 0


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


@pytest.mark.parametrize("bad", ["#fff", "red", ""])
def test_bad_hex_rejected(bad):
    with pytest.raises(ValueError):
        metrics.hex_to_rgb(bad)
