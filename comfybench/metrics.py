"""Quality metrics for generated product images, in plain numpy.

- product_mask: finds the product among the colourful pixels, so vignettes and coloured tables
  don't get measured instead of the product.
- color_delta_e: CIE76 colour difference between the product's dominant colour and a target.
  Below ~2 the difference is invisible, above ~10 it reads as a different colour.
- coverage: how much of the frame the product fills. Catches compositions where the background
  takes over.
- sharpness: variance of the Laplacian. Low means blurry.
- ahash / hamming: perceptual hash to compare compositions across seeds.
- ssim_gray: structural similarity (global form), 1.0 means identical.
"""

from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image

_WORK_SIZE = 128


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"not a hex colour: {h!r}")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def _pixels(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB").resize((_WORK_SIZE, _WORK_SIZE)), dtype=float)


def _border_band(size: int, width: int) -> np.ndarray:
    band = np.zeros((size, size), dtype=bool)
    band[:width], band[-width:], band[:, :width], band[:, -width:] = True, True, True, True
    return band


def _kmeans(pixels: np.ndarray, k: int, iters: int = 10, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Small deterministic k-means. Returns (label per pixel, cluster centers)."""
    k = min(k, len(pixels))
    rng = np.random.default_rng(seed)
    centers = pixels[rng.choice(len(pixels), k, replace=False)]
    for _ in range(iters):
        labels = np.argmin(((pixels[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        centers = np.array([pixels[labels == i].mean(0) if np.any(labels == i) else centers[i] for i in range(k)])
    return labels, centers


def _background_mask(px: np.ndarray, threshold: float = 40.0, border: int = 4) -> np.ndarray:
    """Pixels that differ clearly from the border's median colour. Fallback for grey products."""
    edge = px[_border_band(px.shape[0], border)]
    return np.linalg.norm(px - np.median(edge, axis=0), axis=-1) > threshold


def product_mask(img: Image.Image, min_saturation: float = 0.25, min_pixels: int = 50, border: int = 4) -> np.ndarray:
    """Boolean mask (work size) of the pixels that make up the product.

    Studio shots often have a vignette, so "differs from the border colour" mistakes a lighter
    centre for the product. Instead the colourful pixels are clustered, and clusters with a similar
    hue are merged into groups, so light and dark wood is one group and so is a product in light
    and shadow. If one group covers most of the image edge it is a coloured background (a table
    under a mug) and the product is the largest of the other groups; otherwise the product is the
    largest group. Grey or white products have no colourful pixels and fall back to comparing
    with the border.
    """
    px = _pixels(img)
    hi, lo = px.max(-1), px.min(-1)
    colourful = ((hi - lo) / np.maximum(hi, 1) >= min_saturation) & (hi >= 40)
    if colourful.sum() < min_pixels:
        return _background_mask(px, border=border)

    labels, centers = _kmeans(px[colourful], k=5)
    group_of_cluster = _merge_by_hue(centers, max_degrees=25)
    groups = np.full(px.shape[:2], -1)
    groups[colourful] = group_of_cluster[labels]

    sizes = np.bincount(groups[colourful])
    candidates = [g for g in np.argsort(sizes)[::-1] if sizes[g] >= min_pixels]
    # A coloured background shows up as one group owning most of the colourful edge pixels. With a
    # white or grey backdrop few edge pixels are colourful at all, and nothing counts as background.
    edge = groups[_border_band(px.shape[0], border)]
    colourful_edge = edge[edge >= 0]
    background = None
    if colourful_edge.size >= 0.25 * edge.size:
        background = next((g for g in candidates if (colourful_edge == g).mean() > 0.5), None)
    others = [g for g in candidates if g != background]
    chosen = others[0] if others else candidates[0]
    return groups == chosen


def _merge_by_hue(centers: np.ndarray, max_degrees: float) -> np.ndarray:
    """Maps each cluster to a group id; clusters whose hues are within max_degrees share a group."""
    hues = np.array([colorsys.rgb_to_hsv(*(c / 255.0))[0] * 360 for c in centers])
    group = np.arange(len(centers))
    for i in range(len(centers)):
        for j in range(i):
            diff = abs(hues[i] - hues[j])
            if min(diff, 360 - diff) < max_degrees:
                group[group == group[i]] = group[j]
    _, compact = np.unique(group, return_inverse=True)
    return compact


def coverage(img: Image.Image) -> float:
    """Share of the frame taken by the product."""
    return float(product_mask(img).mean())


def product_color(img: Image.Image) -> np.ndarray:
    px = _pixels(img)
    mask = product_mask(img)
    return px[mask].mean(axis=0) if mask.any() else px.reshape(-1, 3).mean(axis=0)


def color_delta_e(img: Image.Image, target_hex: str) -> float:
    a = _srgb_to_lab(product_color(img)[None])[0]
    b = _srgb_to_lab(hex_to_rgb(target_hex)[None])[0]
    return float(np.linalg.norm(a - b))


def sharpness(img: Image.Image) -> float:
    g = np.asarray(img.convert("L"), dtype=float)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def ahash(img: Image.Image, size: int = 16) -> int:
    g = np.asarray(img.convert("L").resize((size, size)), dtype=float)
    return int("".join("1" if b else "0" for b in (g > g.mean()).flatten()), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def ssim_gray(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("L").resize((256, 256)), dtype=float)
    y = np.asarray(b.convert("L").resize((256, 256)), dtype=float)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (x.var() + y.var() + c2)))
