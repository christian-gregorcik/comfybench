"""Kvalitetsmått för genererade produktbilder, i ren numpy.

- color_delta_e: hur långt bildens dominerande färg ligger från en målfärg (CIE76 ΔE i Lab).
  Under ~2 syns inte skillnaden, över ~10 är det en annan färg.
- sharpness: variansen av en Laplace-filtrering. Låg = suddig.
- ahash / hamming: perceptuell hash för att mäta konsistens mellan körningar och seeds.
- ssim_gray: strukturell likhet (global variant) mellan två bilder, 1.0 = identiska.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"ogiltig färg: {h}")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def dominant_color(img: Image.Image, k: int = 4, iters: int = 10, seed: int = 0,
                   min_saturation: float = 0.0) -> np.ndarray:
    """Dominerande färg via en liten k-means över nedskalade pixlar. Deterministisk.

    min_saturation > 0 hoppar över gråskala (vit studiobakgrund, skuggor), så att det är
    produktens färg som mäts och inte bakgrundens. Finns för få färgade pixlar används alla.
    """
    px = np.asarray(img.convert("RGB").resize((64, 64)), dtype=float).reshape(-1, 3)
    if min_saturation > 0:
        mx, mn = px.max(1), px.min(1)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
        colored = px[sat >= min_saturation]
        if len(colored) >= k * 10:
            px = colored
    rng = np.random.default_rng(seed)
    centers = px[rng.choice(len(px), k, replace=False)]
    for _ in range(iters):
        labels = np.argmin(((px[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        centers = np.array([px[labels == i].mean(0) if np.any(labels == i) else centers[i] for i in range(k)])
    counts = np.bincount(labels, minlength=k)
    return centers[np.argmax(counts)]


def color_delta_e(img: Image.Image, target_hex: str, min_saturation: float = 0.25) -> float:
    """ΔE mellan produktens färg (bakgrund bortfiltrerad) och målfärgen."""
    a = _srgb_to_lab(dominant_color(img, min_saturation=min_saturation)[None])[0]
    b = _srgb_to_lab(hex_to_rgb(target_hex)[None])[0]
    return float(np.linalg.norm(a - b))


def sharpness(img: Image.Image) -> float:
    g = np.asarray(img.convert("L"), dtype=float)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def ahash(img: Image.Image, size: int = 16) -> int:
    g = np.asarray(img.convert("L").resize((size, size)), dtype=float)
    bits = (g > g.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def ssim_gray(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("L").resize((256, 256)), dtype=float)
    y = np.asarray(b.convert("L").resize((256, 256)), dtype=float)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy, cov = x.var(), y.var(), ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))
