"""Runs a benchmark matrix through ComfyUI and measures every image."""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

from . import metrics
from .client import ComfyClient, ComfyError
from .config import BenchConfig
from .report import Extras, Row, write
from .workflow import img2img, txt2img, validate

log = logging.getLogger("comfybench")


def _checked(graph: dict) -> dict:
    problems = validate(graph)
    if problems:
        raise ComfyError("invalid workflow: " + "; ".join(problems))
    return graph


def run(cfg: BenchConfig, client: ComfyClient, out: Path) -> tuple[list[Row], Extras]:
    out.mkdir(parents=True, exist_ok=True)
    if not client.alive():
        raise ComfyError(f"ComfyUI is not answering at {client.base}")

    rows: list[Row] = []
    total = len(cfg.cases) * len(cfg.steps) * len(cfg.seeds)
    for n, (case, steps, seed) in enumerate(itertools.product(cfg.cases, cfg.steps, cfg.seeds), 1):
        graph = _checked(txt2img(case.prompt, case.negative, seed=seed, steps=steps, width=cfg.width,
                                 height=cfg.height, ckpt=cfg.checkpoint, prefix=f"bench_{case.name}"))
        images, seconds = client.run(graph)
        img = images[0]
        file = f"{case.name}_s{steps}_seed{seed}.png"
        img.save(out / file)
        rows.append(Row(case.name, steps, seed, round(seconds, 2), round(metrics.color_delta_e(img, case.color), 1),
                        round(metrics.coverage(img), 3), round(metrics.sharpness(img), 1), metrics.ahash(img), file))
        log.info("%d/%d %s: %.1f s, ΔE %.1f", n, total, file, seconds, rows[-1].delta_e)

    # Determinism: the same seed twice should give the same image.
    first = cfg.cases[0]
    graph = _checked(txt2img(first.prompt, first.negative, seed=cfg.seeds[0], steps=cfg.steps[0], width=cfg.width,
                             height=cfg.height, ckpt=cfg.checkpoint, prefix="bench_determinism"))
    a, _ = client.run(graph)
    b, _ = client.run(graph)
    determinism = metrics.ssim_gray(a[0], b[0])

    # Product fidelity: a low-denoise variant should stay close to the original.
    source = a[0]
    name = client.upload(source, f"comfybench_{first.name}.png")
    variant, _ = client.run(_checked(img2img(name, first.prompt, first.negative, denoise=cfg.img2img_denoise,
                                             seed=1, ckpt=cfg.checkpoint, prefix="bench_variant")))
    variant[0].save(out / "variant.png")
    extras = Extras(round(determinism, 4), round(metrics.ssim_gray(source, variant[0]), 3), cfg.img2img_denoise)

    write(out, rows, extras)
    return rows, extras
