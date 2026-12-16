"""Benchmark-labb: kör en matris av prompter × seeds × steg genom ComfyUI och mäter
tid, färgtrohet, skärpa, determinism och konsistens. Resultatet blir CSV + HTML-rapport.

    python -m comfybench.bench --out rapport --seeds 3 --steps 1 2
"""
from __future__ import annotations

import argparse
import csv
import html
import itertools
import statistics
from pathlib import Path

from . import metrics
from .client import ComfyClient
from .workflow import img2img, txt2img, validate

CASES = [
    # (namn, prompt, målfärg för produkten)
    ("rod_sneaker", "studio product photo of a red sneaker on a white background, soft light", "#c8102e"),
    ("bla_mugg", "product photo of a blue ceramic mug on a light wooden table", "#1f4e9c"),
    ("gron_flaska", "product photo of a green glass bottle, white seamless background", "#2e7d32"),
]
NEG = "blurry, lowres, text, watermark"


def run(out: Path, seeds: int, steps: list[int], base: str) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    c = ComfyClient(base)
    if not c.alive():
        raise SystemExit(f"ComfyUI svarar inte på {base}")
    rows = []
    for (name, prompt, color), step, seed in itertools.product(CASES, steps, range(seeds)):
        g = txt2img(prompt, NEG, seed=seed, steps=step, prefix=name)
        assert not validate(g), validate(g)
        imgs, secs = c.run(g)
        img = imgs[0]
        fn = f"{name}_s{step}_seed{seed}.png"
        img.save(out / fn)
        rows.append(dict(case=name, steps=step, seed=seed, seconds=round(secs, 2),
                         delta_e=round(metrics.color_delta_e(img, color), 1),
                         sharpness=round(metrics.sharpness(img), 1), ahash=metrics.ahash(img), file=fn))
    # Determinism: samma seed två gånger ska ge identisk bild.
    name, prompt, _ = CASES[0]
    a, _ = c.run(txt2img(prompt, NEG, seed=0, steps=steps[0], prefix="det"))
    b, _ = c.run(txt2img(prompt, NEG, seed=0, steps=steps[0], prefix="det"))
    det = metrics.ssim_gray(a[0], b[0])
    # Produkttrohet: variant av en genererad bild med lågt denoise ska ligga nära originalet.
    src = Image_open(out / rows[0]["file"])
    up = c.upload(src, "bench_src.png")
    var, _ = c.run(img2img(up, CASES[0][1], denoise=0.35, seed=1))
    var[0].save(out / "variant_denoise035.png")
    fidelity = metrics.ssim_gray(src, var[0])
    write_report(out, rows, det, fidelity)
    return rows


def Image_open(p: Path):
    from PIL import Image
    return Image.open(p).convert("RGB")


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for (case, step), grp in itertools.groupby(sorted(rows, key=lambda r: (r["case"], r["steps"])),
                                               key=lambda r: (r["case"], r["steps"])):
        grp = list(grp)
        hashes = [r["ahash"] for r in grp]
        spread = max((metrics.hamming(x, y) for x, y in itertools.combinations(hashes, 2)), default=0)
        out.append(dict(case=case, steps=step, n=len(grp),
                        sec_median=round(statistics.median(r["seconds"] for r in grp), 2),
                        delta_e_median=round(statistics.median(r["delta_e"] for r in grp), 1),
                        sharp_median=round(statistics.median(r["sharpness"] for r in grp), 1),
                        seed_spread_bits=spread))
    return out


def write_report(out: Path, rows: list[dict], det: float, fidelity: float) -> None:
    with open(out / "resultat.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = summarize(rows)
    th = "".join(f"<th>{k}</th>" for k in summ[0])
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>" for r in summ)
    imgs = "".join(f'<figure><img src="{r["file"]}" width="160"><figcaption>{r["file"]}<br>ΔE {r["delta_e"]}</figcaption></figure>' for r in rows)
    (out / "rapport.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>comfybench</title>
<style>body{{font-family:sans-serif;margin:2rem}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px}}
figure{{display:inline-block;margin:4px;font-size:11px}}</style>
<h1>comfybench – sd-turbo på CPU</h1>
<p>Determinism (samma seed två gånger, SSIM): <b>{det:.4f}</b>. Produkttrohet img2img denoise 0,35 (SSIM mot original): <b>{fidelity:.3f}</b>.</p>
<table><tr>{th}</tr>{tr}</table>{imgs}""", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rapport")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--base", default="http://127.0.0.1:8188")
    a = ap.parse_args()
    rows = run(Path(a.out), a.seeds, a.steps, a.base)
    for r in summarize(rows):
        print(r)
