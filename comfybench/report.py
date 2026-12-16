"""Writes benchmark results as CSV and a self-contained HTML page."""

from __future__ import annotations

import csv
import html
import itertools
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from . import metrics


@dataclass
class Row:
    case: str
    steps: int
    seed: int
    seconds: float
    delta_e: float
    coverage: float
    sharpness: float
    ahash: int
    file: str


@dataclass
class Extras:
    determinism_ssim: float
    img2img_ssim: float
    img2img_denoise: float


def summarize(rows: list[Row]) -> list[dict]:
    out = []
    key = lambda r: (r.case, r.steps)  # noqa: E731
    for (case, steps), group in itertools.groupby(sorted(rows, key=key), key=key):
        group = list(group)
        spread = max((metrics.hamming(a.ahash, b.ahash) for a, b in itertools.combinations(group, 2)), default=0)
        out.append({
            "case": case,
            "steps": steps,
            "images": len(group),
            "sec_median": round(statistics.median(r.seconds for r in group), 1),
            "delta_e_median": round(statistics.median(r.delta_e for r in group), 1),
            "coverage_median": round(statistics.median(r.coverage for r in group), 2),
            "sharpness_median": round(statistics.median(r.sharpness for r in group)),
            "seed_spread_bits": spread,
        })
    return out


def write(out: Path, rows: list[Row], extras: Extras, title: str = "comfybench") -> None:
    if not rows:
        raise ValueError("no results to write")
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)

    e = html.escape
    summary = summarize(rows)
    head = "".join(f"<th>{e(k)}</th>" for k in summary[0])
    body = "".join("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in s.values()) + "</tr>" for s in summary)
    figures = "".join(
        f'<figure><img src="{e(r.file, quote=True)}" width="160" alt="{e(r.case)}">'
        f"<figcaption>{e(r.file)}<br>ΔE {r.delta_e} · täckning {r.coverage:.0%}</figcaption></figure>"
        for r in rows
    )
    (out / "report.html").write_text(
        f"""<!doctype html><html lang="sv"><meta charset="utf-8"><title>{e(title)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}}figure{{display:inline-block;margin:4px;font-size:11px}}</style>
<h1>{e(title)}</h1>
<p>Samma seed två gånger (SSIM): <b>{extras.determinism_ssim:.4f}</b>.
img2img med denoise {extras.img2img_denoise}: SSIM mot originalet <b>{extras.img2img_ssim:.3f}</b>.</p>
<table><tr>{head}</tr>{body}</table>
{figures}
</html>
""",
        encoding="utf-8",
    )
