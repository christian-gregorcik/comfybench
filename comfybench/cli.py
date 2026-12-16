"""Command line: `comfybench run`, `comfybench check`."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .client import ComfyClient, ComfyError
from .config import ConfigError, load
from .report import summarize
from .runner import run
from .workflow import WORKFLOWS, load as load_workflow, validate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="comfybench", description="Benchmark ComfyUI workflows for product images.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a benchmark matrix")
    r.add_argument("--config", default="bench.json")
    r.add_argument("--out", default="report")
    r.add_argument("--server", default="http://127.0.0.1:8188")
    r.add_argument("--timeout", type=float, default=900, help="seconds to wait for one image")

    sub.add_parser("check", help="validate the bundled workflows")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "check":
        bad = 0
        for f in sorted(WORKFLOWS.glob("*.json")):
            problems = validate(load_workflow(f.stem))
            print(f"{f.name}: {'ok' if not problems else '; '.join(problems)}")
            bad += bool(problems)
        return 1 if bad else 0

    try:
        cfg = load(args.config)
        rows, extras = run(cfg, ComfyClient(args.server, timeout=args.timeout), Path(args.out))
    except (ConfigError, ComfyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    for s in summarize(rows):
        print(s)
    print(f"determinism SSIM {extras.determinism_ssim}, img2img SSIM {extras.img2img_ssim}")
    print(f"report: {Path(args.out) / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
