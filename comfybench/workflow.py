"""Builds and checks ComfyUI workflows in API format.

An API-format workflow is a dict {node_id: {"class_type": ..., "inputs": {...}}}, where a link
to another node's output is written as [node_id, output_index]. The graphs are built in code so
that prompt, seed, steps and size can be varied without hand-editing JSON.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent / "workflows"


@cache
def _template(name: str) -> dict:
    return json.loads((WORKFLOWS / f"{name}.json").read_text(encoding="utf-8"))


def load(name: str) -> dict:
    return copy.deepcopy(_template(name))


def validate(graph: dict) -> list[str]:
    """Returns a list of problems. Empty means every link points at a node that exists."""
    errors = []
    for nid, node in graph.items():
        if "class_type" not in node:
            errors.append(f"{nid}: missing class_type")
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int) and str(val[0]) not in graph:
                errors.append(f"{nid}.{key}: links to missing node {val[0]}")
    if not any(n.get("class_type") == "SaveImage" for n in graph.values()):
        errors.append("no SaveImage node, the workflow produces no output")
    return errors


def txt2img(prompt: str, negative: str = "", *, seed: int = 0, steps: int = 1, cfg: float = 1.0,
            width: int = 512, height: int = 512, ckpt: str = "sd_turbo.safetensors", prefix: str = "bench") -> dict:
    g = load("txt2img_turbo")
    g["1"]["inputs"]["ckpt_name"] = ckpt
    g["2"]["inputs"]["text"] = prompt
    g["3"]["inputs"]["text"] = negative
    g["4"]["inputs"].update(width=width, height=height)
    g["5"]["inputs"].update(seed=seed, steps=steps, cfg=cfg)
    g["7"]["inputs"]["filename_prefix"] = prefix
    return g


def img2img(image_name: str, prompt: str, negative: str = "", *, denoise: float = 0.5, seed: int = 0, steps: int = 2,
            ckpt: str = "sd_turbo.safetensors", prefix: str = "variant") -> dict:
    """A variant of an existing image. Lower denoise stays closer to the original."""
    if not 0 < denoise <= 1:
        raise ValueError("denoise must be in (0, 1]")
    g = load("img2img_turbo")
    g["1"]["inputs"]["ckpt_name"] = ckpt
    g["2"]["inputs"]["text"] = prompt
    g["3"]["inputs"]["text"] = negative
    g["8"]["inputs"]["image"] = image_name
    g["5"]["inputs"].update(seed=seed, steps=steps, denoise=denoise)
    g["7"]["inputs"]["filename_prefix"] = prefix
    return g
