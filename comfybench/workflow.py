"""Bygger och validerar ComfyUI-arbetsflöden i API-format.

Ett arbetsflöde i API-format är en dict {nod_id: {"class_type": ..., "inputs": {...}}}, där en
länk skrivs som [nod_id, utgångsindex]. Här byggs graferna i kod så att parametrar (prompt, seed,
steg, storlek, denoise) går att variera i ett benchmark utan att handredigera JSON.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parent.parent / "workflows"


def load(name: str) -> dict:
    return json.loads((WORKFLOWS / f"{name}.json").read_text(encoding="utf-8"))


def validate(graph: dict) -> list[str]:
    """Returnerar en lista med fel. Tom lista betyder att alla länkar pekar på noder som finns."""
    errors = []
    for nid, node in graph.items():
        if "class_type" not in node:
            errors.append(f"{nid}: saknar class_type")
        for key, val in node.get("inputs", {}).items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int):
                if str(val[0]) not in graph:
                    errors.append(f"{nid}.{key}: länkar till nod {val[0]} som saknas")
    if not any(n.get("class_type") == "SaveImage" for n in graph.values()):
        errors.append("ingen SaveImage-nod: arbetsflödet ger ingen utdata")
    return errors


def txt2img(prompt: str, negative: str = "", seed: int = 0, steps: int = 1, cfg: float = 1.0,
            width: int = 512, height: int = 512, ckpt: str = "sd_turbo.safetensors",
            prefix: str = "bench") -> dict:
    g = copy.deepcopy(load("txt2img_turbo"))
    g["1"]["inputs"]["ckpt_name"] = ckpt
    g["2"]["inputs"]["text"] = prompt
    g["3"]["inputs"]["text"] = negative
    g["4"]["inputs"].update(width=width, height=height)
    g["5"]["inputs"].update(seed=seed, steps=steps, cfg=cfg)
    g["7"]["inputs"]["filename_prefix"] = prefix
    return g


def img2img(image_name: str, prompt: str, denoise: float = 0.5, seed: int = 0, steps: int = 2,
            ckpt: str = "sd_turbo.safetensors", prefix: str = "variant") -> dict:
    """Variant av en befintlig produktbild. Lägre denoise = närmare originalet."""
    if not 0 < denoise <= 1:
        raise ValueError("denoise måste ligga i (0, 1]")
    g = copy.deepcopy(load("img2img_turbo"))
    g["1"]["inputs"]["ckpt_name"] = ckpt
    g["2"]["inputs"]["text"] = prompt
    g["8"]["inputs"]["image"] = image_name
    g["5"]["inputs"].update(seed=seed, steps=steps, denoise=denoise)
    g["7"]["inputs"]["filename_prefix"] = prefix
    return g
