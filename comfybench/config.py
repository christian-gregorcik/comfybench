"""Benchmark configuration: which prompts to run, with which seeds, steps and size."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .metrics import hex_to_rgb

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    name: str  # used in file names, so it is restricted to [a-z0-9_-]
    prompt: str
    color: str  # the product's colour, e.g. "#c8102e"
    negative: str = ""


@dataclass(frozen=True)
class BenchConfig:
    cases: list[Case]
    seeds: list[int] = field(default_factory=lambda: [0, 1])
    steps: list[int] = field(default_factory=lambda: [1])
    width: int = 512
    height: int = 512
    checkpoint: str = "sd_turbo.safetensors"
    img2img_denoise: float = 0.35


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def parse(data: dict) -> BenchConfig:
    _require(isinstance(data, dict), "config must be a JSON object")
    raw_cases = data.get("cases")
    _require(isinstance(raw_cases, list) and raw_cases, "config needs at least one case")

    cases = []
    for i, c in enumerate(raw_cases):
        _require(isinstance(c, dict), f"cases[{i}] must be an object")
        name = c.get("name", "")
        _require(isinstance(name, str) and bool(_SLUG.match(name)), f"cases[{i}].name must match [a-z0-9_-], max 48 chars")
        prompt = c.get("prompt", "")
        _require(isinstance(prompt, str) and 0 < len(prompt) <= 1000, f"cases[{i}].prompt must be 1-1000 chars")
        try:
            hex_to_rgb(c.get("color", ""))
        except (ValueError, AttributeError):
            raise ConfigError(f"cases[{i}].color must be a hex colour like #c8102e") from None
        cases.append(Case(name, prompt, c["color"], str(c.get("negative", ""))))
    _require(len({c.name for c in cases}) == len(cases), "case names must be unique")

    seeds = data.get("seeds", [0, 1])
    steps = data.get("steps", [1])
    _require(all(isinstance(s, int) and 0 <= s < 2**32 for s in seeds) and seeds, "seeds must be non-negative integers")
    _require(all(isinstance(s, int) and 1 <= s <= 50 for s in steps) and steps, "steps must be 1-50")

    width, height = data.get("width", 512), data.get("height", 512)
    for v, n in ((width, "width"), (height, "height")):
        _require(isinstance(v, int) and 64 <= v <= 2048 and v % 8 == 0, f"{n} must be a multiple of 8 between 64 and 2048")

    ckpt = data.get("checkpoint", "sd_turbo.safetensors")
    _require(isinstance(ckpt, str) and "/" not in ckpt and "\\" not in ckpt and ".." not in ckpt, "checkpoint must be a plain file name")

    denoise = data.get("img2img_denoise", 0.35)
    _require(isinstance(denoise, (int, float)) and 0 < denoise <= 1, "img2img_denoise must be in (0, 1]")

    return BenchConfig(cases, list(seeds), list(steps), width, height, ckpt, float(denoise))


def load(path: str | Path) -> BenchConfig:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path}: not valid JSON ({e})") from None
    return parse(data)
