import json

import pytest

from comfybench.config import ConfigError, load, parse

GOOD = {"cases": [{"name": "red-sneaker", "prompt": "a red sneaker", "color": "#c8102e"}]}


def test_defaults():
    cfg = parse(GOOD)
    assert cfg.seeds == [0, 1] and cfg.steps == [1] and cfg.width == 512


def test_bundled_config_is_valid():
    assert len(load("bench.json").cases) == 3


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"cases": []}, "at least one case"),
        ({"cases": [{"name": "../../etc", "prompt": "x", "color": "#000000"}]}, "name"),
        ({"cases": [{"name": "a", "prompt": "", "color": "#000000"}]}, "prompt"),
        ({"cases": [{"name": "a", "prompt": "x", "color": "red"}]}, "color"),
        ({"cases": GOOD["cases"] * 2}, "unique"),
        ({"steps": [0]}, "steps"),
        ({"seeds": [-1]}, "seeds"),
        ({"width": 500}, "width"),
        ({"checkpoint": "../models/x.safetensors"}, "checkpoint"),
        ({"img2img_denoise": 1.5}, "denoise"),
    ],
)
def test_rejects_bad_config(patch, message):
    with pytest.raises(ConfigError, match=message):
        parse({**GOOD, **patch})


def test_broken_json_file(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{nope")
    with pytest.raises(ConfigError):
        load(p)


def test_round_trip_from_file(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({**GOOD, "seeds": [3]}))
    assert load(p).seeds == [3]


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load(tmp_path / "nope.json")


def test_cli_reports_errors_without_a_traceback(tmp_path, capsys):
    from comfybench.cli import main

    assert main(["run", "--config", str(tmp_path / "nope.json")]) == 2
    assert "error:" in capsys.readouterr().err
