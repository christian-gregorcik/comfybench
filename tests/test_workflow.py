import pytest

from comfybench.workflow import WORKFLOWS, img2img, load, txt2img, validate


@pytest.mark.parametrize("name", [f.stem for f in WORKFLOWS.glob("*.json")])
def test_bundled_workflows_are_valid(name):
    assert validate(load(name)) == []


def test_txt2img_sets_parameters_without_touching_the_template():
    g = txt2img("röd sko", seed=7, steps=2, width=256, height=384)
    assert g["2"]["inputs"]["text"] == "röd sko"
    assert (g["5"]["inputs"]["seed"], g["5"]["inputs"]["steps"]) == (7, 2)
    assert (g["4"]["inputs"]["width"], g["4"]["inputs"]["height"]) == (256, 384)
    assert load("txt2img_turbo")["2"]["inputs"]["text"] == ""


def test_validate_catches_broken_link_and_missing_output():
    g = txt2img("x")
    g["6"]["inputs"]["samples"] = ["99", 0]
    del g["7"]
    errors = validate(g)
    assert any("99" in e for e in errors) and any("SaveImage" in e for e in errors)


def test_img2img_denoise_range():
    assert img2img("a.png", "x", denoise=0.3)["5"]["inputs"]["denoise"] == 0.3
    with pytest.raises(ValueError):
        img2img("a.png", "x", denoise=0)
