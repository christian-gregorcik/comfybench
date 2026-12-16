import pytest
from PIL import Image

from comfybench.client import ComfyClient, ComfyError
from comfybench.config import parse
from comfybench.runner import run
from comfybench.workflow import txt2img

CFG = parse({
    "seeds": [0, 1],
    "steps": [1],
    "width": 64,
    "height": 64,
    "cases": [{"name": "red-box", "prompt": "a red box", "color": "#c8102e"}],
})


def test_run_returns_images_and_time(fake_comfy):
    images, seconds = ComfyClient(fake_comfy.url).run(txt2img("x", seed=3))
    assert images[0].size == (64, 64) and seconds >= 0


def test_rejected_workflow_explains_why(fake_comfy):
    fake_comfy.reject_workflow = True
    with pytest.raises(ComfyError, match="seed out of range"):
        ComfyClient(fake_comfy.url).run(txt2img("x"))


def test_failed_execution_is_an_error(fake_comfy):
    fake_comfy.fail_execution = True
    with pytest.raises(ComfyError, match="execution failed"):
        ComfyClient(fake_comfy.url).run(txt2img("x"))


def test_unreachable_server():
    client = ComfyClient("http://127.0.0.1:9", request_timeout=1)
    assert not client.alive()
    with pytest.raises(ComfyError, match="cannot reach"):
        client.submit({})


def test_only_http_urls():
    with pytest.raises(ValueError):
        ComfyClient("file:///etc/passwd")


def test_upload_rejects_path_tricks(fake_comfy):
    client = ComfyClient(fake_comfy.url)
    with pytest.raises(ValueError):
        client.upload(Image.new("RGB", (8, 8)), "../evil.png")
    assert client.upload(Image.new("RGB", (8, 8)), "ok_name.png") == "ok_name.png"


def test_runner_end_to_end(fake_comfy, tmp_path):
    rows, extras = run(CFG, ComfyClient(fake_comfy.url), tmp_path)
    assert [r.file for r in rows] == ["red-box_s1_seed0.png", "red-box_s1_seed1.png"]
    assert all(r.delta_e < 5 for r in rows)
    assert all(0.2 < r.coverage < 0.3 for r in rows)  # a 32x32 product in a 64x64 frame
    assert extras.determinism_ssim == pytest.approx(1.0)
    assert fake_comfy.uploads == ["comfybench_red-box.png"]
    assert (tmp_path / "results.csv").exists()
    html = (tmp_path / "report.html").read_text()
    assert "red-box_s1_seed0.png" in html


def test_runner_needs_a_server(tmp_path):
    with pytest.raises(ComfyError, match="not answering"):
        run(CFG, ComfyClient("http://127.0.0.1:9", request_timeout=1), tmp_path)
