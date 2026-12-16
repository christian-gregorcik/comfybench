"""Runs only when a real ComfyUI server answers (COMFY_URL, default 127.0.0.1:8188)."""

import os

import pytest

from comfybench import metrics
from comfybench.client import ComfyClient
from comfybench.workflow import txt2img

client = ComfyClient(os.environ.get("COMFY_URL", "http://127.0.0.1:8188"), timeout=900)
pytestmark = pytest.mark.skipif(not client.alive(), reason="no ComfyUI server running")


def test_same_seed_gives_the_same_image():
    g = txt2img("product photo of a red sneaker, white background", seed=3, steps=1, width=256, height=256)
    a, _ = client.run(g)
    b, _ = client.run(g)
    assert a[0].size == (256, 256)
    assert metrics.ssim_gray(a[0], b[0]) > 0.99
