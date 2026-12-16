"""Körs bara när en ComfyUI-server svarar (COMFY_URL, standard 127.0.0.1:8188)."""
import os

import pytest

from comfybench import metrics
from comfybench.client import ComfyClient
from comfybench.workflow import txt2img

BASE = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
client = ComfyClient(BASE, timeout=900)
pytestmark = pytest.mark.skipif(not client.alive(), reason="ingen ComfyUI-server igång")


def test_same_seed_is_deterministic():
    g = txt2img("product photo of a red sneaker, white background", seed=3, steps=1, width=256, height=256)
    a, _ = client.run(g)
    b, _ = client.run(g)
    assert a[0].size == (256, 256)
    assert metrics.ssim_gray(a[0], b[0]) > 0.99
