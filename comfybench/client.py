"""Minimal klient mot ComfyUI:s HTTP-API: skicka ett arbetsflöde, vänta, hämta bilderna."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
import uuid

from PIL import Image


class ComfyError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, base: str = "http://127.0.0.1:8188", timeout: float = 600):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    def _req(self, path: str, data: dict | None = None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(self.base + path, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def alive(self) -> bool:
        try:
            self._req("/system_stats")
            return True
        except OSError:
            return False

    def submit(self, graph: dict) -> str:
        try:
            res = json.loads(self._req("/prompt", {"prompt": graph, "client_id": self.client_id}))
        except urllib.error.HTTPError as e:  # ComfyUI svarar 400 med nodfel som JSON
            raise ComfyError(e.read().decode(errors="replace")[:500]) from e
        if res.get("node_errors"):
            raise ComfyError(json.dumps(res["node_errors"])[:500])
        return res["prompt_id"]

    def wait(self, prompt_id: str, poll: float = 0.5) -> dict:
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.timeout:
            hist = json.loads(self._req(f"/history/{prompt_id}"))
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(json.dumps(status.get("messages", []))[:500])
                return entry
            time.sleep(poll)
        raise ComfyError(f"tidsgräns efter {self.timeout} s")

    def images(self, entry: dict) -> list[Image.Image]:
        out = []
        for node in entry.get("outputs", {}).values():
            for im in node.get("images", []):
                q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]})
                out.append(Image.open(io.BytesIO(self._req("/view?" + q))).convert("RGB"))
        return out

    def run(self, graph: dict) -> tuple[list[Image.Image], float]:
        t0 = time.monotonic()
        entry = self.wait(self.submit(graph))
        return self.images(entry), time.monotonic() - t0

    def upload(self, img: Image.Image, name: str) -> str:
        """Laddar upp en bild till ComfyUI:s input-mapp (multipart) och returnerar filnamnet."""
        buf = io.BytesIO(); img.save(buf, "PNG")
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + buf.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(self.base + "/upload/image", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["name"]
