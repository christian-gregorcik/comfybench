"""Small client for ComfyUI's HTTP API: queue a workflow, wait for it, fetch the images."""

from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from PIL import Image

_SAFE_UPLOAD = re.compile(r"^[A-Za-z0-9_.-]{1,64}\.png$")


class ComfyError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, base: str = "http://127.0.0.1:8188", timeout: float = 600, request_timeout: float = 60):
        parts = urllib.parse.urlsplit(base)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError(f"not an http(s) URL: {base!r}")
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.request_timeout = request_timeout
        self.client_id = uuid.uuid4().hex

    def _request(self, path: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
        req = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            # ComfyUI explains rejected workflows in the body, e.g. which node input is invalid.
            raise ComfyError(f"{path}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ComfyError(f"{path}: cannot reach ComfyUI at {self.base} ({e})") from None

    def _json(self, path: str, payload: dict | None = None):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if body else None
        return json.loads(self._request(path, body, headers))

    def alive(self) -> bool:
        try:
            self._json("/system_stats")
            return True
        except ComfyError:
            return False

    def submit(self, graph: dict) -> str:
        res = self._json("/prompt", {"prompt": graph, "client_id": self.client_id})
        if res.get("node_errors"):
            raise ComfyError(f"workflow rejected: {json.dumps(res['node_errors'])[:500]}")
        return res["prompt_id"]

    def wait(self, prompt_id: str, poll: float = 0.5) -> dict:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            history = self._json(f"/history/{urllib.parse.quote(prompt_id)}")
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(f"execution failed: {json.dumps(status.get('messages', []))[:500]}")
                if status.get("completed", True):
                    return entry
            time.sleep(poll)
        raise ComfyError(f"gave up after {self.timeout:.0f} s waiting for {prompt_id}")

    def images(self, entry: dict) -> list[Image.Image]:
        out = []
        for node in entry.get("outputs", {}).values():
            for im in node.get("images", []):
                query = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
                out.append(Image.open(io.BytesIO(self._request("/view?" + query))).convert("RGB"))
        return out

    def run(self, graph: dict) -> tuple[list[Image.Image], float]:
        """Queues a workflow and returns its images and the wall-clock seconds it took."""
        start = time.monotonic()
        images = self.images(self.wait(self.submit(graph)))
        if not images:
            raise ComfyError("workflow finished without producing an image")
        return images, time.monotonic() - start

    def upload(self, img: Image.Image, name: str) -> str:
        """Uploads an image to ComfyUI's input folder and returns the name to use in LoadImage."""
        if not _SAFE_UPLOAD.match(name):
            raise ValueError(f"unsafe upload name: {name!r}")
        buf = io.BytesIO()
        img.save(buf, "PNG")
        boundary = uuid.uuid4().hex
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            "Content-Type: image/png\r\n\r\n"
        ).encode() + buf.getvalue() + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
        res = json.loads(self._request("/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
        return res["name"]
