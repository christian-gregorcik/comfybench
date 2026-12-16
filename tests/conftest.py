import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image


class FakeComfy:
    """Just enough of ComfyUI's HTTP API to test the client and runner without a GPU."""

    def __init__(self):
        self.prompts: dict[str, dict] = {}
        self.uploads: list[str] = []
        self.fail_execution = False
        self.reject_workflow = False

    def image_for(self, graph: dict) -> bytes:
        # Deterministic picture derived from the seed: a coloured square on white.
        seed = next((n["inputs"].get("seed", 0) for n in graph.values() if n["class_type"] == "KSampler"), 0)
        img = Image.new("RGB", (64, 64), "white")
        img.paste(Image.new("RGB", (32, 32), (200, 16 + seed % 50, 46)), (16, 16))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()


@pytest.fixture
def fake_comfy():
    state = FakeComfy()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/system_stats":
                return self._send(200, {"system": {}})
            if self.path.startswith("/history/"):
                pid = self.path.split("/")[-1]
                if pid not in state.prompts:
                    return self._send(200, {})
                if state.fail_execution:
                    return self._send(200, {pid: {"status": {"status_str": "error", "messages": ["boom"]}}})
                images = [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]
                return self._send(200, {pid: {"status": {"status_str": "success", "completed": True}, "outputs": {"7": {"images": images}}}})
            if self.path.startswith("/view?"):
                pid = self.path.split("filename=")[1].split(".png")[0]
                return self._send(200, state.image_for(state.prompts[pid]), "image/png")
            self._send(404, {})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/prompt":
                if state.reject_workflow:
                    return self._send(400, {"error": "bad", "node_errors": {"5": "seed out of range"}})
                pid = f"p{len(state.prompts)}"
                state.prompts[pid] = json.loads(body)["prompt"]
                return self._send(200, {"prompt_id": pid, "node_errors": {}})
            if self.path == "/upload/image":
                name = body.split(b'filename="')[1].split(b'"')[0].decode()
                state.uploads.append(name)
                return self._send(200, {"name": name})
            self._send(404, {})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
