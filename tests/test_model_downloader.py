"""Exercise model downloads against a local server that drops the connection."""

import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

from jarvis import model_downloader
from jarvis.hardware_probe import HardwareProfile
from jarvis.model_downloader import ModelDownloadManager
from jarvis.model_registry import build_default_model_profiles

BODY = bytes(range(256)) * 64
CPU_ONLY = HardwareProfile("Windows", 8, 16384, 12288, (), ("cpu",), "cpu")


def test_interrupted_download_is_not_marked_complete_and_resumes(tmp_path, monkeypatch) -> None:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            requests.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start:] if start else BODY[:5000])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(model_downloader, "HF_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    profile = replace(build_default_model_profiles(CPU_ONLY)[0], gguf_path="model.gguf",
                      download_repo="example/model", download_gguf_file="model.gguf", download_mmproj_file="")
    manager = ModelDownloadManager(model_dir=tmp_path)
    try:
        for status in ("failed", "completed"):
            manager.start_download(profile)
            manager._threads[profile.id].join(timeout=10)
            assert manager.get_state(profile.id).status == status
            assert (tmp_path / "model.gguf").exists() is (status == "completed")
    finally:
        server.shutdown()
        server.server_close()
    assert requests == [0, 5000]
    assert (tmp_path / "model.gguf").read_bytes() == BODY
