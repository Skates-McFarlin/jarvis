"""Exercise model downloads against a local server that misbehaves like a bad host or connection."""

import hashlib
import re
import socket
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jarvis import model_downloader
from jarvis.config import JarvisError
from jarvis.hardware_probe import HardwareProfile
from jarvis.model_downloader import ModelDownloadManager
from jarvis.model_registry import MODEL_FILE_PINS, ModelFilePin, build_default_model_profiles

BODY = bytes(range(256)) * 64
WRONG = b"x" * len(BODY)
PIN = ModelFilePin("a" * 40, len(BODY), hashlib.sha256(BODY).hexdigest())
CPU_ONLY = HardwareProfile("Windows", 8, 16384, 12288, (), ("cpu",), "cpu")


class Downloads:
    """Runs downloads whose connections to huggingface.co reach a local server."""

    def __init__(self, directory, monkeypatch):
        self.directory = directory
        self.gguf = directory / "model.gguf"
        self.part = directory / "model.gguf.part"
        self.requests = []
        self.states = []
        self.reply = lambda start, path: (206 if start else 200, {"Content-Length": len(BODY) - start}, BODY[start:])
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                outer.requests.append((self.path, start))
                status, headers, body = outer.reply(start, self.path)
                if status == 206:
                    headers = {"Content-Range": f"bytes {start}-{len(BODY) - 1}/{len(BODY)}", **headers}
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, str(value))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        connect = model_downloader._connect

        def local_connect(host):
            if host != "huggingface.co":
                return connect(host)
            sock = socket.socket()
            sock.settimeout(10)
            sock.connect(self.server.server_address)
            return sock

        monkeypatch.setattr(model_downloader, "_connect", local_connect)
        monkeypatch.setitem(MODEL_FILE_PINS, ("example/model", "model.gguf"), PIN)
        self.profile = replace(build_default_model_profiles(CPU_ONLY)[0], gguf_path="model.gguf",
                               download_repo="example/model", download_gguf_file="model.gguf",
                               download_mmproj_file=None)
        self.manager = ModelDownloadManager(model_dir=directory, on_state_changed=self.states.append)

    def run(self, profile=None):
        profile = profile or self.profile
        self.manager.start_download(profile)
        self.manager._threads[profile.id].join(timeout=15)
        return self.manager.get_state(profile.id)


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    fixture = Downloads(tmp_path, monkeypatch)
    yield fixture
    fixture.server.shutdown()
    fixture.server.server_close()


def test_every_downloadable_catalog_file_is_pinned() -> None:
    for profile in build_default_model_profiles(CPU_ONLY):
        for name in (profile.download_gguf_file, *profile.download_extra_files, profile.download_mmproj_file):
            if name:
                pin = MODEL_FILE_PINS[profile.download_repo, name]
                assert re.fullmatch(r"[0-9a-f]{40}", pin.revision) and re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
                assert pin.size > 0


def test_interrupted_download_is_not_marked_complete_and_resumes(downloads) -> None:
    full = downloads.reply
    downloads.reply = lambda start, path: (200, {"Content-Length": len(BODY)}, BODY[:5000])
    assert downloads.run().status == "failed"
    assert not downloads.gguf.exists()
    downloads.reply = full
    assert downloads.run().status == "completed"
    path = f"/example/model/resolve/{PIN.revision}/model.gguf"
    assert downloads.requests == [(path, 0), (path, 5000)]
    assert downloads.gguf.read_bytes() == BODY
    assert any(state.verifying for state in downloads.states)


def test_short_body_without_a_length_is_not_accepted(downloads) -> None:
    downloads.reply = lambda start, path: (200, {}, BODY[:5000])
    assert "interrupted" in downloads.run().error
    assert not downloads.gguf.exists() and downloads.part.read_bytes() == BODY[:5000]


def test_wrong_content_is_deleted_and_can_be_retried(downloads) -> None:
    full = downloads.reply
    downloads.reply = lambda start, path: (200, {"Content-Length": len(WRONG)}, WRONG)
    state = downloads.run()
    assert state.status == "failed" and "SHA-256" in state.error
    assert not downloads.gguf.exists() and not downloads.part.exists()
    downloads.reply = full
    assert downloads.run().status == "completed"


def test_oversized_body_is_cut_off(downloads) -> None:
    downloads.reply = lambda start, path: (200, {}, BODY + b"more")
    assert downloads.run().status == "failed"
    assert list(downloads.directory.iterdir()) == []


def test_unsatisfiable_range_does_not_promote_a_partial_file(downloads) -> None:
    downloads.part.write_bytes(b"junk")
    downloads.reply = lambda start, path: (416, {}, b"")
    assert downloads.run().status == "failed"
    assert not downloads.gguf.exists()


def test_mismatched_range_reply_is_rejected(downloads) -> None:
    downloads.part.write_bytes(BODY[:100])
    downloads.reply = lambda start, path: (206, {"Content-Range": f"bytes 0-99/{len(BODY)}"}, BODY[:100])
    assert downloads.run().status == "failed"
    assert downloads.part.read_bytes() == BODY[:100]


@pytest.mark.parametrize("content,status", [(BODY, "completed"), (WRONG, "failed")], ids=["valid", "corrupt"])
def test_full_length_partial_is_checked_without_a_request(downloads, content, status) -> None:
    downloads.part.write_bytes(content)
    assert downloads.run().status == status
    assert downloads.gguf.exists() is (status == "completed")
    assert not downloads.part.exists() and downloads.requests == []


def test_existing_file_that_does_not_match_is_kept_and_reported(downloads) -> None:
    downloads.gguf.write_bytes(WRONG)
    assert "Move it aside" in downloads.run().error
    assert downloads.gguf.read_bytes() == WRONG


def test_relative_redirect_is_followed(downloads) -> None:
    full = downloads.reply
    downloads.reply = lambda start, path: full(start, path) if path == "/moved" else (302, {"Location": "/moved"}, b"")
    assert downloads.run().status == "completed"


def test_redirect_loop_stops(downloads) -> None:
    downloads.reply = lambda start, path: (302, {"Location": "/again"}, b"")
    assert "too many times" in downloads.run().error


@pytest.mark.parametrize("location", [
    "https://127.0.0.1/model", "https://192.168.1.1/model", "https://169.254.169.254/model", "https://[::1]/model",
    "https://localhost/model", "https://huggingface.co:8443/model", "http://huggingface.co/model", "file:///model",
    "https://private.example.com/model",
])
def test_redirect_outside_public_https_is_refused(downloads, monkeypatch, location) -> None:
    looked_up = []

    def getaddrinfo(host, port, **kwargs):
        looked_up.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))]

    monkeypatch.setattr("jarvis.public_http.socket.getaddrinfo", getaddrinfo)
    downloads.reply = lambda start, path: (302, {"Location": location}, b"")
    assert "not public HTTPS" in downloads.run().error
    assert len(downloads.requests) == 1
    assert looked_up == (["private.example.com"] if "private" in location else [])


def test_projector_failure_leaves_the_model_undownloaded(downloads, monkeypatch) -> None:
    monkeypatch.setitem(MODEL_FILE_PINS, ("example/model", "mmproj.gguf"), replace(PIN, sha256="0" * 64))
    profile = replace(downloads.profile, mmproj_path="mmproj.gguf", download_mmproj_file="mmproj.gguf",
                      capabilities=replace(downloads.profile.capabilities, vision=True))
    assert downloads.run(profile).status == "failed"
    assert not downloads.gguf.exists()


def test_file_without_a_pin_is_refused(downloads) -> None:
    with pytest.raises(JarvisError, match="no published checksum"):
        downloads.manager.start_download(replace(downloads.profile, download_gguf_file="other.gguf"))
    assert downloads.requests == []
