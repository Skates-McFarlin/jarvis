"""SubprocessLlamaLifecycle: the server dies with Jarvis, and a switch never trusts another server."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from jarvis.config import JarvisError
from jarvis.hardware_probe import simulate_hardware
from jarvis import model_switcher
from jarvis.model_registry import DEFAULT_MODEL_ID, build_default_model_profiles
from jarvis.model_switcher import SubprocessLlamaLifecycle


def _start_fake_server(alias: str) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/props":
                body = json.dumps({"model_alias": alias}).encode("utf-8")
            else:
                body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _FakeProc:
    stdout = None
    returncode = None

    def __init__(self, *args, **kwargs):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


class LifecycleServerIdentityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.gguf = root / "model.gguf"
        self.gguf.write_bytes(b"GGUF")
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        self.hw = hw
        self.profile = next(p for p in build_default_model_profiles(hw) if p.id == DEFAULT_MODEL_ID)
        self.server_path = root / "llama-server.exe"
        patcher = mock.patch.object(model_switcher, "resolve_model_paths", return_value=(self.gguf, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def _lifecycle(self, port: int) -> SubprocessLlamaLifecycle:
        return SubprocessLlamaLifecycle(
            self.server_path,
            port=port,
            health_check=lambda: True,
            startup_timeout_s=2.0,
            shutdown_timeout_s=0.3,
        )

    def test_load_refuses_while_another_server_holds_the_port(self):
        server = _start_fake_server(alias="some-other-model")
        self.addCleanup(server.shutdown)
        lifecycle = self._lifecycle(server.server_address[1])
        with mock.patch.object(model_switcher.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(JarvisError, "Another server is already running"):
                lifecycle.load_model(self.profile, hardware=self.hw)
        popen.assert_not_called()

    def test_load_fails_when_the_answering_server_serves_another_model(self):
        server = _start_fake_server(alias="some-other-model")
        self.addCleanup(server.shutdown)
        lifecycle = self._lifecycle(server.server_address[1])
        procs: list[_FakeProc] = []

        def fake_popen(*args, **kwargs):
            procs.append(_FakeProc())
            return procs[-1]

        # The port looks free at launch (as in a race), then the other server answers the health check.
        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", side_effect=fake_popen):
            with self.assertRaisesRegex(JarvisError, "serving 'some-other-model'"):
                lifecycle.load_model(self.profile, hardware=self.hw)
        self.assertTrue(procs[0].terminated)

    def test_load_succeeds_when_the_server_serves_the_profile(self):
        server = _start_fake_server(alias=self.profile.id)
        self.addCleanup(server.shutdown)
        lifecycle = self._lifecycle(server.server_address[1])
        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", side_effect=_FakeProc):
            lifecycle.load_model(self.profile, hardware=self.hw)

    def test_unload_waits_until_the_port_stops_answering(self):
        lifecycle = self._lifecycle(port=1)
        lifecycle._process = _FakeProc()
        answers = iter([True, True, False])
        with mock.patch.object(lifecycle, "_server_answers", side_effect=lambda: next(answers)) as probe:
            lifecycle.unload_current(self.profile)
        self.assertEqual(probe.call_count, 3)


class StartupAutoloadTests(unittest.TestCase):
    def _run_autoload(self, served_alias: str | None):
        from jarvis.model_server import autoload_active_model

        registry = mock.Mock(active_model_id="active-model")
        registry.is_model_downloaded.return_value = True
        switcher = mock.Mock()
        if served_alias is None:
            server = None
            port = 1  # nothing listens there
        else:
            server = _start_fake_server(alias=served_alias)
            self.addCleanup(server.shutdown)
            port = server.server_address[1]
        lifecycle = SubprocessLlamaLifecycle(Path("llama-server.exe"), port=port)
        autoload_active_model(lifecycle, registry, switcher)
        return switcher

    def test_reuses_a_running_server_that_serves_the_active_model(self):
        switcher = self._run_autoload("active-model")
        switcher.refresh_server_context.assert_called_once()
        switcher.request_switch.assert_not_called()

    def test_loads_instead_of_reusing_a_server_serving_another_model(self):
        switcher = self._run_autoload("some-other-model")
        switcher.refresh_server_context.assert_not_called()
        switcher.request_switch.assert_called_once_with(
            "active-model", force_reload=True, reason="startup_autoload"
        )

    def test_loads_when_no_server_is_running(self):
        switcher = self._run_autoload(None)
        switcher.request_switch.assert_called_once()


_JOB_PARENT = """
import subprocess, sys, time
from jarvis.model_switcher import _KillOnCloseJob
job = _KillOnCloseJob()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, job.assign(child), flush=True)
time.sleep(60)
"""


@unittest.skipUnless(sys.platform == "win32", "Job Objects are Windows-only")
class KillOnCloseJobTests(unittest.TestCase):
    def test_child_dies_when_parent_is_killed(self):
        import ctypes

        parent = subprocess.Popen(
            [sys.executable, "-c", _JOB_PARENT],
            stdout=subprocess.PIPE,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        try:
            pid_text, assigned = parent.stdout.readline().split()
            self.assertEqual(assigned, "True")
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = ctypes.c_void_p
            synchronize = 0x00100000
            handle = kernel32.OpenProcess(synchronize, False, int(pid_text))
            self.assertTrue(handle)
            try:
                parent.kill()  # TerminateProcess: no cleanup code in the parent runs
                parent.wait(timeout=10)
                wait_object_0 = 0
                result = kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 10_000)
                self.assertEqual(result, wait_object_0, "child outlived its killed parent")
            finally:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
        finally:
            if parent.poll() is None:
                parent.kill()
            parent.stdout.close()


if __name__ == "__main__":
    unittest.main()
