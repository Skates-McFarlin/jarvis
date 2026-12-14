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

from jarvis.config import Endpoint, JarvisError, Mode
from jarvis.hardware_probe import simulate_hardware
from jarvis import model_server, model_switcher
from jarvis.model_registry import DEFAULT_MODEL_ID, build_default_model_profiles
from jarvis.model_switcher import SubprocessLlamaLifecycle
from jarvis.runtime import Llama
from jarvis.server_key import ServerKey


def _start_fake_server(alias: str | None, key=lambda: None) -> ThreadingHTTPServer:
    """alias None is an unrelated program: it answers /health and has no /props. key returns the required API key."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/props" and (alias is None or (
                    key() is not None and self.headers.get("Authorization") != f"Bearer {key()}")):
                self.send_error(404 if alias is None else 401)
                return
            if self.path == "/props":
                body = json.dumps({"model_alias": alias}).encode("utf-8")
            else:
                body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            self.server.posts.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_error(500)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.posts = []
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
        self.root = root
        patcher = mock.patch.object(model_switcher, "resolve_model_paths", return_value=(self.gguf, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        assign = mock.patch.object(model_switcher._KillOnCloseJob, "assign", return_value=True)
        self.assign = assign.start()
        self.addCleanup(assign.stop)
        self.addCleanup(self._tmp.cleanup)

    def _lifecycle(self, port: int) -> SubprocessLlamaLifecycle:
        return SubprocessLlamaLifecycle(
            self.server_path,
            server_key=ServerKey(self.root, port),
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

    def test_load_fails_and_stops_the_server_when_it_cannot_join_the_job(self):
        lifecycle = self._lifecycle(port=1)
        self.assign.return_value = False
        proc = _FakeProc()
        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", return_value=proc):
            with self.assertRaisesRegex(JarvisError, "could not tie llama-server"):
                lifecycle.load_model(self.profile, hardware=self.hw)
        self.assertTrue(proc.terminated)
        self.assertIsNone(lifecycle._process)
        self.assertIsNone(lifecycle._job)
        self.assertIsNone(lifecycle._server_key.read())

    def test_each_launch_shares_a_new_key_that_is_not_on_the_command_line(self):
        launched = {}
        server = _start_fake_server(alias=self.profile.id, key=lambda: launched["env"]["LLAMA_API_KEY"])
        self.addCleanup(server.shutdown)
        lifecycle = self._lifecycle(server.server_address[1])
        shared = ServerKey(self.root, lifecycle.port)

        def fake_popen(cmd, **kwargs):
            launched.update(cmd=cmd, env=kwargs["env"])
            return _FakeProc()

        keys = []
        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", side_effect=fake_popen):
            for _ in range(2):
                lifecycle.load_model(self.profile, hardware=self.hw)
                keys.append(shared.read())
                self.assertEqual(keys[-1], launched["env"]["LLAMA_API_KEY"])
                self.assertNotIn(keys[-1], " ".join(launched["cmd"]))
                self.assertNotIn(keys[-1].encode(), shared.path.read_bytes())
                lifecycle.unload_current(self.profile)
                self.assertIsNone(shared.read())
        self.assertNotEqual(*keys)
        self.assertIn("--no-slots", launched["cmd"])
        self.assertIn("--no-webui", launched["cmd"])

    def test_a_launch_that_lost_the_port_keeps_the_winners_key(self):
        server = _start_fake_server(alias=self.profile.id, key=lambda: "winner")
        self.addCleanup(server.shutdown)
        lifecycle = self._lifecycle(server.server_address[1])
        shared = ServerKey(self.root, lifecycle.port)
        shared.publish("winner")
        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", side_effect=_FakeProc):
            with self.assertRaises(JarvisError):
                lifecycle.load_model(self.profile, hardware=self.hw)
        self.assertEqual(shared.read(), "winner")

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
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        lifecycle = SubprocessLlamaLifecycle(Path("llama-server.exe"), server_key=ServerKey(folder.name, port),
                                             port=port)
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


class UnidentifiedServerTests(unittest.TestCase):
    """An unrelated program on the port must never receive a prompt."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.registry = mock.Mock(active_model_id="active-model")
        self.registry.list_profiles.return_value = []
        self.switcher = mock.Mock()

    def _lifecycle(self, server):
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        return SubprocessLlamaLifecycle(Path("llama-server.exe"), server_key=ServerKey(self.root, port), port=port)

    def _ask(self, server, **endpoint):
        runtime = Llama(Endpoint(f"http://127.0.0.1:{server.server_address[1]}", "m", **endpoint), 5, 4096)
        with self.assertRaises(JarvisError) as caught:
            runtime.generate([{"role": "user", "content": "private"}], "fast", Mode(16, 0, 1, 1))
        return str(caught.exception)

    def test_headless_run_refuses_it_unless_allowed(self):
        lifecycle = self._lifecycle(_start_fake_server(alias=None))
        with mock.patch.object(model_server, "KEY_WAIT_S", 0.1):
            with self.assertRaisesRegex(JarvisError, "did not identify itself"):
                model_server.ensure_model(lifecycle, self.registry, self.switcher)
            self.switcher.refresh_server_context.assert_not_called()
            model_server.ensure_model(lifecycle, self.registry, self.switcher, allow_unidentified=True)
        self.switcher.refresh_server_context.assert_called_once()

    def test_headless_run_uses_a_hand_started_server_and_one_whose_key_arrives_late(self):
        model_server.ensure_model(self._lifecycle(_start_fake_server(alias="jarvis")), self.registry, self.switcher)
        lifecycle = self._lifecycle(_start_fake_server(alias="active-model", key=lambda: "late"))
        timer = threading.Timer(0.3, lambda: ServerKey(self.root, lifecycle.port).publish("late"))
        timer.start()
        self.addCleanup(timer.join)
        model_server.ensure_model(lifecycle, self.registry, self.switcher)
        self.assertEqual(self.switcher.refresh_server_context.call_count, 2)

    def test_a_request_sends_no_prompt_to_it_unless_allowed(self):
        server = _start_fake_server(alias=None)
        self.addCleanup(server.shutdown)
        self.assertIn("did not identify itself", self._ask(server))
        self.assertEqual(server.posts, [])
        self._ask(server, allow_unidentified_server=True)
        self.assertEqual(len(server.posts), 1)

    def test_server_and_client_use_the_same_loopback_address(self):
        for url, expected in (("http://localhost:8080", ("127.0.0.1", 8080)), ("http://[::1]:9000", ("::1", 9000))):
            config = mock.Mock(backend="llama", endpoints={"llama": Endpoint(url, "m")}, state_dir=self.root)
            with mock.patch.object(model_server, "discover_llama_server", return_value=Path("llama-server.exe")):
                lifecycle = model_server.build_llama_lifecycle(config)
            runtime = Llama(config.endpoints["llama"], 5, 4096)
            self.assertEqual((lifecycle.host, lifecycle.port), expected)
            self.assertEqual((runtime.host, runtime.port), expected)

    def test_server_is_never_bound_to_a_network_address(self):
        config = mock.Mock(backend="llama", state_dir=self.root)
        for url in ("http://0.0.0.0:8080", "http://192.168.1.5:8080", "http://example.com"):
            config.endpoints = {"llama": Endpoint(url, "m")}
            with mock.patch.object(model_server, "discover_llama_server", return_value=Path("llama-server.exe")):
                with self.assertRaisesRegex(JarvisError, "loopback"):
                    model_server.build_llama_lifecycle(config)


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
