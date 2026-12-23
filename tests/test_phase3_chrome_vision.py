"""End-to-end tests for Phase 3: Chrome Dev Bridge, live tab inspection, and Vision tools in CodingAgent."""

from __future__ import annotations

import base64
import http.client
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from dataclasses import replace
from pathlib import Path

from jarvis.__main__ import parser as cli_parser
from jarvis.agent_loop import CodingAgent
from jarvis.agent_vision import BrowserTabInspector, analyze_png_bytes
from jarvis.bridge_api import BridgeAuth, BridgeServer
from jarvis.chrome_dev_bridge import ChromeDevBridge, ChromeDevClient
from jarvis.config import Config
from jarvis.runtime import Llama, Result
from jarvis.state import State
from jarvis.tool_schema import ToolError
from tests.baseline import ROOT


def _make_tiny_png() -> bytes:
    """Create a valid 2x2 RGB PNG without requiring external fixtures."""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (32, 24), color=(24, 60, 120)).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
        raw = b"\x00\xff\x00\x00\x00\xff\x00" * 2
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class _FakeVisionLlama(Llama):
    def __init__(self, endpoint, replies, *, supports_vision: bool = True):
        super().__init__(endpoint, 30.0, 24576)
        self.supports_vision = supports_vision
        self._replies = iter(replies)
        self.seen: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.seen.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        reply = next(self._replies)
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


class Phase3ChromeDevBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base_cfg = Config.load(ROOT / "jarvis.toml")
        self.config = replace(base_cfg, state_dir=self.temp / "state", context=24576)
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.ext_id = "abcdefghijklmnopabcdefghijklmnop"
        self.auth = BridgeAuth(self.config.state_dir)
        self.token = self.auth.ensure(extension_id=self.ext_id)["token"]
        self.server = BridgeServer(self.config, self.state, lambda: None, port=0, auth=self.auth)
        self.port = self.server.start()
        self.addCleanup(self.server.stop)

    def _http(self, method: str, path: str, *, body=None, origin: str | None = None, token: str | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10.0)
        headers: dict[str, str] = {}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if origin is not None:
            headers["Origin"] = origin
        encoded = None
        if body is not None:
            encoded = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=encoded, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else {}
        finally:
            conn.close()

    def test_dev_bridge_round_trip_and_security_invariants(self):
        # 1. Browser origins must NEVER be allowed to dispatch commands to /v1/dev/dispatch.
        status, data = self._http(
            "POST",
            "/v1/dev/dispatch",
            body={"action": "list_tabs", "params": {}},
            origin=f"chrome-extension://{self.ext_id}",
            token=self.token,
        )
        self.assertEqual(status, 403)
        self.assertEqual(data["error"], "forbidden_origin")

        # 2. Disallowed actions are rejected.
        with self.assertRaises(ToolError) as caught:
            self.server.dev_bridge.dispatch("eval_js", {"code": "alert(1)"}, timeout=1.0)
        self.assertEqual(caught.exception.code, "permission_denied")

        # 3. Simulated paired extension thread polls /v1/dev/commands/next and submits results.
        stop = threading.Event()
        tiny_png_b64 = base64.b64encode(_make_tiny_png()).decode("ascii")

        def extension_worker():
            ext_origin = f"chrome-extension://{self.ext_id}"
            while not stop.is_set():
                st, payload = self._http("GET", "/v1/dev/commands/next?wait=1", origin=ext_origin, token=self.token)
                if st != 200 or not payload.get("command"):
                    continue
                cmd = payload["command"]
                action = cmd["action"]
                if action == "list_tabs":
                    res = {"tabs": [{"id": 7, "title": "Local App", "url": "http://127.0.0.1:5173/", "active": True}], "count": 1}
                elif action == "inspect_tab":
                    res = {
                        "tab_id": 7,
                        "url": "http://127.0.0.1:5173/",
                        "title": "Local App",
                        "viewport": {"width": 1280, "height": 720, "horizontal_overflow": True},
                        "console_errors": [{"message": "TypeError: boom"}],
                        "failed_requests": [{"url": "http://127.0.0.1:5173/api/data", "status": 500}],
                    }
                elif action == "capture_tab_screenshot":
                    res = {"tab_id": 7, "url": "http://127.0.0.1:5173/", "title": "Local App", "png_base64": tiny_png_b64}
                else:
                    res = {}
                self._http(
                    "POST",
                    f"/v1/dev/commands/{cmd['id']}/result",
                    body={"ok": True, "data": res},
                    origin=ext_origin,
                    token=self.token,
                )

        worker = threading.Thread(target=extension_worker, daemon=True)
        worker.start()
        try:
            client = ChromeDevClient.from_state_dir(self.config.state_dir, port=self.port)
            assert client is not None
            tabs = client.dispatch("list_tabs", {}, timeout=5.0)
            self.assertEqual(tabs["count"], 1)
            self.assertEqual(tabs["tabs"][0]["url"], "http://127.0.0.1:5173/")
            self.assertTrue(client.is_connected())

            inspected = client.dispatch("inspect_tab", {"tab_id": 7}, timeout=5.0)
            self.assertEqual(inspected["console_errors"][0]["message"], "TypeError: boom")
            self.assertTrue(inspected["viewport"]["horizontal_overflow"])

            shot = client.dispatch("capture_tab_screenshot", {"tab_id": 7}, timeout=5.0)
            self.assertEqual(shot["png_base64"], tiny_png_b64)
        finally:
            stop.set()
            worker.join(timeout=3.0)


class Phase3VisionAndUnifiedAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.temp / "repo"
        self.repo.mkdir()
        (self.repo / "app.js").write_text("const title = undefined;\nconsole.log(title.length);\n", encoding="utf-8")
        base_cfg = Config.load(ROOT / "jarvis.toml")
        self.config = replace(base_cfg, state_dir=self.temp / "state", context=24576)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def test_analyze_png_bytes_vision_and_text_only_ocr_fallback(self):
        png_raw = _make_tiny_png()
        fake_ocr = lambda _png, _sec, _cancel: [{"text": "Error 500: Failed to load"}]

        # Vision-capable model path
        vis_rt = _FakeVisionLlama(
            self.config.endpoints["llama"],
            [Result(text="A red error banner says Error 500 at the top.", finish_reason="stop")],
            supports_vision=True,
        )
        vis_res = analyze_png_bytes(self.config, vis_rt, png_raw, "Check for errors", ocr_fn=fake_ocr)
        self.assertEqual(vis_res["mode"], "vision")
        self.assertIn("Error 500", vis_res["observation"])
        self.assertTrue(vis_rt.seen[0]["kwargs"].get("private_image"))

        # Text-only model graceful fallback path
        txt_rt = _FakeVisionLlama(self.config.endpoints["llama"], [], supports_vision=False)
        txt_res = analyze_png_bytes(self.config, txt_rt, png_raw, "Check for errors", ocr_fn=fake_ocr)
        self.assertEqual(txt_res["mode"], "ocr_fallback")
        self.assertEqual(txt_res["ocr_lines"], ["Error 500: Failed to load"])

        # Reject non-PNG bytes
        with self.assertRaises(ToolError) as caught:
            analyze_png_bytes(self.config, txt_rt, b"not-a-png", "Check")
        self.assertEqual(caught.exception.code, "invalid_image")

    def test_coding_agent_inspects_live_chrome_tab_with_screenshot_and_fixes_code(self):
        bridge = ChromeDevBridge()
        tiny_png_b64 = base64.b64encode(_make_tiny_png()).decode("ascii")
        stop = threading.Event()

        def mock_ext():
            while not stop.is_set():
                cmd = bridge.poll_next(wait_seconds=0.2)
                if not cmd:
                    continue
                if cmd["action"] == "list_tabs":
                    bridge.submit_result(cmd["id"], ok=True, data={"tabs": [{"id": 3, "url": "http://localhost:3000", "title": "App", "active": True}]})
                elif cmd["action"] == "inspect_tab":
                    bridge.submit_result(cmd["id"], ok=True, data={
                        "tab_id": 3,
                        "url": "http://localhost:3000",
                        "title": "App",
                        "viewport": {"width": 1280, "height": 720, "horizontal_overflow": False},
                        "console_errors": [{"message": "TypeError: Cannot read properties of undefined (reading 'length')"}],
                    })
                elif cmd["action"] == "capture_tab_screenshot":
                    bridge.submit_result(cmd["id"], ok=True, data={"tab_id": 3, "png_base64": tiny_png_b64})

        ext_thread = threading.Thread(target=mock_ext, daemon=True)
        ext_thread.start()
        try:
            vision_rt = _FakeVisionLlama(
                self.config.endpoints["llama"],
                [
                    # Step 0: Agent inspects live Chrome tab (with screenshot!) AND reads app.js in parallel!
                    Result(
                        finish_reason="tool_calls",
                        tool_calls=[
                            {
                                "index": 0,
                                "id": "b0",
                                "type": "function",
                                "function": {
                                    "name": "inspect_browser_tab",
                                    "arguments": '{"include_screenshot":true,"question":"Check rendered page"}',
                                },
                            },
                            {
                                "index": 1,
                                "id": "b1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"app.js"}'},
                            },
                        ],
                    ),
                    # Inner vision call triggered by inspect_browser_tab(include_screenshot=True)
                    Result(text="Blank page with console crash.", finish_reason="stop"),
                    # Step 1: Agent edits app.js to fix the crash!
                    Result(
                        finish_reason="tool_calls",
                        tool_calls=[{
                            "index": 0,
                            "id": "b2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "path": "app.js",
                                    "before": "const title = undefined;",
                                    "after": 'const title = "Jarvis";',
                                }),
                            },
                        }],
                    ),
                    # Step 2: Done
                    Result(text="Fixed the undefined title crash found in Chrome console and screenshot.", finish_reason="stop"),
                ],
                supports_vision=True,
            )
            inspector = BrowserTabInspector(
                bridge,
                self.config,
                vision_rt,
                ocr_fn=lambda _p, _s, _c: [{"text": "App"}],
            )
            agent = CodingAgent(
                self.config,
                self.state,
                vision_rt,
                self.repo,
                permission_mode="auto_edit",
                browser_inspector=inspector,
                enable_web=False,
                verify_stop_hooks=False,
            )
            res = agent.run("Debug the blank page on localhost:3000 and fix app.js")
            self.assertEqual(res.modified_files, ["app.js"])
            self.assertIn('const title = "Jarvis";', (self.repo / "app.js").read_text(encoding="utf-8"))
            self.assertIn("web", res.taint_sources)
            self.assertIn("screen", res.taint_sources)

            # Verify CLI exposes --no-chrome and --no-vision flags.
            parsed = cli_parser().parse_args(["agent", ".", "--no-chrome", "--no-vision"])
            self.assertTrue(parsed.no_chrome)
            self.assertTrue(parsed.no_vision)
        finally:
            stop.set()
            ext_thread.join(timeout=2.0)

    def test_runtime_controller_submit_coding_agent_emits_completion_with_undoable_workspace(self):
        from jarvis.runtime_controller import RuntimeController
        from jarvis.runtime_events import RunCompletedEvent

        completed: list[RunCompletedEvent] = []
        done = threading.Event()

        def on_event(ev):
            if isinstance(ev, RunCompletedEvent):
                completed.append(ev)
                done.set()

        controller = RuntimeController(sink=on_event, flush_interval_ms=5)
        try:
            rt = _FakeVisionLlama(
                self.config.endpoints["llama"],
                [
                    Result(
                        finish_reason="tool_calls",
                        tool_calls=[{"index": 0, "id": "q0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.js"}'}}],
                    ),
                    Result(
                        finish_reason="tool_calls",
                        tool_calls=[{
                            "index": 0,
                            "id": "q1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "path": "app.js",
                                    "before": "const title = undefined;",
                                    "after": 'const title = "Fixed";',
                                }),
                            },
                        }],
                    ),
                    Result(text="Updated app.js.", finish_reason="stop"),
                ],
                supports_vision=False,
            )
            controller.submit_coding_agent(
                self.config,
                self.state,
                rt,
                self.repo,
                "Fix app.js",
                permission_mode="auto_edit",
                enable_vision=False,
            )
            self.assertTrue(done.wait(timeout=10.0))
            self.assertEqual(len(completed), 1)
            payload = completed[0].result
            self.assertIsInstance(payload, dict)
            self.assertIn('const title = "Fixed";', (self.repo / "app.js").read_text(encoding="utf-8"))
            # Undo checkpoint exposed to Desktop WorkspaceVM works cleanly.
            payload["workspace"].undo_last_checkpoint()
            self.assertIn("const title = undefined;", (self.repo / "app.js").read_text(encoding="utf-8"))
        finally:
            controller.shutdown()


if __name__ == "__main__":
    unittest.main()
