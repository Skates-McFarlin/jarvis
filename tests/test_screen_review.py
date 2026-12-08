import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from ctypes import c_int, wintypes
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from PIL import Image

from jarvis.config import Config, JarvisError
from jarvis.runtime import Llama, Result
from jarvis.screen_capture import Capture, DesktopCapture, Frame, Rect, capture_bounds, physical_pixels
from jarvis.screen_desktop import Hotkey
from jarvis.screen_ocr import windows_ocr
from jarvis.screen_review import ScreenReview, VisionModel, capture_before, png_bytes
from jarvis.state import State
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.vision_hardware import connected_vision, credential_path, specimen


class FixtureCapture:
    def __init__(self, test, kind):
        self.test, self.kind = test, kind

    def grab(self, request):
        self.test.captures.append(request)
        return specimen(self.kind)


class FixtureVision:
    def __init__(self):
        self.images = []

    def generate(self, png, question, lines, deadline, cancel, *, mode):
        with Image.open(io.BytesIO(png)) as image:
            self.images.append(image.size)
            if image.width == 1000:
                assert image.getpixel((900, 600)) == (129, 41, 33)
        return Result(text=json.dumps({
            "observations": [{"region": "R9", "detail": "The red action panel is at the bottom right."}],
            "fixes": [{"region": "R9", "priority": 3, "action": "Add breathing room."},
                      {"region": "R9", "priority": 1, "action": "Separate the error action from the edge."}],
            "uncertainty": ["The screenshot cannot show the result of clicking."],
        }), finish_reason="stop")


class ScreenshotTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = replace(Config.load(Path("jarvis.toml")), state_dir=Path(folder.name))
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.captures = []

    def test_layout_regions_ordered_fixes_redacted_log_and_local_routing(self):
        vision = FixtureVision()
        service = ScreenReview(self.config, self.state, capture=FixtureCapture(self, "layout"),
                               ocr=lambda *args: [], vision=vision)
        task = self.state.create("admin", "Inspect the screen")
        turns = Turns(self.config, self.state, None, screen=service)
        with patch("jarvis.turns.route_web", side_effect=AssertionError("screenshot was sent to web routing")):
            answer = turns.ask(task, "/screenshot verify layout today", online=False)
        self.assertEqual(self.captures, [Capture()])
        self.assertEqual(vision.images, [(1000, 660)])
        self.assertEqual(answer.source, "vision")
        self.assertEqual(answer.regions["R9"], Rect(-334, 530, 334, 220))
        self.assertIn("[R9 bottom-right, x=-334, y=530", answer.text)
        self.assertLess(answer.text.index("P1"), answer.text.index("P3"))
        self.assertIn("OCR found no readable text", answer.text)
        self.assertEqual(self.state.snapshot(task, 5)[2], [])
        self.assertFalse((self.config.state_dir / "screen-audits").exists())
        row = self.state.screen_events()[0]
        self.assertEqual((row["target"], row["capture_mode"], row["source"]), ("foreground", "overview", "vision"))
        self.assertNotIn("layout", json.dumps(row))
        self.assertEqual(State(self.state.path, "other").screen_events(), [])
        with self.assertRaises(JarvisError):
            turns.ask(task, "/screenshot verify layout today", online=True)

    @unittest.skipUnless(sys.platform == "win32", "Windows OCR requires Windows.")
    def test_exact_native_label_through_windows_ocr_and_audit_opt_in(self):
        vision = FixtureVision()
        service = ScreenReview(self.config, self.state, capture=FixtureCapture(self, "exact-label"),
                               ocr=windows_ocr, vision=vision)
        target = Capture("window", window=100, crop=Rect(700, 485, 300, 170))
        result = Turns(self.config, self.state, None, screen=service).review_screen(
            None, "What is the exact button label?", target, audit=True,
        )
        self.assertIn("] Retry Upload", result.text)
        self.assertEqual(result.source, "both")
        self.assertEqual(vision.images, [(300, 170)])
        self.assertEqual(self.captures, [target])
        self.assertEqual(result.regions["O1"].intersection(specimen("exact-label").bounds), result.regions["O1"])
        audit = json.loads(result.audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["source"], "both")
        with Image.open(io.BytesIO(base64.b64decode(audit["image_png_base64"]))) as image:
            self.assertEqual(image.size, (300, 170))
        self.assertNotIn("Retry Upload", json.dumps(self.state.screen_events()))

    def test_multimonitor_negative_offsets_crop_and_gaps(self):
        left, right = Rect(-1920, -180, 1920, 1080), Rect(0, 0, 2560, 1440)
        window = Rect(-200, 20, 700, 500)
        self.assertEqual(capture_bounds(window, None, [left, right]), window)
        self.assertEqual(capture_bounds(window, Rect(45, 20, 300, 120), [left, right]), Rect(-155, 40, 300, 120))
        self.assertEqual(capture_bounds(left, None, [left, right]), left)
        with self.assertRaisesRegex(ToolError, "offscreen"):
            capture_bounds(Rect(-200, 860, 600, 350), None, [left, right])
        with self.assertRaisesRegex(ToolError, "covers"):
            capture_bounds(window, None, [left, right], [Rect(-100, 35, 200, 20)])
        with self.assertRaisesRegex(ToolError, "fit inside"):
            capture_bounds(window, Rect(-20, 0, 90, 40), [left, right])

    def test_hidden_blank_and_unknown_region_never_get_fabricated_labels(self):
        class Hidden:
            def grab(self, request):
                raise ToolError("hidden_window", "The selected window is hidden.")

        with self.assertRaisesRegex(ToolError, "hidden"):
            ScreenReview(self.config, self.state, capture=Hidden()).run(None, "", Capture("window", window=3))
        self.assertEqual(self.state.screen_events()[0]["status"], "hidden_window")
        service = ScreenReview(self.config, self.state,
                               ocr=lambda *args: self.fail("Blank screenshot reached OCR"))
        blank = Frame(Image.new("RGB", (80, 80)), Rect(0, 0, 80, 80), "window", False)
        result = service.analyze(blank, "What is the hidden label?", time.monotonic() + 2, 1, 1280, None)
        self.assertEqual(result.source, "none")
        self.assertIn("blank or uniform", result.text)

        class InventsRegion:
            def generate(self, *args, mode):
                return Result(text='{"observations":[{"region":"O4","detail":"Unknown label"}],'
                                   '"fixes":[],"uncertainty":[]}', finish_reason="stop")

        source = ScreenReview(self.config, self.state, capture=FixtureCapture(self, "layout"),
                              ocr=lambda *args: [], vision=InventsRegion()).run(None, "", Capture())
        self.assertEqual(source.vision_status, "vision_invalid")
        self.assertNotIn("Unknown label", source.text)

    def test_timeout_and_cancellation_during_capture_do_not_create_an_audit(self):
        started, finish, cancel = threading.Event(), threading.Event(), threading.Event()

        class Slow:
            def grab(self, request):
                started.set()
                finish.wait(2)
                return specimen("layout")

        def stop():
            started.wait(2)
            cancel.set()

        worker = threading.Thread(target=stop)
        worker.start()
        try:
            service = ScreenReview(self.config, self.state, capture=Slow())
            outcome = service.run(None, "private", Capture(), cancel=cancel, audit=True)
            self.assertTrue(outcome.canceled)
            self.assertEqual(self.state.screen_events()[0]["status"], "canceled")
            self.assertFalse((self.config.state_dir / "screen-audits").exists())
            with self.assertRaisesRegex(ToolError, "time limit"):
                capture_before(Slow, Capture(), time.monotonic() + 0.03, None)
        finally:
            finish.set()
            worker.join(2)

    def test_request_has_one_image_and_cache_is_disabled(self):
        png = png_bytes(specimen("exact-label").pixels)
        observed = {}

        class Fake:
            def generate(self, messages, name, mode, **kwargs):
                observed.update(messages=messages, kwargs=kwargs)
                return Result()

        with patch("jarvis.vision_hardware.connected_vision", return_value=Fake()):
            VisionModel(self.config).generate(png, "Read the exact button label", {}, time.monotonic() + 3, None)
        body = observed["messages"][1]["content"]
        images = [part for part in body if part["type"] == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertEqual(base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1]), png)
        self.assertIs(observed["kwargs"]["private_image"], True)

    def test_loopback_vision_timeout_and_cancellation_while_waiting_for_headers(self):
        requests = Queue()
        canceled, release = threading.Event(), threading.Event()

        class Delayed(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.put(body)
                release.wait(3)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Delayed) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
            runtime = Llama(endpoint, 0.25, self.config.context)
            messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,a"}}]}]
            try:
                with self.assertRaisesRegex(JarvisError, "deadline"):
                    runtime.generate(messages, "fast", self.config.modes["fast"], private_image=True)
                self.assertIs(requests.get(timeout=1)["cache_prompt"], False)
                runtime.timeout = 3
                interrupt = threading.Thread(target=lambda: (requests.get(timeout=2), canceled.set()))
                interrupt.start()
                try:
                    result = runtime.generate(messages, "fast", self.config.modes["fast"], private_image=True, cancel=canceled)
                    self.assertTrue(result.canceled)
                    self.assertLess(result.elapsed_ms, 2000)
                finally:
                    canceled.set()
                    interrupt.join(2)
            finally:
                canceled.set()
                release.set()
                server.shutdown()
                worker.join(2)

    def test_verified_server_metadata_rejects_wrong_alias_or_projector(self):
        model = self.config.state_dir / "verified.gguf"
        stamp = {"alias": "local-proof", "model": str(model),
                 "projector_sha256": self.config.vision["projector_sha256"]}
        credential_path(self.config).write_text(json.dumps(stamp), encoding="utf-8")
        props = {"modalities": {"vision": True}, "model_path": str(model)}
        with patch.object(Llama, "get", side_effect=[props, {"data": [{"id": "other"}]}]):
            with self.assertRaisesRegex(ToolError, "verified local server"):
                connected_vision(self.config, time.monotonic() + 3, None)
        with patch.object(Llama, "get", side_effect=[props, {"data": [{"id": "local-proof"}]}]):
            runtime = connected_vision(self.config, time.monotonic() + 3, None)
            self.assertEqual(runtime.endpoint.model, stamp["alias"])
        stamp["projector_sha256"] = "different"
        credential_path(self.config).write_text(json.dumps(stamp), encoding="utf-8")
        with patch.object(Llama, "get", side_effect=[props, {"data": [{"id": "local-proof"}]}]):
            with self.assertRaises(ToolError):
                connected_vision(self.config, time.monotonic() + 3, None)

    @unittest.skipUnless(sys.platform == "win32", "Win32 inspection requires Windows.")
    def test_windows_physical_dpi_context(self):
        capture = DesktopCapture()
        user = capture.user
        current = user.GetThreadDpiAwarenessContext
        current.restype = wintypes.HANDLE
        compare = user.AreDpiAwarenessContextsEqual
        compare.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        compare.restype = wintypes.BOOL
        original = current()
        with physical_pixels(user):
            self.assertTrue(compare(current(), wintypes.HANDLE(-4)))
        self.assertTrue(compare(current(), original))

    @unittest.skipUnless(sys.platform == "win32", "Win32 hotkey requires Windows.")
    def test_windows_hotkey_message(self):
        user = DesktopCapture().user
        events, stop = Queue(), threading.Event()
        hotkey = Hotkey(events, stop)
        post = user.PostThreadMessageW
        post.argtypes = (wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        post.restype = c_int
        try:
            event, value = events.get(timeout=2)
            if event == "hotkey_status":
                self.skipTest(value)
            self.assertEqual(event, "hotkey_ready")
            deadline = time.monotonic() + 2
            while not post(hotkey.thread.native_id, 0x0312, 1, 0) and time.monotonic() < deadline:
                time.sleep(0.025)
            event, value = events.get(timeout=2)
            self.assertEqual(event, "hotkey")
        finally:
            stop.set()
            hotkey.thread.join(2)

    @unittest.skipUnless(os.environ.get("JARVIS_LIVE_SCREEN") == "1", "Opt in to displaying a synthetic MSS fixture.")
    def test_real_mss_selected_window_and_monitor(self):
        from jarvis.vision_fixture import capture_fixtures

        for mode in ("window", "monitor"):
            with self.subTest(mode=mode):
                exact, overview, observed = capture_fixtures(mode, 1, specimen("layout"))
                self.assertEqual((exact.target, overview.target), (mode, mode))
                self.assertGreater(observed["window_dpi"], 0)
                result = ScreenReview(self.config, self.state, vision=FixtureVision()).analyze(
                    exact, "Which label is on the retry button?", time.monotonic() + 15, 8, 1280, None, ocr_only=True,
                )
                self.assertIn("] Retry Upload", result.text)


if __name__ == "__main__":
    unittest.main()
