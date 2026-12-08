"""Windows desktop controls drive the same local runtime and state used by the CLI."""

import tempfile
import time
import tkinter as tk
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from jarvis.app_interaction import AppInteraction, STEPS
from jarvis.config import Config
from jarvis.desktop_app import DesktopApp, open_document
from jarvis.desktop_settings import DesktopSettings
from jarvis.screen_capture import Capture, Frame, Rect
from jarvis.voice import Voice
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.test_knowledge_desktop import pdf_fixture
from tests.test_voice import FixtureMic, FixtureSpeaker, FixtureSpeech
from tests.test_web_search import CURRENT, OFFICIAL, respond


class TestTray:
    def __init__(self, events):
        self.events = events
        self.status = ("", False)

    def close(self):
        pass


class DesktopAppTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self._close)

    def _close(self):
        if hasattr(self, "app"):
            self.app.close()
        else:
            self.root.destroy()

    def launch(self, url="http://127.0.0.1:1", *, fixture_web=False, voice=None, scale=None):
        if scale:
            self.root.tk.call("tk", "scaling", 96 / 72 * scale)
        config = Config.load(fixture_config(self.folder, url))
        if fixture_web:
            config = replace(config, search=config.search | {"provider": "fixture"})
        DesktopSettings(config.state_dir).set("setup_seen", True)
        kwargs = {"make_voice": voice} if voice else {}
        self.app = DesktopApp(self.root, config, make_icon=TestTray, **kwargs)
        self.root.update()
        return self.app

    def wait(self, condition, timeout=10):
        stop = time.monotonic() + timeout
        while time.monotonic() < stop:
            self.root.update()
            if condition():
                return
            time.sleep(0.012)
        self.fail(self.app.activity.get() + " / " + self.app.notice.get())

    def send(self, text):
        self.app.composer.insert("1.0", text)
        self.root.update()
        self.app.send_button.invoke()
        self.assertIsNotNone(self.app.turn)

    def test_editing_during_stream_and_stop_uses_same_turn(self):
        server = self.enterContext(fixture_server())
        app = self.launch(f"http://127.0.0.1:{server.server_port}")
        self.send("List the numbers from 1 to 500 in order, one number per line.")
        self.wait(lambda: "1" in app.transcript.get(app.response_start, "end"))
        app.composer.focus_force()
        app.composer.insert("end", "Next question")
        self.root.update()
        self.assertEqual(self.root.focus_get(), app.composer)
        app.stop_button.invoke()
        self.wait(lambda: app.turn is None)
        self.assertTrue(app.activity.get().startswith("Canceled"))
        self.assertEqual(app._draft(), "Next question")
        self.assertIn("List the numbers", app.settings.draft(app.config.project, failed=True))
        self.assertEqual(app.state.history(app.task), [])

    def test_offline_model_restores_draft_and_preferences_in_state_dir(self):
        app = self.launch()
        self.send("Save this message for retry.")
        self.wait(lambda: app.turn is None)
        self.assertEqual(app._draft(), "Save this message for retry.")
        self.assertTrue(app.activity.get().startswith("Error"))
        app.search_mode.set("Offline")
        app.search_mode.event_generate("<<ComboboxSelected>>")
        app.save_draft()
        installed = DesktopSettings(app.config.state_dir)
        self.assertEqual(installed.get("search"), "Offline")
        self.assertEqual(installed.draft(app.config.project), app._draft())
        app._open_project("Research")
        self.assertEqual(app._draft(), "")
        self.assertEqual(app.state.list_tasks(), [])

    def test_web_answer_source_opens_and_is_kept_in_display_history(self):
        server = self.enterContext(fixture_server(respond))
        app = self.launch(f"http://127.0.0.1:{server.server_port}", fixture_web=True)
        self.send(CURRENT)
        self.wait(lambda: app.turn is None)
        self.assertIn("$12", app.last_reply)
        app.sources_button.invoke()
        list_window = next(w for w in self.root.winfo_children() if w.winfo_class() == "Toplevel"
                           and w.title().startswith("Sources"))
        layout = list_window.winfo_children()[0]
        with patch("jarvis.desktop_app.webbrowser.open", return_value=True) as opened:
            layout.winfo_children()[-1].invoke()
            opened.assert_called_once_with(OFFICIAL)
        rows = app.state.history(app.task)
        self.assertTrue(rows[0]["links"])
        self.assertEqual(app.state.snapshot(app.task, 4)[2], [])
        app._load_task(app.task)
        self.assertEqual(app.links[0].target, OFFICIAL)

    def test_knowledge_folder_and_pdf_page_link(self):
        folder = self.folder / "reference"
        folder.mkdir()
        document = folder / "clinic.pdf"
        pdf_fixture(document)
        server = self.enterContext(fixture_server(lambda _messages: "The lighthouse interval is seventeen days [D1]."))
        app = self.launch(f"http://127.0.0.1:{server.server_port}")
        app.open_knowledge()
        with patch("jarvis.desktop.filedialog.askdirectory", return_value=str(folder)):
            app.knowledge.pick.invoke()
        self.wait(lambda: app.knowledge.info["document_count"] == 1)
        app.knowledge_window.withdraw()
        app.document.invoke()
        self.send("What is the lighthouse interval?")
        self.wait(lambda: app.turn is None)
        self.assertTrue(app.links, app.notice.get())
        self.assertEqual(app.links[0].target, document)
        self.assertEqual(app.links[0].location.lower(), "page 2")
        with (patch("jarvis.desktop_app.webbrowser.open", return_value=True) as browser,
              patch("jarvis.desktop_app.os.startfile") as system_open):
            app.open_link(app.links[0])
            browser.assert_called_once_with(document.resolve().as_uri() + "#page=2")
            system_open.assert_not_called()

    def test_voice_button_and_stop_abort_active_playback(self):
        mic, speech, output = FixtureMic(), FixtureSpeech(), FixtureSpeaker(hold=True)
        server = self.enterContext(fixture_server())
        app = self.launch(f"http://127.0.0.1:{server.server_port}",
                          voice=lambda _config, turns: Voice(turns, mic, speech, speech, output))
        app.talk.invoke()
        self.wait(mic.reading.is_set)
        self.wait(lambda: "mic on" in app.activity.get())
        app.talk.invoke()
        mic.release_frame.set()
        self.wait(output.playing.is_set)
        app.stop_button.invoke()
        self.wait(lambda: app.activity.get().startswith("Canceled"))
        self.assertTrue(output.aborted)

    def test_screen_preview_reviews_the_same_pixels_without_recapture(self):
        app = self.launch()
        app.open_screen()
        screen = app.screen
        request = Capture("monitor", monitor=1)
        frame = Frame(Image.new("RGB", (90, 55), "#123456"), Rect(0, 0, 90, 55), "Fixture monitor", False)
        screen.targets = [("Fixture monitor", request)]
        screen.target.set("Fixture monitor")
        screen.ocr_only.set(True)
        with patch("jarvis.screen_desktop.DesktopCapture") as capture:
            capture.return_value.grab.return_value = frame
            screen.review.invoke()
            self.wait(lambda: screen.preview is not None)
            self.assertIs(screen.preview[1], frame)
            screen.analyze.invoke()
            self.wait(lambda: screen.cancel is None)
            self.assertEqual(capture.return_value.grab.call_count, 1)
        self.assertIn("no readable evidence", screen.status.get().lower())

    def test_source_links_show_scripts_as_text_instead_of_running_them(self):
        with patch("jarvis.desktop_app.os.startfile") as started,                 patch("jarvis.desktop_app.subprocess.Popen") as shown:
            for name in ("run.bat", "tool.js", "job.py", "page.html", "setup.ps1"):
                open_document(Path(name))
            started.assert_not_called()
            self.assertEqual([Path(call.args[0][0]).name for call in shown.call_args_list], ["notepad.exe"] * 5)
            open_document(Path("guide.md"))
            started.assert_called_once_with(Path("guide.md"))

    def test_saved_artifact_opens_from_project_window(self):
        app = self.launch()
        folder = app.config.config_dir / app.config.tools["draft_root"]
        folder.mkdir(exist_ok=True, parents=True)
        file = folder / "desktop-test.md"
        file.write_text("synthetic draft", encoding="utf-8")
        with patch("jarvis.desktop_app.os.startfile") as opened:
            app.open_artifacts()
            window = next(w for w in self.root.winfo_children() if w.winfo_class() == "Toplevel"
                          and w.title().startswith("Saved artifacts"))
            window.winfo_children()[0].winfo_children()[-1].invoke()
            opened.assert_called_once_with(file.resolve())

    def test_windows_action_stop_can_cancel_after_the_first_approved_step(self):
        app = self.launch()
        app.open_apps()
        panel = app.apps
        panel.value.set("Workshop fixture")
        panel.inspect_button.invoke()
        self.wait(lambda: panel.preview is not None, timeout=20)
        original = AppInteraction.apply

        def apply_with_observable_step(interaction, preview, cancel, on_progress):
            def progress(step):
                on_progress(step)
                if step == STEPS[0]:
                    cancel.wait(5)

            return original(interaction, preview, cancel, progress)

        with patch.object(AppInteraction, "apply", apply_with_observable_step):
            panel.approve_button.invoke()
            self.wait(lambda: panel.status.get() == STEPS[0], timeout=20)
            panel.stop_button.invoke()
            self.wait(lambda: panel.cancel is None, timeout=20)
        self.assertEqual(panel.status.get(), "Stopped")
        self.assertFalse(panel.interaction.app.settings.exists())
        panel.interaction.app.dispose()
