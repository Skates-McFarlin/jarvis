"""Validate the manual Antigravity handoff through CLI and Windows desktop entry points."""

import json
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

from jarvis.config import Config, JarvisError
from jarvis.handoff import export_spec, validate_export
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.tray import VoiceWindow
from jarvis.turns import Turns
from jarvis.voice import Voice
from tests.baseline import ROOT, fixture_config, invoke
from tests.fixture_server import fixture_server
from tests.test_voice import ANSWER, FixtureMic, FixtureSpeaker, FixtureSpeech


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config_path = fixture_config(self.root, "http://127.0.0.1:8080")
        self.config = Config.load(self.config_path)
        self.source = self.root / "input.json"
        self.input = json.loads((ROOT / "fixtures" / "spec.json").read_text(encoding="utf-8"))
        self.approved = self.root / "approved.md"
        self.approved.write_text("Fixture evidence.", encoding="utf-8")
        self.input["approved_inputs"] = ["approved.md"]

    def write(self):
        self.source.write_text(json.dumps(self.input), encoding="utf-8")
        return self.source

    def test_cli_round_trip_binds_project_scope_ids_and_input_hashes(self):
        receipt = json.loads(invoke(self.config_path, "spec", "export", str(self.write())))
        folder = Path(receipt["bundle"])
        self.assertEqual(folder.parent, self.root / "docs" / "specs")
        manifest = json.loads(invoke(self.config_path, "spec", "verify", str(folder)))
        markdown = (folder / "spec.md").read_text(encoding="utf-8")
        self.assertEqual(receipt["state"], "prepared")
        self.assertEqual(manifest["execution"], "manual-review")
        self.assertEqual(manifest["job_id"], folder.name)
        self.assertEqual(manifest["specification"], self.input)
        self.assertIn("## Acceptance criteria", markdown)
        self.assertIn("**AC-2**", markdown)
        self.assertNotIn(self.approved.read_text(encoding="utf-8"), markdown)

    def test_bad_specs_fail_before_publishing(self):
        valid = self.input.copy()
        cases = ({"acceptance": []}, {"acceptance": self.input["acceptance"] * 2},
                 {"approved_inputs": ["../outside.md"]}, {"edit_scope": ["C:/Windows"]},
                 {"approved_inputs": ["missing.md"]}, {"run": True},
                 {"objective": "An objective\n# Forged heading"})
        for patch_fields in cases:
            with self.subTest(fields=patch_fields):
                self.input = valid | patch_fields
                with self.assertRaises(JarvisError):
                    export_spec(self.config, self.write())
        self.assertFalse((self.root / "docs").exists())

    def test_tampered_markdown_and_changed_input_fail_verification(self):
        published = export_spec(self.config, self.write())
        markdown = published / "spec.md"
        saved = markdown.read_bytes()
        markdown.write_bytes(saved + b"\n")
        with self.assertRaisesRegex(JarvisError, "does not match"):
            validate_export(self.config, published)
        markdown.write_bytes(saved)
        self.approved.write_text("New evidence.", encoding="utf-8")
        with self.assertRaisesRegex(JarvisError, "approved input changed"):
            validate_export(self.config, published)

    @unittest.skipUnless(sys.platform == "win32", "Windows tray window fixture")
    def test_desktop_controls_run_voice_cancel_and_export(self):
        try:
            window = tk.Tk()
        except tk.TclError:
            self.skipTest("Tk cannot open this Windows session.")
        window.withdraw()
        server = self.enterContext(fixture_server())
        config = Config.load(fixture_config(self.root, f"http://127.0.0.1:{server.server_port}"))
        state = State(config.state_dir / "jarvis.sqlite3", config.project)
        mic, speaker, speech = FixtureMic(), FixtureSpeaker(hold=True), FixtureSpeech()
        voice = Voice(Turns(config, state, make_runtime(config, config.backend)), mic, speech, speech, speaker)

        class Icon:
            def __init__(self, _events):
                self.status = None

            def close(self):
                pass

        app = VoiceWindow(window, config, voice=voice, create_icon=Icon)
        self.addCleanup(app.close)

        def pump_until(condition, limit=5):
            until = monotonic() + limit
            while monotonic() < until:
                window.update()
                if condition():
                    return
                sleep(0.01)
            self.fail(f"Timed out waiting for tray outcome. {voice.snapshot()}")

        frame = window.winfo_children()[0]
        tools = frame.grid_slaves(row=3)[0]
        talk, cancel = tools.winfo_children()[:2]
        window.update()
        talk.event_generate("<ButtonPress-1>", x=10, y=10)
        pump_until(lambda: mic.reading.is_set() and "microphone on" in app.phase.get())
        talk.event_generate("<ButtonRelease-1>", x=10, y=10)
        mic.release_frame.set()
        pump_until(speaker.playing.is_set)
        pump_until(lambda: ANSWER in app.transcript.get("1.0", "end"))
        cancel.invoke()
        pump_until(lambda: "Canceled" in app.phase.get())
        self.assertTrue(speaker.stopped.is_set())

        self.write()
        with patch("jarvis.tray.filedialog.askopenfilename", return_value=str(self.source)), \
                patch("jarvis.tray.messagebox.showinfo") as confirmed:
            app.events.put(("export", None))
            pump_until(lambda: confirmed.called)
        exported, = (self.root / "docs" / "specs").iterdir()
        self.assertEqual(validate_export(config, exported).execution, "manual-review")


if __name__ == "__main__":
    unittest.main()
