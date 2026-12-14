"""Test opt-in and echo interlocks with scripted scores and microphone frames."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import monotonic, sleep

from jarvis.config import Config, JarvisError
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.voice import Voice
from jarvis.wake import WAKE_FILES, Endpoint, WakeDetector, keep_models
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.test_voice import ANSWER, PROMPT, FixtureSpeaker, FixtureSpeech


class WakeMic:
    def __init__(self):
        self.opened, self.closed = Event(), Event()
        self.frames = Queue()
        self.sessions = 0

    @contextmanager
    def open(self):
        self.closed.clear()
        self.opened.set()
        self.sessions += 1
        try:
            yield self
        finally:
            self.opened.clear()
            self.closed.set()

    def read(self):
        try:
            return self.frames.get(timeout=0.02)
        except Empty:
            return ""

    @staticmethod
    def pending():
        return ()


class ScriptedWake:
    @staticmethod
    def reset():
        pass

    @staticmethod
    def detect(frame):
        return frame == "wake"

    @staticmethod
    def probability(frame):
        return 0.9 if frame else 0.1


class WakeTests(unittest.TestCase):
    def test_models_in_the_python_package_are_kept_outside_it(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        package, kept = folder / "package", folder / "voice-models" / "wake"
        keep_models(kept, package)
        self.assertFalse(kept.exists())
        package.mkdir()
        for name in WAKE_FILES:
            (package / name).write_bytes(b"downloaded")
        kept.mkdir(parents=True)
        (kept / WAKE_FILES[0]).write_bytes(b"already kept")
        (kept / f"{WAKE_FILES[1]}.part").write_bytes(b"cut")
        keep_models(kept, package)
        self.assertEqual([(kept / name).read_bytes() for name in WAKE_FILES], [b"already kept"] + [b"downloaded"] * 3)
        self.assertEqual(len(list(kept.iterdir())), len(WAKE_FILES))

    def test_false_wake_scores_and_silero_endpoint_contract(self):
        import numpy as np

        detector = WakeDetector(0.65, "unused")
        scores = iter([0.12, 0.76, 0.21, 0.68, 0.2, 0.88, 0.93])
        class Backend:
            @staticmethod
            def predict(samples):
                assert samples.dtype == np.int16 and len(samples) == 1280
                return {"hey_jarvis_v0.1": next(scores)}

        detector.model = Backend()
        found = [detector.detect(np.zeros(1280, dtype=np.float32)) for _ in range(7)]
        self.assertEqual(found, [False] * 6 + [True])
        endpoint = Endpoint(ScriptedWake.probability)
        self.assertFalse(any(endpoint.feed(frame) for frame in ("", "voice", "voice", "", "voice")))
        self.assertFalse(any(endpoint.feed("") for _ in range(7)))
        self.assertTrue(endpoint.feed(""))
        self.assertAlmostEqual(endpoint.delay, 0.64)
        self.assertEqual(endpoint.audio(), ["", "voice", "voice", "", "voice", "", ""])
        silent = Endpoint(ScriptedWake.probability)
        self.assertFalse(any(silent.feed("") for _ in range(29)))
        self.assertTrue(silent.feed(""))
        self.assertFalse(silent.audio())

    def controller(self, speech, output, mic):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        server = self.enterContext(fixture_server())
        config = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
        state = State(folder / "test.sqlite3", config.project)
        task = state.create("admin", "Run a synthetic wake-word check")
        turns = Turns(config, state, make_runtime(config, config.backend))
        controller = Voice(turns, mic, speech, speech, output, wake=ScriptedWake())
        self.addCleanup(controller.close)
        return controller, task, server

    def test_playback_and_echo_holdoff_prevent_wake_audio(self):
        mic, output = WakeMic(), FixtureSpeaker(hold=True)
        class Speech(FixtureSpeech):
            @staticmethod
            def transcribe(frames, cancel):
                return "Hey Jarvis, " + next(frame for frame in frames if frame)

        voice, task, server = self.controller(Speech(), output, mic)
        self.assertFalse(mic.opened.wait(0.15))
        voice.set_wake(task)
        self.assertTrue(mic.opened.wait(3))
        for frame in ("wake", PROMPT, PROMPT, *[""] * 8):
            mic.frames.put(frame)
        self.assertTrue(output.playing.wait(5), voice.snapshot())
        self.assertTrue(mic.closed.is_set())
        self.assertFalse(voice.wake_info()[2])
        # A scripted speaker echo contains the same trigger frame. There is no open device to deliver it.
        echo = "wake"
        if mic.opened.is_set():
            mic.frames.put(echo)
        output.stopped.set()
        self.assertFalse(mic.opened.wait(0.25))
        self.assertTrue(mic.opened.wait(2))
        self.assertEqual(len(server.requests), 1)
        self.assertIn(ANSWER, voice.snapshot()[-1])
        voice.set_wake()
        self.assertTrue(mic.closed.wait(1))

    def test_a_replayed_answer_cannot_wake_jarvis(self):
        mic, output = WakeMic(), FixtureSpeaker(hold=True)
        voice, task, server = self.controller(FixtureSpeech(), output, mic)
        voice._last_spoken_text = "Say Hey Jarvis to start."
        voice.set_wake(task)
        self.assertTrue(mic.opened.wait(3))
        self.assertTrue(voice.replay_last())
        self.assertTrue(output.playing.wait(3))
        self.assertTrue(mic.closed.wait(1))
        sessions = mic.sessions
        self.assertFalse(mic.opened.wait(0.25))
        output.stopped.set()
        self.assertFalse(mic.opened.wait(0.25))  # The end of the sound may still be in the room.
        self.assertTrue(mic.opened.wait(2))
        self.assertEqual((mic.sessions, voice.active, server.requests), (sessions + 1, None, []))

    def test_a_second_replay_ends_the_first(self):
        canceled = []

        class Output(FixtureSpeaker):
            def play(self, turn_id, audio, rate, cancel, first_audio):
                self.played.append((turn_id, audio))
                canceled.append(cancel)
                self.playing.set()
                cancel.wait(3)

        output = Output()
        voice, _task, _server = self.controller(FixtureSpeech(), output, WakeMic())
        voice._last_spoken_text = "Blue copper."
        self.assertTrue(voice.replay_last())
        self.assertTrue(output.playing.wait(3))
        output.playing.clear()
        self.assertTrue(voice.replay_last())
        self.assertTrue(output.playing.wait(3))
        self.assertEqual([cancel.is_set() for cancel in canceled], [True, False])
        voice.stop()
        self.assertTrue(canceled[1].is_set())

    def test_wake_uses_local_answer_without_tool_or_screen(self):
        mic, speaker = WakeMic(), FixtureSpeaker()
        voice, task, server = self.controller(FixtureSpeech(), speaker, mic)
        turn = voice.submit_audio(task, ["Hey Jarvis, review my screenshot now"], source="wake")
        self.assertTrue(turn.finished.wait(5))
        self.assertEqual(turn.phase, "Ready")
        wire = server.requests[-1][1]
        self.assertNotIn("tools", wire)
        self.assertNotIn("response_format", wire)
        self.assertEqual(wire["messages"][-1]["role"], "user")
        self.assertIn("review my screenshot now", wire["messages"][-1]["content"])

    def test_device_failure_reports_status_without_running_a_turn(self):
        class Disconnected:
            @staticmethod
            @contextmanager
            def open():
                raise JarvisError("Microphone disconnected.")
                yield

        voice, task, server = self.controller(FixtureSpeech(), FixtureSpeaker(), Disconnected())
        turn = voice.start(task)
        self.assertTrue(turn.finished.wait(3))
        self.assertEqual(voice.snapshot()[1:3], ("Error", "Microphone disconnected."))
        self.assertFalse(server.requests)


if __name__ == "__main__":
    unittest.main()
