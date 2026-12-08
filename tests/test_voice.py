"""Push-to-talk fixtures use the normal controller and shared turn entry point."""

import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from time import monotonic, sleep

from jarvis.config import Config
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.voice import Clauses, SPEECH_QUEUE, Voice
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.tool_fixture_server import tool_server


PROMPT = "Return exactly these four words with the spaces and no punctuation: blue copper maple north"
ANSWER = "blue copper maple north"


class FixtureMic:
    def __init__(self):
        self.reading = Event()
        self.release_frame = Event()

    @contextmanager
    def open(self):
        yield self

    def read(self):
        self.reading.set()
        self.release_frame.wait(2)
        return PROMPT

    @staticmethod
    def pending():
        return ()


class FixtureSpeech:
    @staticmethod
    def transcribe(frames, cancel):
        return frames[0]

    @staticmethod
    def synthesize(text):
        return text, 24_000


class FixtureSpeaker:
    def __init__(self, hold=False):
        self.hold = hold
        self.playing = Event()
        self.stopped = Event()
        self.played = []
        self.aborted = []

    def abort(self, turn_id):
        self.aborted.append(turn_id)
        self.stopped.set()

    def play(self, turn_id, audio, _rate, cancel, first_audio):
        from time import perf_counter

        if cancel.is_set():
            return
        self.played.append((turn_id, audio))
        first_audio(perf_counter())
        self.playing.set()
        if self.hold:
            self.stopped.wait(3)


class PushToTalkTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        server = self.enterContext(fixture_server())
        self.server = server
        config = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
        self.state = State(Path(folder) / "state.sqlite3", config.project)
        self.task = self.state.create("admin", "Test speaking through a real turn")
        self.turns = Turns(config, self.state, make_runtime(config, config.backend))

    def controller(self, speaker):
        microphone = FixtureMic()
        speech = FixtureSpeech()
        voice = Voice(self.turns, microphone, speech, speech, speaker)
        self.addCleanup(voice.close)
        return voice, microphone

    def test_push_to_talk_and_followup(self):
        output = FixtureSpeaker()
        voice, mic = self.controller(output)
        turn = voice.start(self.task, offline=True)
        self.assertTrue(mic.reading.wait(2))
        self.assertEqual(voice.snapshot()[1], "Recording")
        voice.release(turn)
        mic.release_frame.set()
        self.assertTrue(turn.finished.wait(5))
        self.assertIn(ANSWER, turn.text)
        self.assertEqual(output.played, [(turn.id, ANSWER)])
        self.assertEqual(voice.snapshot()[1], "Ready")
        other = voice.submit_audio(self.task, [PROMPT])
        self.assertTrue(other.finished.wait(5))
        self.assertNotEqual(other.id, turn.id)

    def test_interrupt_aborts_playback_and_drains_queued_clauses(self):
        output = FixtureSpeaker(hold=True)
        voice, _ = self.controller(output)
        first = voice.submit_audio(self.task, ["List the numbers from 1 to 500 in order, one number per line."])
        self.assertTrue(output.playing.wait(5))
        deadline = monotonic() + 3
        while not first.speech.full() and monotonic() < deadline:
            sleep(0.01)
        self.assertTrue(first.speech.full())
        voice.stop()
        self.assertTrue(first.finished.wait(5))
        self.assertTrue(first.speech.empty())
        self.assertTrue(first.audio.empty())
        self.assertEqual(first.phase, "Canceled")
        self.assertEqual(output.aborted, [first.id])
        self.assertEqual({turn_id for turn_id, _ in output.played}, {first.id})
        self.assertLessEqual(first.speech.maxsize, SPEECH_QUEUE)
        output.hold = False
        second = voice.submit_audio(self.task, [PROMPT])
        self.assertTrue(second.finished.wait(5))
        self.assertNotEqual(second.id, first.id)
        self.assertEqual(sum(turn_id == first.id for turn_id, _ in output.played), 1)

    def test_cancel_tool_stream_before_terminal_leaves_no_write_then_retry_commits_once(self):
        with tempfile.TemporaryDirectory() as folder, tool_server() as server:
            config = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
            state = State(config.state_dir / "jarvis.sqlite3", config.project)
            task = state.create("admin", "Create a local draft")
            turns = Turns(config, state, make_runtime(config, config.backend))
            voice, _ = self.controller(FixtureSpeaker())
            voice.turns = turns
            # Ask for native tool fragments to hold an otherwise complete proposal at its finish event.
            class NativeTurns:
                @staticmethod
                def ask(*args, **kwargs):
                    return turns.ask(*args, **(kwargs | {"tool_mode": "native"}))

            voice.turns = NativeTurns()
            request = "Create draft.md\nfixture=tool_timeout"
            first = voice.submit_audio(task, [request])
            self.assertTrue(server.waiting.wait(5))
            voice.stop()
            self.assertTrue(first.finished.wait(5))
            path = config.state_dir / "drafts" / "draft.md"
            self.assertFalse(path.exists())
            server.release.set()
            second = voice.submit_audio(task, [request])
            self.assertTrue(second.finished.wait(5))
            self.assertTrue(path.exists(), second.detail)
            before = path.stat().st_mtime_ns
            third = voice.submit_audio(task, [request])
            self.assertTrue(third.finished.wait(5))
            self.assertIn("replayed", third.text)
            self.assertEqual(path.stat().st_mtime_ns, before)

    def test_clause_boundary_across_tokens_and_bounded_long_text(self):
        clauses = Clauses()
        self.assertEqual(list(clauses.feed("Dr.")), [])
        self.assertEqual(list(clauses.feed(" Gray found it. Next")), ["Dr. Gray found it."])
        self.assertEqual(list(clauses.feed(" step!", final=True)), ["Next step!"])
        self.assertEqual(list(clauses.feed("x" * 500, final=True)), ["x" * 240, "x" * 240, "x" * 20])


if __name__ == "__main__":
    unittest.main()
