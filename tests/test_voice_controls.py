"""Voice controls behind the desktop adapter: states, mute, replay, device changes, sleep and echo holdoff."""

from __future__ import annotations

from contextlib import contextmanager
import os
import tempfile
from threading import Event
from time import monotonic, perf_counter, sleep
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config, JarvisError
from jarvis.voice import FRAME, Voice
from jarvis.wake import ECHO_HOLDOFF
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server

PROMPT = "Return exactly these four words with the spaces and no punctuation: blue copper maple north"
ANSWER = "blue copper maple north"


class ControllableMic:
    """Deterministic microphone fixture supporting audio levels, unplugging, device switching, and resume."""

    def __init__(self, *, available: bool = True, device=None) -> None:
        self.device = device
        self.available = available
        self.fail_mid_capture = False
        self.empty_capture = False
        self.refresh_count = 0
        self.opened_devices: list = []
        self.reading = Event()
        self.release_frame = Event()
        self._frame = np.full(FRAME, 0.25, dtype=np.float32)

    def check_available(self) -> tuple[bool, str]:
        if not self.available:
            return False, "No microphone input device detected. Connect a microphone and check Windows sound settings."
        return True, f"Input ready: Mock Mic ({self.device})"

    def refresh_devices(self) -> None:
        self.refresh_count += 1

    @contextmanager
    def open(self):
        if not self.available:
            raise JarvisError("Cannot use the microphone. Check Windows sound settings, permissions and input device.")
        self.opened_devices.append(self.device)
        yield self

    def read(self):
        self.reading.set()
        if self.fail_mid_capture:
            raise JarvisError("No microphone data arrived. Check the Windows input device and permissions.")
        self.release_frame.wait(2.0)
        if self.empty_capture:
            return None
        return self._frame

    @staticmethod
    def pending():
        return ()


class PartialSpeechFixture:
    """STT + TTS fixture supporting live partial transcription callbacks."""

    def __init__(self, transcript: str = PROMPT, *, emit_partial: bool = True, return_empty: bool = False) -> None:
        self.transcript = transcript
        self.emit_partial = emit_partial
        self.return_empty = return_empty
        self.synthesized: list[str] = []

    def transcribe(self, frames, cancel, on_partial=None):
        if cancel.is_set() or self.return_empty:
            return ""
        if on_partial is not None and self.emit_partial:
            words = self.transcript.split()
            if len(words) >= 2:
                on_partial(" ".join(words[:2]))
        return self.transcript

    def synthesize(self, text):
        self.synthesized.append(text)
        return np.zeros(1600, dtype=np.float32), 24_000


class ControllableSpeaker:
    """Deterministic speaker fixture supporting hold-for-barge-in, abort timing, and device switching."""

    def __init__(self, *, hold: bool = False, device=None) -> None:
        self.hold = hold
        self.device = device
        self.playing = Event()
        self.stopped = Event()
        self.played: list[tuple[str, object]] = []
        self.played_devices: list = []
        self.aborted: list[str] = []

    def check_available(self) -> tuple[bool, str]:
        return True, f"Output ready: Mock Speaker ({self.device})"

    def abort(self, turn_id):
        self.aborted.append(turn_id)
        self.stopped.set()

    def play(self, turn_id, audio, _rate, cancel, first_audio):
        if cancel.is_set():
            return
        self.played.append((turn_id, audio))
        self.played_devices.append(self.device)
        first_audio(perf_counter())
        self.playing.set()
        if self.hold:
            self.stopped.wait(3.0)


class FakeWakeDetector:
    """Deterministic wake detector honoring the real consecutive>=2 false-activation guard."""

    def __init__(self, scores: list[float] | None = None, threshold: float = 0.65) -> None:
        self.threshold = threshold
        self.scores = list(scores or [])
        self.consecutive = 0
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1
        self.consecutive = 0

    def detect(self, _frame) -> bool:
        score = self.scores.pop(0) if self.scores else 0.0
        self.consecutive = self.consecutive + 1 if score >= self.threshold else 0
        return self.consecutive >= 2

    def probability(self, _frame) -> float:
        return 0.0


class VoiceControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = QApplication.instance() or QApplication([])
        folder = self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
        server = self.enterContext(fixture_server())
        config = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
        self.context = ShellContext.create(config, auto_connect_quit=False)
        self.addCleanup(self.context.adapter.shutdown, timeout=2.0)
        self.adapter = self.context.adapter
        self.task_id = self.context.state.create("admin", "Voice test thread")
        self.states: list[str] = []
        self.adapter.voice_state_changed.connect(lambda event: self.states.append(event.state))

    def attach(self, *, mic=None, speech=None, speaker=None, wake=None):
        mic, speech, speaker = mic or ControllableMic(), speech or PartialSpeechFixture(), speaker or ControllableSpeaker()
        voice = Voice(self.context.turns, mic, speech, speech, speaker, wake=wake, governor=self.context.governor)
        self.context.attach_voice(voice)
        return voice, mic, speaker

    def wait(self, condition, timeout: float = 5.0) -> None:
        stop = monotonic() + timeout
        while not condition() and monotonic() < stop:
            self.app.processEvents()
            sleep(0.01)
        self.assertTrue(condition(), f"Timed out. States seen: {self.states}")

    def talk(self, mic):
        """Record one frame, release and let the turn run."""
        turn = self.adapter.start_voice_ptt(self.task_id, offline=True)
        self.assertTrue(mic.reading.wait(2.0))
        self.adapter.release_voice_ptt(turn)
        mic.release_frame.set()
        return turn

    def test_push_to_talk_reports_each_state_and_interrupts_quickly(self) -> None:
        voice, mic, speaker = self.attach(speaker=ControllableSpeaker(hold=True))
        self.assertIsNone(voice.wake_task)  # The wake phrase is off until someone turns it on.
        turn = self.talk(mic)
        self.assertTrue(speaker.playing.wait(5.0))
        self.wait(lambda: self.states[-1:] == ["Speaking"])
        self.assertEqual(voice.snapshot()[3], PROMPT)
        self.assertFalse(voice.mic_open)
        self.adapter.interrupt_voice()
        self.assertTrue(turn.finished.wait(5.0))
        self.wait(lambda: self.states[-1:] == ["Interrupted"])
        self.assertIn("Listening", self.states)
        self.assertLess(turn.interrupt_latency_ms, 100.0)

    def test_mute_keeps_the_text_turn_and_replay_speaks_it(self) -> None:
        voice, mic, speaker = self.attach()
        self.adapter.set_voice_muted(True)
        self.assertTrue(voice.muted)
        self.assertTrue(self.talk(mic).finished.wait(5.0))
        self.assertIn(ANSWER, self.context.state.history(self.task_id)[-1]["final_text"])
        self.assertEqual(speaker.played, [])
        self.adapter.set_voice_muted(False)
        self.assertTrue(self.adapter.replay_voice_last())
        self.assertTrue(speaker.playing.wait(3.0))
        self.assertEqual(len(speaker.played), 1)

    def test_missing_and_unplugged_microphone_recovers(self) -> None:
        voice, mic, _speaker = self.attach(mic=ControllableMic(available=False))
        self.assertFalse(self.adapter.check_voice_availability()[0])
        self.wait(lambda: self.states[-1:] == ["Unavailable"])
        mic.available = True
        self.assertTrue(self.adapter.check_voice_availability()[0])
        self.wait(lambda: self.states[-1:] == ["Ready"])
        mic.fail_mid_capture = True
        turn = self.adapter.start_voice_ptt(self.task_id, offline=True)
        self.assertTrue(turn.finished.wait(3.0))
        self.wait(lambda: self.states[-1:] == ["Unavailable"])
        self.assertFalse(voice.mic_open)

    def test_device_changes_apply_to_the_next_turn(self) -> None:
        _voice, mic, speaker = self.attach()
        self.adapter.set_voice_input_device(1)
        self.adapter.set_voice_output_device(3)
        self.assertTrue(self.talk(mic).finished.wait(5.0))
        self.assertEqual(mic.opened_devices[-1], 1)
        self.assertEqual(speaker.played_devices[-1], 3)

    def test_sleep_stops_speech_and_resume_refreshes_devices(self) -> None:
        voice, mic, speaker = self.attach(speaker=ControllableSpeaker(hold=True))
        turn = voice.submit_audio(self.task_id, [np.full(FRAME, 0.2, dtype=np.float32)])
        self.assertTrue(speaker.playing.wait(5.0))
        self.adapter.on_voice_system_suspend()
        self.assertTrue(turn.finished.wait(3.0))
        self.wait(lambda: self.states[-1:] == ["Unavailable"])
        self.assertEqual(speaker.aborted, [turn.id])
        self.assertTrue(self.adapter.on_voice_system_resume()[0])
        self.assertGreaterEqual(mic.refresh_count, 1)
        self.wait(lambda: self.states[-1:] != ["Unavailable"])
        self.assertTrue(voice.available and not voice.suspended)

    def test_wake_waits_out_the_echo_after_an_empty_turn(self) -> None:
        voice, _mic, _speaker = self.attach(speech=PartialSpeechFixture(return_empty=True), wake=FakeWakeDetector())
        turn = voice.submit_audio(self.task_id, [np.zeros(FRAME, dtype=np.float32)])
        self.assertTrue(turn.finished.wait(3.0))
        self.assertEqual(voice.snapshot()[1], "Ready")
        self.assertEqual(self.context.state.history(self.task_id), [])
        voice.wake_task = self.task_id
        self.assertGreater(ECHO_HOLDOFF, 0.0)
        self.assertFalse(voice._wake_ready(self.task_id))


if __name__ == "__main__":
    unittest.main()
