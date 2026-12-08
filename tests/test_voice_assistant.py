"""Comprehensive tests and Windows verification suite for the compact Voice-First Assistant window."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
from threading import Event
from time import monotonic, perf_counter, sleep
import unittest

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from jarvis.config import Config, JarvisError
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager
from jarvis.ui.tokens import ThemeMode
from jarvis.ui.voice_assistant import VoiceAssistantWindow, VoiceLevelMeter
from jarvis.voice import FRAME, RATE, Voice, map_voice_phase
from jarvis.voice_devices import AudioDeviceInfo
from jarvis.wake import ECHO_HOLDOFF, WakeDetector
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server

PROMPT = "Return exactly these four words with the spaces and no punctuation: blue copper maple north"
ANSWER = "blue copper maple north"


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    assert isinstance(app, QApplication)
    return app


def _process_until(predicate, timeout: float = 3.0) -> bool:
    app = _ensure_qapp()
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        sleep(0.01)
    app.processEvents()
    return bool(predicate())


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


MOCK_DEVICES = [
    AudioDeviceInfo(0, "USB Studio Mic", "input", "Windows WASAPI", 48000.0, is_default=True),
    AudioDeviceInfo(1, "Headset Mic", "input", "Windows WASAPI", 48000.0, is_default=False),
    AudioDeviceInfo(2, "Desk Speakers", "output", "Windows WASAPI", 48000.0, is_default=True),
    AudioDeviceInfo(3, "Bluetooth Headphones", "output", "Windows WASAPI", 48000.0, is_default=False),
]


class VoiceAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _ensure_qapp()
        self.theme_manager = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT)
        self.tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        self.server = self.enterContext(fixture_server())
        self.config = Config.load(fixture_config(self.tmpdir, f"http://127.0.0.1:{self.server.server_port}"))
        self.context = ShellContext.create(self.config, auto_connect_quit=False)
        self.task_id = self.context.state.create("admin", "Voice test thread")

    def tearDown(self) -> None:
        self.context.adapter.shutdown(timeout=2.0)

    def _attach_voice(
        self,
        *,
        mic: ControllableMic | None = None,
        speech: PartialSpeechFixture | None = None,
        speaker: ControllableSpeaker | None = None,
        wake=None,
    ):
        mic = mic or ControllableMic()
        speech = speech or PartialSpeechFixture()
        speaker = speaker or ControllableSpeaker()
        voice = Voice(self.context.turns, mic, speech, speech, speaker, wake=wake, governor=self.context.governor)
        self.context.attach_voice(voice)
        return voice, mic, speech, speaker

    def test_no_inline_set_style_sheet_in_voice_assistant(self) -> None:
        src = Path("jarvis/ui/voice_assistant.py").read_text(encoding="utf-8")
        self.assertNotIn("setStyleSheet(", src)

    def test_standalone_voice_window_runs_independently_and_displays_real_states(self) -> None:
        voice, mic, _speech, speaker = self._attach_voice(speaker=ControllableSpeaker(hold=True))
        win = VoiceAssistantWindow(
            self.context,
            self.theme_manager,
            active_task_id=self.task_id,
            owns_adapter=False,
            device_lister=lambda _kind: MOCK_DEVICES,
        )
        self.addCleanup(win.close)
        win.show()

        # Wake word is strictly optional and disabled by default
        self.assertFalse(win.wake_enabled)
        self.assertFalse(win.wake_checkbox.isChecked())
        self.assertEqual(win.voice_state, "Ready")
        self.assertEqual(win.mic_status_label.text(), "Mic Off")
        self.assertFalse(win.level_meter.is_animating)

        seen_states: list[str] = []
        win.state_changed.connect(seen_states.append)

        # 1. Listening
        turn = win.start_push_to_talk(offline=True)
        self.assertIsNotNone(turn)
        self.assertTrue(mic.reading.wait(2.0))
        self.assertTrue(_process_until(lambda: win.voice_state == "Listening"))
        self.assertEqual(win.state_badge.text(), "Listening")
        self.assertTrue(win.mic_open)
        self.assertEqual(win.mic_status_label.text(), "Mic Active")
        self.assertTrue(win.level_meter.is_animating)

        # 2. Release -> Processing -> Speaking
        win.release_push_to_talk()
        mic.release_frame.set()
        self.assertTrue(speaker.playing.wait(5.0))
        self.assertTrue(_process_until(lambda: win.voice_state == "Speaking"))
        self.assertEqual(win.state_badge.text(), "Speaking")
        self.assertFalse(win.mic_open)
        self.assertEqual(win.mic_status_label.text(), "Mic Off")
        self.assertIn(PROMPT, win.transcript_preview.text())

        # 3. Interrupt -> Interrupted (barge-in latency check)
        win.interrupt_voice()
        self.assertTrue(turn.finished.wait(5.0))
        self.assertTrue(_process_until(lambda: win.voice_state == "Interrupted"))
        self.assertEqual(win.state_badge.text(), "Interrupted")
        self.assertIsNotNone(win.last_interrupt_latency_ms)
        self.assertLess(win.last_interrupt_latency_ms, 100.0)
        self.assertFalse(win.level_meter.is_animating)
        self.assertIn("Listening", seen_states)
        self.assertIn("Speaking", seen_states)
        self.assertIn("Interrupted", seen_states)

    def test_level_meter_fps_cap_and_paused_when_idle_or_hidden(self) -> None:
        meter = VoiceLevelMeter(self.theme_manager, fps_cap=60)
        # Strictly capped to 20-30 FPS
        self.assertGreaterEqual(meter.fps_cap, 20)
        self.assertLessEqual(meter.fps_cap, 30)
        self.assertGreaterEqual(meter.interval_ms, 33)
        self.assertLessEqual(meter.interval_ms, 50)

        meter.resize(320, 48)
        meter.show()
        self.app.processEvents()
        # Idle -> timer stopped
        self.assertFalse(meter.is_animating)

        # Active & visible -> timer running
        meter.set_voice_state("Listening")
        meter.set_level(0.7, 0.85)
        self.assertTrue(meter.is_animating)

        # Custom QPainter render works cleanly
        pixmap = QPixmap(meter.size())
        meter.render(pixmap)
        self.assertFalse(pixmap.isNull())

        # Hidden -> timer MUST stop completely
        meter.hide()
        self.app.processEvents()
        self.assertFalse(meter.is_animating)

        # Re-shown while still Listening -> timer resumes
        meter.show()
        self.app.processEvents()
        self.assertTrue(meter.is_animating)

        # Returns to idle -> timer stops
        meter.set_voice_state("Ready")
        self.assertFalse(meter.is_animating)
        meter.close()

    def test_mute_and_replay_controls(self) -> None:
        voice, mic, speech, speaker = self._attach_voice()
        win = VoiceAssistantWindow(
            self.context,
            self.theme_manager,
            active_task_id=self.task_id,
            owns_adapter=False,
            device_lister=lambda _kind: MOCK_DEVICES,
        )
        self.addCleanup(win.close)
        win.show()

        # Mute playback -> text turn still completes, speaker never plays
        win.set_muted(True)
        self.assertTrue(win.muted)
        self.assertTrue(voice.muted)

        turn = win.start_push_to_talk(offline=True)
        self.assertTrue(mic.reading.wait(2.0))
        win.release_push_to_talk()
        mic.release_frame.set()
        self.assertTrue(turn.finished.wait(5.0))
        self.assertTrue(_process_until(lambda: ANSWER in win.response_preview.text()))
        self.assertEqual(speaker.played, [])

        # Unmute and Replay -> speaker plays last assistant response
        win.set_muted(False)
        self.assertTrue(win.replay_last_response())
        self.assertTrue(speaker.playing.wait(3.0))
        self.assertEqual(len(speaker.played), 1)

    def test_seamless_handoff_between_voice_window_and_main_shell_same_thread(self) -> None:
        voice, mic, _speech, _speaker = self._attach_voice()
        shell = JarvisShellWindow(
            self.context,
            self.theme_manager,
            owns_adapter=False,
            restore_state=False,
        )
        self.addCleanup(shell.close)
        shell.open_conversation(self.task_id)

        # Opening Voice Assistant from shell shares exact same ShellContext, Adapter, Runtime, and Voice
        voice_win = shell.open_voice_assistant(show=True)
        self.assertIs(voice_win.context, shell.context)
        self.assertIs(voice_win.context.adapter, shell.context.adapter)
        self.assertIs(voice_win.context.runtime, shell.context.runtime)
        self.assertIs(voice_win.context.voice, voice)
        self.assertEqual(voice_win.active_task_id, self.task_id)

        # Complete a voice turn on the shared thread
        turn = voice_win.start_push_to_talk(offline=True)
        self.assertTrue(mic.reading.wait(2.0))
        voice_win.release_push_to_talk()
        mic.release_frame.set()
        self.assertTrue(turn.finished.wait(5.0))

        # Handoff back to main text window -> same active thread with voice turn present
        voice_win.request_handoff_to_main()
        self.assertTrue(_process_until(lambda: shell.active_task_id == self.task_id))
        history = self.context.state.history(self.task_id)
        self.assertTrue(any(ANSWER in (row.get("final_text") or "") for row in history))
        self.assertTrue(_process_until(lambda: shell.conversation_workspace.model.rowCount() >= 2))

        # Follow-up text turn via DesktopTurn stays in the exact same task_id
        handle = shell.submit_unified_turn("Follow up in text on the same thread")
        self.assertIsNotNone(handle)
        self.assertTrue(_process_until(lambda: len(self.context.state.history(self.task_id)) >= 2, timeout=5.0))

    def test_missing_and_unplugged_microphone_handling_and_recovery(self) -> None:
        mic = ControllableMic(available=False)
        voice, mic, _speech, _speaker = self._attach_voice(mic=mic)
        win = VoiceAssistantWindow(
            self.context,
            self.theme_manager,
            active_task_id=self.task_id,
            owns_adapter=False,
            device_lister=lambda _kind: [],
        )
        self.addCleanup(win.close)
        win.show()

        # Missing mic -> Unavailable state, Mic Unavailable indicator, meter timer stopped
        self.assertEqual(win.voice_state, "Unavailable")
        self.assertEqual(win.state_badge.text(), "Unavailable")
        self.assertEqual(win.mic_status_label.text(), "Mic Unavailable")
        self.assertFalse(win.level_meter.is_animating)

        # Reconnect mic -> recovers cleanly to Ready
        mic.available = True
        ok, _detail = self.context.adapter.check_voice_availability()
        self.assertTrue(ok)
        self.assertTrue(_process_until(lambda: win.voice_state == "Ready"))
        self.assertEqual(win.mic_status_label.text(), "Mic Off")

        # Mid-capture unplug -> clean transition to Unavailable without crash
        mic.fail_mid_capture = True
        turn = win.start_push_to_talk(offline=True)
        self.assertTrue(turn.finished.wait(3.0))
        self.assertTrue(_process_until(lambda: win.voice_state == "Unavailable"))
        self.assertFalse(win.mic_open)
        self.assertFalse(win.level_meter.is_animating)

    def test_live_audio_device_switching(self) -> None:
        voice, mic, _speech, speaker = self._attach_voice()
        win = VoiceAssistantWindow(
            self.context,
            self.theme_manager,
            active_task_id=self.task_id,
            owns_adapter=False,
            device_lister=lambda _kind: MOCK_DEVICES,
        )
        self.addCleanup(win.close)
        win.show()

        # Switch input to Headset Mic (index 1) and output to Bluetooth Headphones (index 3)
        in_idx = win.input_device_combo.findData(1)
        out_idx = win.output_device_combo.findData(3)
        self.assertGreaterEqual(in_idx, 0)
        self.assertGreaterEqual(out_idx, 0)

        win.input_device_combo.setCurrentIndex(in_idx)
        win._on_input_device_selected(in_idx)
        win.output_device_combo.setCurrentIndex(out_idx)
        win._on_output_device_selected(out_idx)

        self.assertEqual(mic.device, 1)
        self.assertEqual(speaker.device, 3)

        # Next PTT turn uses the newly selected devices without recreating Voice or Runtime
        turn = win.start_push_to_talk(offline=True)
        self.assertTrue(mic.reading.wait(2.0))
        win.release_push_to_talk()
        mic.release_frame.set()
        self.assertTrue(turn.finished.wait(5.0))
        self.assertEqual(mic.opened_devices[-1], 1)
        self.assertEqual(speaker.played_devices[-1], 3)

    def test_windows_sleep_and_resume_recovery(self) -> None:
        voice, mic, _speech, speaker = self._attach_voice(speaker=ControllableSpeaker(hold=True))
        win = VoiceAssistantWindow(
            self.context,
            self.theme_manager,
            active_task_id=self.task_id,
            owns_adapter=False,
            device_lister=lambda _kind: MOCK_DEVICES,
        )
        self.addCleanup(win.close)
        win.show()

        # Start speaking, then simulate Windows PBT_APMSUSPEND
        turn = voice.submit_audio(self.task_id, [np.full(FRAME, 0.2, dtype=np.float32)])
        self.assertTrue(speaker.playing.wait(5.0))
        self.assertTrue(_process_until(lambda: win.voice_state == "Speaking"))

        win.handle_system_suspend()
        self.assertTrue(turn.finished.wait(3.0))
        self.assertEqual(win.voice_state, "Unavailable")
        self.assertFalse(win.level_meter.is_animating)
        self.assertEqual(speaker.aborted, [turn.id])

        # Simulate Windows PBT_APMRESUMEAUTOMATIC -> devices refreshed and Ready restored
        ok, _detail = win.handle_system_resume()
        self.assertTrue(ok)
        self.assertGreaterEqual(mic.refresh_count, 1)
        self.assertEqual(win.voice_state, "Ready")
        self.assertEqual(win.mic_status_label.text(), "Mic Off")

    def test_speaker_echo_holdoff_and_false_activation_resistance(self) -> None:
        # 1. WakeDetector consecutive>=2 guard rejects isolated single-frame spikes
        detector = FakeWakeDetector(scores=[0.10, 0.90, 0.20, 0.85, 0.10, 0.70, 0.75], threshold=0.65)
        frame = np.zeros(FRAME, dtype=np.float32)
        triggers = [detector.detect(frame) for _ in range(7)]
        self.assertEqual(triggers, [False, False, False, False, False, False, True])

        # 2. ECHO_HOLDOFF prevents wake readiness immediately after a turn finishes
        voice, mic, _speech, _speaker = self._attach_voice(
            speech=PartialSpeechFixture(return_empty=True),
            wake=FakeWakeDetector(),
        )
        self.assertIsNone(voice.wake_task)  # Disabled by default
        turn = voice.submit_audio(self.task_id, [frame])
        self.assertTrue(turn.finished.wait(3.0))
        # Empty speech must not crash and must return Ready
        self.assertEqual(voice.snapshot()[1], "Ready")
        self.assertEqual(self.context.state.history(self.task_id), [])

        # Immediately after turn finish, _wake_ready must be False due to ECHO_HOLDOFF
        voice.wake_task = self.task_id
        self.assertGreater(ECHO_HOLDOFF, 0.0)
        self.assertFalse(voice._wake_ready(self.task_id))


if __name__ == "__main__":
    unittest.main()
