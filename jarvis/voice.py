"""Bounded, cancellable push-to-talk pipeline shared by the tray and timing harness."""

import re
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from uuid import uuid4

from .config import JarvisError
from .tool_flow import Receipt
from .tool_schema import ToolError
from .tts_stream import (
    SentenceStreamChunker,
    sanitize_for_speech,
)


RATE = 16_000
FRAME = 1280
MAX_FRAMES = 375
SPEECH_QUEUE = 8
AUDIO_QUEUE = 2
TERMINAL = {"Ready", "Canceled", "Error", "Unavailable"}
VOICE_STATES = ("Ready", "Listening", "Processing", "Speaking", "Interrupted", "Unavailable")
_POLL_INTERVAL = 0.005
WAKE_DETECTED = "wake_detected"  # Reason on the state event sent as soon as "Hey Jarvis" is heard.
# Turns the open microphone started. What it hears may not be the user, so they search nothing and run no tools.
# A quick command that opens an app or changes a window needs approval on screen.
HANDS_FREE = {"wake", "barge_in"}
AWAITING_APPROVAL = "Awaiting approval"  # Phase while such a command waits.
APPROVE_IN_WINDOW = "Approve it in the Jarvis window"
RECENT = 3  # Clauses that may still echo. An interruption records only the last second or so of playback.


def map_voice_phase(phase: str, *, available: bool = True, suspended: bool = False) -> str:
    """Map an internal Voice phase to a user-facing VoiceRuntimeState."""
    if suspended or not available or phase in {"Error", "Unavailable"}:
        return "Unavailable"
    if phase in {"Opening microphone", "Recording", "Listening"}:
        return "Listening"
    if phase == "Speaking":
        return "Speaking"
    if phase in {"Canceled", "Interrupted"}:
        return "Interrupted"
    if phase == "Ready" or not phase:
        return "Ready"
    return "Processing"


def frame_level(frame) -> float:
    """Return normalized perceptual RMS level in [0.0, 1.0] for an audio frame."""
    if frame is None:
        return 0.0
    try:
        import numpy as np

        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if not arr.size:
            return 0.0
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms <= 1e-6:
            return 0.0
        return min(1.0, rms * 4.0)
    except Exception:
        return 0.0


spoken = sanitize_for_speech
Clauses = SentenceStreamChunker


def repeats(text, spoken):
    """True when *text* is a run of words from the answer being spoken."""
    words = [re.findall(r"[^\W_]+", value.casefold()) for value in (text, spoken)]
    heard, said = (f" {' '.join(value)} " for value in words)
    return bool(words[0]) and heard in said


@dataclass
class VoiceTurn:
    task_id: int
    offline: bool
    source: str = "ptt"
    id: str = field(default_factory=lambda: uuid4().hex)
    released: Event = field(default_factory=Event)
    cancel: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)
    speech: Queue = field(default_factory=lambda: Queue(SPEECH_QUEUE))
    audio: Queue = field(default_factory=lambda: Queue(AUDIO_QUEUE))
    marks: dict = field(default_factory=dict)
    model_first_token_ms: float | None = None
    text: str = ""
    transcript: str = ""
    detail: str = ""
    phase: str = "Opening microphone"
    online: bool | None = None
    said: tuple = ()  # The last clauses played, in the words that were spoken.
    over: str = ""  # What was being said when this turn interrupted it.
    context: Callable[[], tuple] | None = None  # Supplies text captured for this turn, once it is transcribed.

    def mark(self, name, instant=None):
        self.marks.setdefault(name, time.perf_counter() if instant is None else instant)

    @property
    def interrupt_latency_ms(self) -> float | None:
        start = self.marks.get("interrupt")
        end = self.marks.get("abort_returned") or self.marks.get("abort_error")
        if start is None or end is None:
            return None
        return round(max(0.0, (end - start) * 1000.0), 3)


class Voice:
    def __init__(self, turns, microphone, recognizer, synthesizer, output, *, wake=None, governor=None,
                 barge_in=None, commands=None):
        self.turns = turns
        self.microphone, self.recognizer, self.synthesizer, self.output = microphone, recognizer, synthesizer, output
        self.governor = governor
        self.barge_in = barge_in  # Hears the user over playback. None leaves the microphone closed then.
        self.commands = commands  # Answers simple requests without the model.
        # Asks the user on screen: (turn, action in words) -> bool. Without it, hands-free actions are refused.
        self.approve = None
        self.lock = Lock()
        self.closed = Event()
        self.capture_requested = Event()
        self.active = None
        self.jobs = Queue(1)
        self.wake = wake
        self.wake_task = None
        self.wake_status = "Wake word off"
        self.mic_open = False
        self.muted = False
        self.available = True
        self.unavailable_reason = ""
        self.suspended = False
        self._wake_task_before_suspend = None
        self._last_spoken_text = ""
        self._last_task_id = None
        self._replay_cancel = Event()
        self._replays = 0  # Replays still playing.
        self._replay_ended = float("-inf")
        self._listeners = []
        Thread(target=self._capture_loop, daemon=True, name="jarvis-microphone").start()
        Thread(target=self._turn_loop, daemon=True, name="jarvis-voice").start()

    def add_listener(self, callback):
        with self.lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback):
        with self.lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify(self, payload: dict):
        with self.lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(payload)
            except Exception:
                pass

    def _emit_state(self, turn=None, *, reason: str = ""):
        with self.lock:
            t = turn if turn is not None else self.active
            phase = t.phase if t is not None else ("Unavailable" if (self.suspended or not self.available) else "Ready")
            detail = (
                self.unavailable_reason
                if (self.suspended or not self.available) and (t is None or t.phase in TERMINAL)
                else (t.detail if t is not None else "")
            )
            transcript = t.transcript if t is not None else ""
            text = t.text if t is not None else ""
            turn_id = t.id if t is not None else None
            task_id = t.task_id if t is not None else self._last_task_id
            interrupt_ms = t.interrupt_latency_ms if t is not None else None
            state = map_voice_phase(phase, available=self.available, suspended=self.suspended)
            payload = {
                "kind": "state",
                "turn_id": turn_id,
                "task_id": task_id,
                "state": state,
                "phase": phase,
                "detail": detail,
                "transcript": transcript,
                "text": text,
                "mic_open": self.mic_open,
                "muted": self.muted,
                "wake_enabled": self.wake_task is not None,
                "wake_status": self.wake_status,
                "available": self.available and not self.suspended,
                "input_device": getattr(self.microphone, "device", None),
                "output_device": getattr(self.output, "device", None),
                "interrupt_latency_ms": interrupt_ms,
                "reason": reason,
            }
        self._notify(payload)

    def snapshot(self):
        with self.lock:
            t = self.active
            if t is not None:
                return (t.id, t.phase, t.detail, t.transcript, t.text)
            if self.suspended or not self.available:
                return (None, "Unavailable", self.unavailable_reason, "", "")
            return (None, "Ready", "", "", "")

    def start(self, task_id, offline=False, *, online=None):
        self.stop()
        self._replay_cancel.set()
        turn = VoiceTurn(task_id, offline, online=online)
        turn.mark("start")
        with self.lock:
            self.active = turn
            self._last_task_id = task_id
            if self.suspended:
                turn.phase = "Unavailable"
                turn.detail = self.unavailable_reason or "System is suspended."
                turn.finished.set()
                turn.mark("finished")
                suspended = True
            else:
                suspended = False
                self.capture_requested.set()
        self._emit_state(turn, reason="start")
        if not suspended:
            self._prepare()
        return turn

    def _prepare(self):
        """Use the time the user spends talking to load what the request needs."""
        if self.commands is not None:
            self.commands.prepare()

    def release(self, turn):
        if turn is not None:
            turn.mark("endpoint")
            turn.released.set()

    def submit_audio(self, task_id, frames, offline=True, *, source="ptt"):
        """Inject prerecorded PCM into the same response path for repeatable timing."""
        self.stop()
        self._replay_cancel.set()
        turn = VoiceTurn(task_id, offline, source=source, phase="Transcribing")
        turn.mark("start")
        turn.mark("endpoint")
        with self.lock:
            self.active = turn
            self._last_task_id = task_id
        self._queue_turn(turn, frames)
        return turn

    def _drain_turn_queues(self, turn):
        for pending in (turn.speech, turn.audio):
            while True:
                try:
                    pending.get_nowait()
                except Empty:
                    break

    def stop(self, *, background=False, reason: str = "interrupt", only=None):
        """Stop the active turn. With *only*, do nothing if another turn has replaced that one."""
        self._replay_cancel.set()
        with self.lock:
            turn = self.active
            if turn is None or turn.phase in TERMINAL or turn.cancel.is_set():
                return None
            if only is not None and turn is not only:
                return None
            turn.mark("interrupt")
            turn.cancel.set()
            turn.released.set()
            turn.phase = "Canceled"
            turn.detail = "Stopped. Any action already committed is kept."
            self._drain_turn_queues(turn)
        self._emit_state(turn, reason=reason)
        if background:
            Thread(target=self._abort, args=(turn,), name="jarvis-audio-interrupt", daemon=True).start()
            return turn.interrupt_latency_ms
        self._abort(turn)
        return turn.interrupt_latency_ms

    def barge_in(self, *, reason: str = "barge_in", background: bool = False) -> float | None:
        """Trigger instant barge-in: stop active playback, drain queues, and abort pending synthesis."""
        return self.stop(background=background, reason=reason)

    def _abort(self, turn):
        try:
            self.output.abort(turn.id)
            turn.mark("abort_returned")
        except Exception:
            # The device callback also observes cancellation and aborts its own stream.
            turn.mark("abort_error")
        self._drain_turn_queues(turn)
        self._emit_state(turn, reason="abort_complete")

    def set_muted(self, muted: bool) -> bool:
        """Mute or unmute TTS playback without breaking turn execution."""
        muted_flag = bool(muted)
        abort_turn_id = None
        with self.lock:
            self.muted = muted_flag
            if muted_flag and self.active is not None and self.active.phase == "Speaking":
                abort_turn_id = self.active.id
        if muted_flag:
            self._replay_cancel.set()
        if abort_turn_id is not None:
            try:
                self.output.abort(abort_turn_id)
            except Exception:
                pass
        self._emit_state(reason="mute")
        return muted_flag

    def replay_last(self) -> bool:
        """Re-speak the most recent assistant response if available and unmuted."""
        with self.lock:
            text = self._last_spoken_text.strip()
            if not text or self.muted or self.suspended or not self.available:
                return False
            if self.active is not None and self.active.phase not in TERMINAL:
                return False
            self._replay_cancel.set()
            cancel = Event()
            self._replay_cancel = cancel
            self._replays += 1
            replay_id = f"replay-{uuid4().hex[:8]}"
            task_id = self._last_task_id

        def _run_replay():
            self._notify({
                "kind": "state",
                "turn_id": replay_id,
                "task_id": task_id,
                "state": "Speaking",
                "phase": "Speaking",
                "detail": "Replaying last response",
                "transcript": "",
                "text": text,
                "mic_open": False,
                "muted": self.muted,
                "wake_enabled": self.wake_task is not None,
                "wake_status": self.wake_status,
                "available": self.available and not self.suspended,
                "input_device": getattr(self.microphone, "device", None),
                "output_device": getattr(self.output, "device", None),
                "interrupt_latency_ms": None,
                "reason": "replay_start",
            })
            try:
                for clause in Clauses().feed(text, final=True):
                    if cancel.is_set() or self.muted or self.closed.is_set():
                        break
                    audio, rate = self.synthesizer.synthesize(clause)
                    if cancel.is_set() or self.muted or self.closed.is_set():
                        break
                    self.output.play(replay_id, audio, rate, cancel, lambda _stamp: None)
            except Exception as exc:
                self._notify({
                    "kind": "state",
                    "turn_id": replay_id,
                    "task_id": task_id,
                    "state": "Unavailable",
                    "phase": "Error",
                    "detail": str(exc) if isinstance(exc, JarvisError) else f"Playback failed ({type(exc).__name__}).",
                    "transcript": "",
                    "text": text,
                    "mic_open": False,
                    "muted": self.muted,
                    "wake_enabled": self.wake_task is not None,
                    "wake_status": self.wake_status,
                    "available": self.available and not self.suspended,
                    "input_device": getattr(self.microphone, "device", None),
                    "output_device": getattr(self.output, "device", None),
                    "interrupt_latency_ms": None,
                    "reason": "replay_error",
                })
                return
            finally:
                with self.lock:
                    self._replays -= 1
                    self._replay_ended = time.perf_counter()
            self._emit_state(reason="replay_end")

        Thread(target=_run_replay, name="jarvis-voice-replay", daemon=True).start()
        return True

    def set_input_device(self, device) -> tuple[bool, str]:
        """Switch microphone input device live without recreating Voice or Runtime."""
        if hasattr(self.microphone, "device"):
            self.microphone.device = device
        if self.barge_in is not None:
            self.barge_in.forget()
        with self.lock:
            recording = self.active is not None and self.active.phase in {"Opening microphone", "Recording"}
        if recording:
            self.stop(background=True)
        ok, detail = self.check_availability()
        self._notify({
            "kind": "device",
            "device_kind": "input",
            "input_device": getattr(self.microphone, "device", None),
            "output_device": getattr(self.output, "device", None),
            "available": ok,
            "detail": detail,
        })
        return ok, detail

    def set_output_device(self, device) -> tuple[bool, str]:
        """Switch audio output device live without recreating Voice or Runtime."""
        if hasattr(self.output, "device"):
            self.output.device = device
        if self.barge_in is not None:
            self.barge_in.forget()
        ok, detail = True, "Output device updated."
        checker = getattr(self.output, "check_available", None)
        if callable(checker):
            ok, detail = checker()
        self._notify({
            "kind": "device",
            "device_kind": "output",
            "input_device": getattr(self.microphone, "device", None),
            "output_device": getattr(self.output, "device", None),
            "available": self.available and not self.suspended,
            "detail": detail,
        })
        return ok, detail

    def check_availability(self) -> tuple[bool, str]:
        """Probe microphone availability and update Unavailable/Ready state."""
        checker = getattr(self.microphone, "check_available", None)
        if callable(checker):
            ok, detail = checker()
        else:
            ok, detail = True, ""
        with self.lock:
            self.available = bool(ok)
            self.unavailable_reason = "" if ok else (detail or "Microphone unavailable.")
            if ok and self.active is not None and self.active.phase in {"Error", "Unavailable"}:
                self.active = None
        self._emit_state(reason="availability_check")
        return ok, detail

    def on_system_suspend(self) -> None:
        """Handle Windows sleep/suspend: stop active audio, pause wake, mark Unavailable."""
        with self.lock:
            self.suspended = True
            self.unavailable_reason = "System suspended. Voice will resume after wake."
            if self.wake_task is not None:
                self._wake_task_before_suspend = self.wake_task
                self.wake_task = None
                self.wake_status = "Wake word paused (suspended)"
        self.stop(background=False)
        self._emit_state(reason="system_suspend")

    def on_system_resume(self) -> tuple[bool, str]:
        """Handle Windows resume: refresh audio devices, verify mic, and recover cleanly."""
        refresher = getattr(self.microphone, "refresh_devices", None)
        if callable(refresher):
            try:
                refresher()
            except Exception:
                pass
        with self.lock:
            self.suspended = False
            restore_wake = self._wake_task_before_suspend
            self._wake_task_before_suspend = None
        ok, detail = self.check_availability()
        if ok and restore_wake is not None:
            self.set_wake(restore_wake)
        elif restore_wake is not None:
            with self.lock:
                self.wake_status = "Wake word off (microphone unavailable)"
            self._emit_state(reason="system_resume")
        return ok, detail

    def close(self):
        self.stop()
        self.closed.set()
        self.capture_requested.set()

    def set_wake(self, task_id=None):
        with self.lock:
            turn = self.active
            self.wake_task = task_id
            self.wake_status = "Wake word on" if task_id is not None else "Wake word off"
            self.capture_requested.set()
        if task_id is None and turn is not None and turn.source == "wake" and turn.phase in {
            "Opening microphone", "Recording"
        }:
            self.stop()
        self._emit_state(reason="wake_toggle")

    def wake_info(self):
        with self.lock:
            return self.wake_task is not None, self.wake_status, self.mic_open

    @contextmanager
    def _microphone(self):
        try:
            with self.microphone.open() as mic:
                with self.lock:
                    self.mic_open = True
                    self.available = True
                    self.unavailable_reason = ""
                self._emit_state(reason="mic_open")
                yield mic
        finally:
            with self.lock:
                self.mic_open = False
            self._notify({"kind": "level", "level": 0.0, "peak": 0.0, "mic_open": False})
            self._emit_state(reason="mic_close")

    def _update(self, turn, **fields):
        changed = False
        with self.lock:
            if self.active is turn and not turn.cancel.is_set():
                for name, value in fields.items():
                    setattr(turn, name, value)
                changed = True
        if changed:
            self._emit_state(turn, reason="update")

    def _error(self, turn, exc):
        detail = str(exc) if isinstance(exc, (JarvisError, ToolError)) else f"Voice failed ({type(exc).__name__})."
        with self.lock:
            if "microphone" in detail.casefold() or "input device" in detail.casefold():
                self.available = False
                self.unavailable_reason = detail
        self._update(turn, phase="Error", detail=detail)

    def _queue_turn(self, turn, frames):
        with self.lock:
            if self.active is not turn or turn.cancel.is_set():
                turn.finished.set()
                return
            turn.phase = "Transcribing"
            turn.mark("queued")
            try:
                old, _ = self.jobs.get_nowait()
                old.finished.set()
            except Empty:
                pass
            self.jobs.put_nowait((turn, frames))
        self._emit_state(turn, reason="queued")

    def _capture_loop(self):
        while not self.closed.is_set():
            self.capture_requested.wait(0.08)
            with self.lock:
                self.capture_requested.clear()
                turn = self.active
                task_id = self.wake_task
            if self.closed.is_set():
                break
            if turn is not None and turn.source == "ptt" and "stt_start" not in turn.marks:
                if turn.phase == "Opening microphone":
                    self._capture_ptt(turn)
                elif turn.cancel.is_set() and "queued" not in turn.marks:
                    turn.finished.set()
                    turn.mark("finished")
            if self.barge_in is not None and turn is not None and self._interruptible(turn):
                self._listen_over(turn)
            if task_id is not None and self._wake_ready(task_id):
                self._listen(task_id)

    def _capture_ptt(self, turn):
        try:
            frames = []
            peak = 0.0
            if not turn.released.is_set():
                with self._microphone() as mic:
                    turn.mark("mic_open")
                    self._update(turn, phase="Recording")
                    while len(frames) < MAX_FRAMES and not turn.cancel.is_set():
                        if turn.released.is_set():
                            frames.extend(mic.pending())
                            break
                        if (frame := mic.read()) is not None:
                            frames.append(frame)
                            level = frame_level(frame)
                            peak = max(peak * 0.92, level)
                            self._notify({
                                "kind": "level",
                                "turn_id": turn.id,
                                "level": level,
                                "peak": peak,
                                "mic_open": True,
                            })
            turn.mark("endpoint")
            if frames:
                self._queue_turn(turn, frames)
                return
            self._update(turn, phase="Ready", detail="Hold the talk control while speaking.")
        except Exception as exc:
            self._error(turn, exc)
        turn.mark("finished")
        turn.finished.set()

    def _interruptible(self, turn):
        with self.lock:
            return (self.active is turn and turn.phase == "Speaking" and not turn.cancel.is_set() and not self.muted
                    and "barge_in_failed" not in turn.marks and not self.closed.is_set())

    def _listen_over(self, turn):
        """Listen while an answer plays. When the user talks over it, stop it and record what they say."""
        from .barge_in import INTERRUPT, PAUSE, RESUME
        from .wake import Endpoint

        detector, follow = self.barge_in, None
        try:
            detector.reset()
            with self._microphone() as mic:
                while follow is None:
                    if not self._interruptible(turn):
                        return
                    action = detector.feed(mic.read(), self.output.level())
                    if action == PAUSE:
                        self.output.pause()
                    elif action == RESUME:
                        self.output.resume()
                    elif action == INTERRUPT and (follow := self._interrupt(turn)) is None:
                        return
                endpoint = Endpoint(detector.probability, detector.lead())
                self._record(follow, mic, endpoint)
            self._submit_recording(follow, endpoint, "I didn’t catch any speech.")
        except Exception as exc:
            if follow is None:
                turn.mark("barge_in_failed")  # The answer carries on without it.
                detail = str(exc) if isinstance(exc, JarvisError) else type(exc).__name__
                self._update(turn, detail=f"Jarvis cannot be interrupted by voice. {detail}")
            else:
                self._error(follow, exc)
                follow.mark("finished")
                follow.finished.set()
        finally:
            self.output.resume()

    def _interrupt(self, turn):
        """Stop *turn* and make a new one for what the user is saying. None when something else took over."""
        if self.stop(reason="barge_in", only=turn) is None:
            return None
        source = "wake" if turn.source == "wake" else "barge_in"
        follow = VoiceTurn(turn.task_id, offline=True, source=source, phase="Recording", over=" ".join(turn.said))
        follow.mark("start")
        follow.mark("mic_open")
        with self.lock:
            if self.active is not turn or self.suspended or self.closed.is_set():
                return None
            self.active = follow
        # A request that came from "Hey Jarvis" stays in the quick overlay.
        self._emit_state(follow, reason=WAKE_DETECTED if source == "wake" else "barge_in_listening")
        self._prepare()
        return follow

    def _record(self, turn, mic, endpoint):
        while not turn.cancel.is_set() and not endpoint.feed(mic.read()):
            continue
        turn.mark("endpoint", time.perf_counter() - endpoint.delay)

    def _submit_recording(self, turn, endpoint, empty):
        frames = endpoint.audio()
        if frames and not turn.cancel.is_set():
            self._queue_turn(turn, frames)
            return
        self._update(turn, phase="Ready", detail=empty)
        turn.mark("finished")
        turn.finished.set()

    def _wake_ready(self, task_id):
        from .wake import ECHO_HOLDOFF

        with self.lock:
            finished = self.active.marks.get("finished") if self.active else float("-inf")
            return (not self.closed.is_set() and self.wake_task == task_id and not self._replays and
                    finished is not None and
                    time.perf_counter() - max(finished, self._replay_ended) >= ECHO_HOLDOFF)

    def _listen(self, task_id):
        from .wake import Endpoint

        turn = None
        try:
            if self.wake is None:
                raise JarvisError("Wake detection is unavailable.")
            self.wake.reset()
            if not self._wake_ready(task_id):
                return
            with self._microphone() as mic:
                with self.lock:
                    self.wake_status = "Listening for Hey Jarvis"
                while self._wake_ready(task_id):
                    if self.wake.detect(mic.read()):
                        break
                else:
                    return
                with self.lock:
                    if (self.capture_requested.is_set() or self.wake_task != task_id or self._replays
                            or self.closed.is_set()):
                        return
                    turn = VoiceTurn(task_id, offline=True, source="wake", phase="Recording")
                    turn.mark("start")
                    turn.mark("mic_open")
                    self.active = turn
                    self.wake_status = "Wake word on"
                self._emit_state(turn, reason=WAKE_DETECTED)
                self._prepare()
                endpoint = Endpoint(self.wake.probability)
                self._record(turn, mic, endpoint)
            self._submit_recording(turn, endpoint, "Wake phrase heard. No command followed.")
            return
        except Exception as exc:
            with self.lock:
                if self.wake_task == task_id:
                    self.wake_task = None
                    self.wake_status = str(exc) if isinstance(exc, JarvisError) else "Wake-word audio failed."
            self._emit_state(reason="wake_failed")
            if turn is not None:
                self._error(turn, exc)
        finally:
            with self.lock:
                if self.wake_status == "Listening for Hey Jarvis":
                    self.wake_status = "Wake word on" if self.wake_task is not None else "Wake word off"
        if turn is not None:
            turn.mark("finished")
            turn.finished.set()

    def _turn_loop(self):
        while not self.closed.is_set():
            try:
                turn, frames = self.jobs.get(timeout=0.1)
            except Empty:
                continue
            try:
                if not turn.cancel.is_set():
                    self._respond(turn, frames)
            except Exception as exc:
                self._error(turn, exc)
            finally:
                turn.mark("finished")
                turn.finished.set()

    def _enqueue(self, turn, queue, item, failed):
        while not turn.cancel.is_set() and not failed.is_set():
            with self.lock:
                if turn.cancel.is_set() or self.active is not turn:
                    return
                try:
                    queue.put_nowait(item)
                    return
                except Full:
                    pass
            turn.cancel.wait(_POLL_INTERVAL)

    def _respond(self, turn, frames):
        if self.governor is not None:
            self.governor.apply_to_voice(self)
            with self.governor.turn_scope(f"voice:{turn.id}"):
                return self._respond_body(turn, frames)
        return self._respond_body(turn, frames)

    def _approved(self, turn, action):
        """Ask the user on screen whether a request the open microphone picked up may do *action*."""
        if self.approve is None:
            return False
        self._update(turn, phase=AWAITING_APPROVAL)
        allowed = self.approve(turn, action) and not turn.cancel.is_set()
        self._update(turn, phase="Thinking")
        return allowed

    def _respond_body(self, turn, frames):
        import inspect

        turn.mark("stt_start")

        def on_partial(partial_text: str) -> None:
            cleaned = (partial_text or "").strip()
            if not cleaned or turn.cancel.is_set():
                return
            self._update(turn, transcript=cleaned)
            self._notify({
                "kind": "transcript",
                "turn_id": turn.id,
                "task_id": turn.task_id,
                "text": cleaned,
                "is_final": False,
            })

        try:
            sig = inspect.signature(self.recognizer.transcribe)
            supports_partial = "on_partial" in sig.parameters
        except (TypeError, ValueError):
            supports_partial = False

        if supports_partial:
            text = self.recognizer.transcribe(frames, turn.cancel, on_partial=on_partial).strip()
        else:
            text = self.recognizer.transcribe(frames, turn.cancel).strip()
        turn.mark("stt_end")
        hands_free = turn.source in HANDS_FREE
        if hands_free:
            from .wake import WAKE_PREFIX

            text = WAKE_PREFIX.sub("", text).strip()
        if turn.cancel.is_set():
            return
        if text and self.commands is not None and self.commands.is_stop(text):
            self._update(turn, phase="Ready", detail="Stopped.")
            return
        if turn.over and (not text or repeats(text, turn.over)):
            self.barge_in.mistaken()
            text = ""
        if not text:
            self._update(turn, phase="Ready", transcript="", detail="I didn’t catch any speech.")
            return
        self._notify({
            "kind": "transcript",
            "turn_id": turn.id,
            "task_id": turn.task_id,
            "text": text,
            "is_final": True,
        })
        self._update(turn, phase="Thinking", transcript=text)
        quick = None if self.commands is None else self.commands.run(
            turn.task_id, text, approve=(lambda action: self._approved(turn, action)) if hands_free else None)
        if turn.cancel.is_set():
            return
        clauses, text_done, audio_done, failed = Clauses(), Event(), Event(), Event()
        synth = Thread(target=self._synthesize, args=(turn, text_done, audio_done, failed), daemon=True)
        speaker = Thread(target=self._play, args=(turn, audio_done, failed), daemon=True)
        synth.start()
        speaker.start()

        def narrate(chunk, final=False):
            if turn.cancel.is_set():
                return
            if chunk:
                turn.mark("first_text")
            for clause in clauses.feed(chunk, final=final):
                turn.mark("first_clause")
                self._enqueue(turn, turn.speech, clause, failed)

        def show(chunk):
            with self.lock:
                if self.active is turn and not turn.cancel.is_set():
                    turn.text += chunk
                    emit = True
                else:
                    emit = False
            if emit and chunk:
                self._notify({
                    "kind": "response_delta",
                    "turn_id": turn.id,
                    "task_id": turn.task_id,
                    "text": chunk,
                })

        try:
            turn.mark("ask_start")
            if quick is not None:
                turn.mark("routed")
                turn.mark("ask_end")
                with self.lock:
                    self._last_spoken_text = quick
                show(quick)
                narrate(quick)
            else:
                # Real desktop turns report search and inference transitions. Fixture
                # voice adapters can keep using the original ask protocol.
                from .turns import Turns
                activity = ({"on_status": lambda phase: self._update(turn, phase=phase)}
                            if isinstance(self.turns, Turns) else {})
                if turn.context is not None and (attachments := turn.context()):
                    activity["attachments"] = attachments
                if turn.cancel.is_set():
                    return
                result = self.turns.ask(turn.task_id, text, on_text=show, on_speech=narrate, cancel=turn.cancel,
                                        on_route=lambda: turn.mark("routed"),
                                        online=False if turn.offline else turn.online,
                                        tool_mode="off" if hands_free else None,
                                        local_input=hands_free, **activity)
                turn.mark("ask_end")
                if isinstance(result, Receipt):
                    detail = f"{result.tool.replace('_', ' ').capitalize()} {result.status}."
                    final_text = detail + (f" {result.target}" if result.target else "")
                    self._update(turn, text=final_text)
                    with self.lock:
                        self._last_spoken_text = detail
                    narrate(detail)
                else:
                    turn.model_first_token_ms = result.first_token_ms
                    if result.canceled:
                        return
                    self._update(turn, text=result.text)
                    with self.lock:
                        self._last_spoken_text = result.text or ""
            narrate("", final=True)
        finally:
            text_done.set()
            synth.join()
            speaker.join()
        self._update(turn, phase="Ready", detail=turn.detail)
        self._notify({
            "kind": "turn_completed",
            "turn_id": turn.id,
            "task_id": turn.task_id,
            "transcript": turn.transcript,
            "text": turn.text,
            "canceled": turn.cancel.is_set(),
        })

    def _synthesize(self, turn, text_done, audio_done, failed):
        import inspect

        try:
            accepts_cancel = "cancel" in inspect.signature(self.synthesizer.synthesize).parameters
        except (TypeError, ValueError, AttributeError):
            accepts_cancel = False
        try:
            while not turn.cancel.is_set() and not failed.is_set():
                try:
                    clause = turn.speech.get(timeout=_POLL_INTERVAL)
                except Empty:
                    if text_done.is_set() and turn.speech.empty():
                        return
                    continue
                if turn.cancel.is_set():
                    return
                turn.mark("tts_start")
                if accepts_cancel:
                    audio, rate = self.synthesizer.synthesize(clause, cancel=turn.cancel)
                else:
                    audio, rate = self.synthesizer.synthesize(clause)
                turn.mark("tts_end")
                if turn.cancel.is_set():
                    return
                self._enqueue(turn, turn.audio, (clause, audio, rate), failed)
        except Exception as exc:
            self._speech_error(turn, failed, exc, "Speech synthesis")
        finally:
            audio_done.set()

    def _play(self, turn, audio_done, failed):
        try:
            while not turn.cancel.is_set() and not failed.is_set():
                try:
                    clause, audio, rate = turn.audio.get(timeout=_POLL_INTERVAL)
                except Empty:
                    if audio_done.is_set() and turn.audio.empty():
                        return
                    continue
                if not turn.cancel.is_set():
                    if self.muted:
                        continue
                    self._update(turn, phase="Speaking", said=(*turn.said, clause)[-RECENT:])
                    self.output.play(turn.id, audio, rate, turn.cancel, lambda stamp: turn.mark("first_audio", stamp))
        except Exception as exc:
            self._speech_error(turn, failed, exc, "Playback")

    def _speech_error(self, turn, failed, exc, action):
        failed.set()
        detail = str(exc) if isinstance(exc, JarvisError) else f"{action} failed ({type(exc).__name__})."
        self._update(turn, detail=detail)
