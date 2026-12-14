"""Talking over a spoken answer: the echo decision, the Silero stream, paused playback and the voice loop."""

import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from jarvis.barge_in import CLEAN, CONFIRM, INTERRUPT, PAUSE, RESUME, SETTLE, BargeIn, SileroVad
from jarvis.config import Config, JarvisError
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.tts_stream import CODE_BLOCK_SPOKEN_CUE
from jarvis.turns import Turns
from jarvis.voice import FRAME, Voice, VoiceTurn, repeats
from jarvis.voice_commands import VoiceCommands
from jarvis.voice_devices import Output
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.test_voice import ANSWER, PROMPT, FixtureSpeaker, FixtureSpeech
from tests.test_wake import ScriptedWake, WakeMic


class LoudnessVad:
    """Calls any frame louder than 0.01 speech, so a test says what the microphone hears with one number."""

    def reset(self):
        pass

    def probability(self, frame):
        return 0.9 if abs(frame[0]) > 0.01 else 0.1


def hear(detector, level, count=1, playback=0.1):
    return [detector.feed(np.full(FRAME, level, dtype=np.float32), playback) for _ in range(count)]


def test_a_headset_user_stops_playback_at_once():
    detector = BargeIn(LoudnessVad())
    detector.reset()
    assert set(hear(detector, 0.0, CLEAN)) == {None}
    assert hear(detector, 0.05, 2) == [None, INTERRUPT]
    assert len(detector.lead()) == 3  # One frame from before the first word.


def test_echo_pauses_once_and_is_then_known():
    detector = BargeIn(LoudnessVad())
    detector.reset()
    assert hear(detector, 0.03, 2) == [None, PAUSE]
    assert hear(detector, 0.03, SETTLE) == [None] * SETTLE  # Sound already on its way.
    assert hear(detector, 0.0, CONFIRM)[-1] == RESUME
    assert set(hear(detector, 0.03, 40)) == {None}
    assert hear(detector, 0.2, 2)[-1] == INTERRUPT  # A clearly louder voice.
    detector.forget()
    detector.reset()
    assert hear(detector, 0.03, 2)[-1] == PAUSE


def test_someone_who_keeps_talking_through_the_pause_interrupts():
    detector = BargeIn(LoudnessVad())
    detector.reset()
    assert PAUSE in hear(detector, 0.03, 2)
    assert hear(detector, 0.03, SETTLE + 2)[-1] == INTERRUPT


def test_a_voice_mistaken_for_echo_does_not_raise_the_bar_for_good():
    detector = BargeIn(LoudnessVad())
    detector.reset()
    hear(detector, 0.09, 2)
    assert RESUME in hear(detector, 0.0, SETTLE + CONFIRM)
    high = detector.echo
    hear(detector, 0.02, 40)
    detector.reset()
    assert detector.echo < high / 2


def test_a_device_change_during_a_pause_still_ends_it():
    detector = BargeIn(LoudnessVad())
    detector.reset()
    assert hear(detector, 0.03, 2)[-1] == PAUSE
    detector.forget()
    assert hear(detector, 0.0, SETTLE + CONFIRM)[-1] == RESUME
    assert detector.echo == 0.0  # Nothing heard through the old device counts.


def test_a_device_change_waits_for_the_frame_being_judged(monkeypatch):
    detector = BargeIn(LoudnessVad())
    detector.reset()
    judging, go_on = threading.Event(), threading.Event()

    def slow_rms(_frame):
        judging.set()
        assert go_on.wait(5)
        return 0.03

    monkeypatch.setattr("jarvis.barge_in.rms", slow_rms)
    hearing = threading.Thread(target=hear, args=(detector, 0.03))
    changing = threading.Thread(target=detector.forget)
    hearing.start()
    assert judging.wait(5)
    changing.start()
    changing.join(0.1)
    waited = changing.is_alive()
    go_on.set()
    hearing.join(5)
    changing.join(5)
    assert waited and detector.ratios == []


def test_silero_stream_matches_the_packaged_model():
    vad = pytest.importorskip("faster_whisper.vad")
    audio = np.random.default_rng(0).normal(0, 0.1, FRAME * 8).astype(np.float32)
    expected = np.asarray(vad.get_vad_model()(audio)).reshape(-1)
    stream = SileroVad()
    stream.reset()
    found = [stream.probability(audio[start:start + FRAME]) for start in range(0, len(audio), FRAME)]
    # Frames hold two or three chunks in turn, and each reports its highest.
    ends = [FRAME * (index + 1) // 512 for index in range(8)]
    assert found == pytest.approx([expected[a:b].max() for a, b in zip([0, *ends], ends)], abs=1e-4)
    stream.reset()
    assert stream.probability(np.zeros(FRAME, dtype=np.float32)) < 0.3


def test_paused_playback_is_silent_and_keeps_its_place(monkeypatch):
    blocks = []

    class Stream:
        def __init__(self, *, callback, finished_callback, **_):
            self.callback, self.finished, self.active = callback, finished_callback, True

        def start(self):
            def run():
                stamp = SimpleNamespace(outputBufferDacTime=0, currentTime=0)
                while self.active:
                    out = np.ones((100, 1), dtype=np.float32)
                    try:
                        self.callback(out, 100, stamp, None)
                    except (Stop, Abort):
                        self.active = False
                    blocks.append(out[:, 0].copy())
                    time.sleep(0.002)
                self.finished()
            threading.Thread(target=run, daemon=True).start()

        def abort(self):
            self.active = False

        close = abort

    class Stop(Exception):
        pass

    class Abort(Exception):
        pass

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(
        OutputStream=Stream, CallbackStop=Stop, CallbackAbort=Abort, PortAudioError=OSError,
        default=SimpleNamespace(device=(0, 0)), query_devices=lambda *_: {"default_samplerate": 16_000}))
    output, samples = Output(0), np.linspace(0.1, 0.9, 1000, dtype=np.float32)
    output.pause()
    threading.Timer(0.05, output.resume).start()
    output.play("turn", samples, 16_000, threading.Event(), lambda _stamp: None)
    silent = sum(not block.any() for block in blocks)
    assert silent >= 3
    assert np.allclose(np.concatenate([block for block in blocks if block.any()]), samples)
    assert 0.8 < output.level() < 0.9 and output.level(seconds=0) == 0.0


# -- The voice loop ----------------------------------------------------------


class Speaker(FixtureSpeaker):
    def __init__(self):
        super().__init__(hold=True)
        self.calls = []

    def level(self):
        return 0.1

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")


class Detector:
    """Decides from frames named after the decision."""

    def __init__(self):
        self.frames, self.mistakes, self.broken = [], 0, False

    def reset(self):
        if self.broken:
            raise JarvisError("No Silero model.")
        self.frames = []

    def forget(self):
        pass

    def feed(self, frame, _playback):
        if frame:
            self.frames.append(frame)
        return {"echo?": PAUSE, "echo": RESUME}.get(frame, INTERRUPT if frame and len(self.frames) >= 2 else None)

    def probability(self, frame):
        return 0.9 if frame else 0.1

    def lead(self):
        return list(self.frames)

    def mistaken(self):
        self.mistakes += 1


class Speech(FixtureSpeech):
    @staticmethod
    def transcribe(frames, cancel):
        return next(frame for frame in frames if frame not in ("", "echo?", "echo"))


@pytest.fixture
def loop(tmp_path):
    with fixture_server() as server:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        state = State(tmp_path / "state.sqlite3", config.project)
        turns = Turns(config, state, make_runtime(config, config.backend))
        mic, speaker, detector, speech = WakeMic(), Speaker(), Detector(), Speech()
        commands = VoiceCommands(turns, windows=SimpleNamespace(
            refresh=lambda: None, find_app=lambda _name: pytest.fail("looked for an app")))
        voice = Voice(turns, mic, speech, speech, speaker, wake=ScriptedWake(), barge_in=detector, commands=commands)
        heard = []
        voice.add_listener(heard.append)
        yield SimpleNamespace(voice=voice, mic=mic, speaker=speaker, detector=detector, server=server, state=state,
                              task=state.create("admin", "Talk over an answer"), heard=heard)
        voice.close()


def until(check, seconds=5):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def talk_over(loop, *frames, source="ptt"):
    """Start an answer, send microphone frames while it plays, and return both turns."""
    first = loop.voice.submit_audio(loop.task, [PROMPT], source=source)
    assert loop.speaker.playing.wait(5) and loop.mic.opened.wait(5)
    for frame in (*frames, *[""] * 8):
        loop.mic.frames.put(frame)
    return first


def test_talking_over_an_answer_stops_it_and_asks_the_new_request(loop):
    first = talk_over(loop, PROMPT, PROMPT)
    until(lambda: loop.voice.active is not first)
    second = loop.voice.active
    loop.speaker.hold = False
    assert first.finished.wait(5) and second.finished.wait(5)
    assert (first.phase, second.phase) == ("Canceled", "Ready")
    assert loop.speaker.aborted == [first.id]
    assert second.source == "barge_in" and ANSWER in second.text
    assert len(loop.server.requests) == 2 and "tools" not in loop.server.requests[-1][1]
    until(lambda: loop.mic.closed.is_set() and not loop.voice.mic_open)  # It also listened over the second answer.


def test_stop_ends_the_answer_without_asking_the_model(loop):
    first = talk_over(loop, "Stop.", "Stop.", source="wake")
    until(lambda: loop.voice.active is not first)
    second = loop.voice.active
    assert second.finished.wait(5)
    assert (second.detail, second.source, second.text) == ("Stopped.", "wake", "")
    assert len(loop.server.requests) == 1
    # The quick overlay follows requests that began with the phrase.
    assert [event["turn_id"] for event in loop.heard if event.get("reason") == "wake_detected"] == [second.id]


def test_echo_pauses_playback_and_the_answer_goes_on(loop):
    first = talk_over(loop, "echo?", "echo")
    until(lambda: "resume" in loop.speaker.calls)
    assert loop.speaker.calls[0] == "pause" and loop.voice.active is first
    loop.speaker.stopped.set()
    assert first.finished.wait(5)
    assert first.phase == "Ready" and loop.speaker.aborted == []


def test_its_own_words_are_not_a_request(loop):
    first = talk_over(loop, ANSWER, ANSWER)
    until(lambda: loop.voice.active is not first)
    second = loop.voice.active
    assert second.finished.wait(5)
    assert loop.detector.mistakes == 1 and len(loop.server.requests) == 1 and second.text == ""
    assert repeats("Open the calculator.", "Say “open the calculator” to start.")
    assert not repeats("", "anything") and not repeats("pen the", "Open the door")


@pytest.mark.parametrize("heard", ["open calculator", "Yes, certainly."])
def test_a_short_echo_is_not_a_request(loop, heard):
    turn = VoiceTurn(loop.task, True, source="barge_in", over="Yes, certainly. You could say open calculator next.")
    loop.voice.active = turn
    loop.voice._respond_body(turn, [heard])  # find_app fails the test if it is reached.
    assert (turn.phase, turn.transcript, turn.text) == ("Ready", "", "")
    assert loop.detector.mistakes == 1 and loop.server.requests == []


def test_stop_is_obeyed_when_the_answer_says_it_too(loop):
    turn = VoiceTurn(loop.task, True, source="barge_in", over="Say stop to end the answer.")
    loop.voice.active = turn
    loop.voice._respond_body(turn, ["Stop."])
    assert turn.detail == "Stopped." and loop.detector.mistakes == 0


def test_the_code_block_cue_is_known_as_its_own_words(loop, monkeypatch):
    def ask(_task, _text, *, on_text, on_speech, **_):
        answer = "```python\nprint(1)\n```\n"
        on_text(answer)
        on_speech(answer)
        return SimpleNamespace(text=answer, first_token_ms=None, canceled=False)

    asked = []
    monkeypatch.setattr(loop.voice.turns, "ask", lambda *args, **kw: asked.append(args[1]) or ask(*args, **kw))
    first = talk_over(loop, CODE_BLOCK_SPOKEN_CUE, CODE_BLOCK_SPOKEN_CUE)
    until(lambda: loop.voice.active is not first)
    second = loop.voice.active
    assert second.finished.wait(5)
    assert asked == [PROMPT] and loop.detector.mistakes == 1 and second.text == ""


def test_only_what_was_just_played_can_echo(loop):
    loop.speaker.hold = False
    turn = VoiceTurn(loop.task, True)
    loop.voice.active = turn
    for clause in ("No.", "One.", "Two.", "Three."):
        turn.audio.put((clause, "audio", 24_000))
        done = threading.Event()
        done.set()
        loop.voice._play(turn, done, threading.Event())
    assert turn.said == ("One.", "Two.", "Three.")


def test_the_answer_goes_on_when_listening_fails(loop):
    loop.detector.broken = True
    first = loop.voice.submit_audio(loop.task, [PROMPT])
    assert loop.speaker.playing.wait(5)
    until(lambda: "barge_in_failed" in first.marks)
    loop.speaker.stopped.set()
    assert first.finished.wait(5)
    assert first.phase == "Ready" and "No Silero model." in first.detail and loop.mic.sessions == 0
