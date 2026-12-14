"""Typed and spoken turns in one chat run one after another, so neither reply is lost."""

import threading
import time
from types import SimpleNamespace

import pytest

from jarvis.config import Config
from jarvis.desktop_turn import DesktopTurn
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.voice import Voice
from jarvis.voice_commands import VoiceCommands
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.test_voice import PROMPT, FixtureMic, FixtureSpeaker, FixtureSpeech

SLOW = "delay headers please"  # The fixture server holds this reply until it is released.


@pytest.fixture
def chat(tmp_path):
    with fixture_server() as server:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        state = State(tmp_path / "state.sqlite3", config.project)
        turns = Turns(config, state, make_runtime(config, config.backend))
        speech = FixtureSpeech()
        voice = Voice(turns, FixtureMic(), speech, speech, FixtureSpeaker(),
                      commands=VoiceCommands(turns, windows=SimpleNamespace(refresh=lambda: None)))
        yield SimpleNamespace(server=server, state=state, turns=turns, voice=voice,
                              task=state.create("admin", "Typed and spoken"))
        server.release.set()
        voice.close()


def until(check):
    deadline = time.monotonic() + 5
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def asked(chat, task=None):
    return [row["user_text"] for row in chat.state.history(task or chat.task)]


def test_a_typed_message_waits_for_a_spoken_turn(chat):
    spoken = chat.voice.submit_audio(chat.task, [SLOW])
    assert chat.server.delayed.wait(5)
    typed = DesktopTurn(chat.turns, chat.task, PROMPT)
    time.sleep(0.3)
    assert not typed.done and asked(chat) == []
    assert typed.phase == "Waiting for the other reply in this chat"
    chat.server.release.set()
    assert spoken.finished.wait(5)
    typed.thread.join(5)
    assert (typed.error, spoken.phase) == (None, "Ready")
    assert asked(chat) == [SLOW, PROMPT]


def test_a_spoken_turn_waits_for_a_typed_message(chat):
    typed = DesktopTurn(chat.turns, chat.task, SLOW)
    assert chat.server.delayed.wait(5)
    spoken = chat.voice.submit_audio(chat.task, [PROMPT])
    assert not spoken.finished.wait(0.3)
    chat.server.release.set()
    typed.thread.join(5)
    assert spoken.finished.wait(5)
    assert (typed.error, spoken.phase) == (None, "Ready")
    assert asked(chat) == [SLOW, PROMPT]


def test_an_instant_voice_command_answers_at_once_and_is_saved_after_the_typed_reply(chat):
    typed = DesktopTurn(chat.turns, chat.task, SLOW)
    assert chat.server.delayed.wait(5)
    spoken = chat.voice.submit_audio(chat.task, ["what time is it"])
    assert spoken.finished.wait(5) and spoken.phase == "Ready" and spoken.text
    chat.server.release.set()
    typed.thread.join(5)
    assert typed.error is None
    until(lambda: asked(chat) == [SLOW, "what time is it"])


def test_stopping_a_waiting_message_leaves_the_spoken_turn_alone(chat):
    spoken = chat.voice.submit_audio(chat.task, [SLOW])
    assert chat.server.delayed.wait(5)
    typed = DesktopTurn(chat.turns, chat.task, PROMPT)
    until(lambda: typed.phase.startswith("Waiting"))
    typed.cancel.set()
    typed.thread.join(2)
    assert typed.done and not spoken.finished.is_set()
    chat.server.release.set()
    assert spoken.finished.wait(5)
    assert asked(chat) == [SLOW]


def test_a_failed_turn_lets_the_next_one_run(chat):
    with pytest.raises(Exception, match="nonempty"):
        chat.turns.ask(chat.task, " ")
    done = threading.Thread(target=chat.turns.ask, args=(chat.task, PROMPT), daemon=True)
    done.start()
    done.join(5)
    assert asked(chat) == [PROMPT]


def test_another_chat_does_not_wait(chat):
    other = chat.state.create("admin", "Another chat")
    chat.voice.submit_audio(chat.task, [SLOW])
    assert chat.server.delayed.wait(5)
    typed = DesktopTurn(chat.turns, other, PROMPT)
    typed.thread.join(3)
    assert typed.done and typed.error is None and asked(chat, other) == [PROMPT]
