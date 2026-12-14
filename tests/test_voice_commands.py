"""Simple spoken requests answered from Python: what matches, what must not, and that no model runs."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from jarvis import voice_commands
from jarvis.config import Config
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.voice import Voice
from jarvis.voice_commands import VoiceCommands
from jarvis.window_control import WindowControl
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server
from tests.test_voice import FixtureMic, FixtureSpeaker, FixtureSpeech


NOW = datetime(2026, 12, 12, 15, 5)


class Windows:
    """Records what was asked of the desktop."""

    def __init__(self):
        self.done, self.open, self.allowed = [], {"browser": 7}, True

    def refresh(self):
        pass

    def find_app(self, name):
        return {"sketchpad": ("Sketchpad", "Sketchpad!App"), "ledger": ("Ledger", "Ledger!App")}.get(name)

    def find_window(self, name):
        return self.open.get(name)

    def active(self):
        return self.open.get("active")

    def open_app(self, app_id):
        self.done.append(("open", app_id))

    def switch(self, handle):
        self.done.append(("switch", handle))
        return self.allowed

    def show(self, handle, action):
        self.done.append((action, handle))
        return self.allowed

    def show_desktop(self):
        self.done.append(("desktop",))
        return True


def commands(windows=None, plan_mode=lambda _task: False):
    turns = SimpleNamespace(state=SimpleNamespace(plan_mode=plan_mode))
    return VoiceCommands(turns, windows=windows or Windows(), now=lambda: NOW)


@pytest.mark.parametrize("text, expected", [
    ("Hey Jarvis, what time is it?", "time"), ("Could you tell me the time, please?", "time"),
    ("What's today's date?", "date"), ("What day is it?", "date"),
    ("How much battery do I have left?", "battery"), ("How much RAM is free?", "memory"),
    ("What’s my CPU usage?", "processor"), ("System status.", "computer"), ("Is the model loaded?", "model"),
    ("Show me the desktop.", "desktop"), ("Minimise this window", "minimize"), ("Maximize it.", "maximize"),
    ("What time do you have?", "time"), ("What day do we have today?", "date"), ("Is my battery low?", "battery"),
    ("Is the battery still charging?", "battery"), ("Am I running low on memory?", "memory"),
    ("Is this computer out of memory?", "memory"), ("Is the CPU working hard?", "processor"),
    ("How's the GPU looking?", "graphics"), ("Please hide this window now.", "minimize"),
    ("Get this window out of the way.", "minimize"), ("Make this window bigger.", "maximize"),
])
def test_known_phrases(text, expected):
    assert commands().match(text) == (expected, None)


@pytest.mark.parametrize("text", [
    "What time is it in Tokyo?", "What is the time complexity of quicksort?", "How long do laptop batteries last?",
    "Don't minimize this window.", "How do I hide a window?", "What is a GPU?", "What GPU do I have?", "What a day!",
    "What is RAM?", "Make this bigger.", "Hide me.", "Is the CPU the processor?", "Is it hard on the battery?",
    "Does my laptop have a low battery warning?", "How much time do I have left?", "What day is Christmas on?", "Why is this window so big?",
    "Tell me the time and then write a long story about the clock tower in the village where I grew up.", "",
])
def test_other_requests_go_to_the_model(text):
    assert commands().match(text) is None


@pytest.mark.parametrize("text, done, reply", [
    ("Open Sketchpad.", ("open", "Sketchpad!App"), "Opening Sketchpad."),
    ("Can you start the Ledger app for me?", ("open", "Ledger!App"), "Opening Ledger."),
    ("Switch to Browser", ("switch", 7), "Switched to Browser."),
    ("Minimize Browser", ("minimize", 7), "Minimized Browser."),
    ("Switch to Ledger", None, "Ledger isn’t open."),
    ("Minimize this", None, "No other app’s window is in front."),
    ("Show desktop", ("desktop",), "Here’s the desktop."),
])
def test_apps_and_windows(text, done, reply):
    windows = Windows()
    subject = commands(windows=windows)
    subject._save = lambda *_: None
    assert subject.run(1, text) == reply
    assert windows.done == ([done] if done else [])


def test_names_that_fit_no_app_go_to_the_model_and_refusals_are_reported():
    windows = Windows()
    subject = commands(windows=windows)
    subject._save = lambda *_: None
    assert subject.run(1, "Start with the second point") is None
    assert subject.run(1, "Open the calendar invite") is None
    windows.allowed = False
    assert "didn’t let me" in subject.run(1, "Switch to Browser")


ACTIONS = [("Open Sketchpad.", "Open Sketchpad"), ("Switch to Browser", "Switch to Browser"),
           ("Minimize Browser", "Minimize Browser"), ("Maximize this window", "Maximize the window in front"),
           ("Show desktop", "Show the desktop")]


@pytest.mark.parametrize("text, action", ACTIONS)
def test_actions_wait_for_approval_and_stay_undone_without_it(text, action):
    windows, asked = Windows(), []
    windows.open["active"] = 9
    subject = commands(windows=windows)
    subject._save = lambda *_: None

    def answer(allowed):
        def approve(request):
            assert windows.done == []
            windows.open["active"] = None  # Clicking the card puts the Jarvis window in front.
            asked.append(request)
            return allowed
        return approve

    assert "wasn’t approved" in subject.run(1, text, approve=answer(False))
    assert windows.done == []
    windows.open["active"] = 9
    assert "wasn’t approved" not in subject.run(1, text, approve=answer(True))
    assert asked == [action, action] and len(windows.done) == 1


@pytest.mark.parametrize("text, _action", ACTIONS)
def test_plan_mode_refuses_actions_however_they_were_spoken(text, _action):
    windows = Windows()
    windows.open["active"] = 9
    subject = commands(windows=windows, plan_mode=lambda _task: True)
    subject._save = lambda *_: None
    for approve in (None, lambda _request: pytest.fail("asked for approval")):
        assert subject.run(1, text, approve=approve).startswith("Plan mode is on")
    assert windows.done == []
    assert subject.run(1, "What time is it?") == "It’s 3:05 PM."


def test_plan_mode_turned_on_during_the_wait_still_refuses():
    windows, on = Windows(), []
    subject = commands(windows=windows, plan_mode=lambda _task: bool(on))
    subject._save = lambda *_: None
    assert subject.run(1, "Open Sketchpad", approve=lambda _request: on.append(1) or True).startswith("Plan mode is on")
    assert windows.done == []


@pytest.mark.parametrize("source, opened", [("ptt", True), ("wake", False), ("barge_in", False)])
def test_only_the_button_opens_an_app_when_nothing_can_ask(tmp_path, source, opened):
    with fixture_server() as server:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        state = State(tmp_path / "state.sqlite3", config.project)
        turns = Turns(config, state, make_runtime(config, config.backend))
        speech, windows = FixtureSpeech(), Windows()
        voice = Voice(turns, FixtureMic(), speech, speech, FixtureSpeaker(),
                      commands=VoiceCommands(turns, windows=windows))
        try:
            turn = voice.submit_audio(state.create("admin", "Open an app"), ["Open Sketchpad"], source=source)
            assert turn.finished.wait(5)
        finally:
            voice.close()
        assert (windows.done == [("open", "Sketchpad!App")]) is opened and bool(windows.done) is opened
        assert ("wasn’t approved" in turn.text) is not opened and server.requests == []


def test_stop_phrases():
    for text in ("Stop.", "Okay, stop it", "Jarvis, never mind", "Be quiet!", "That's enough, thanks", "Stop talking"):
        assert VoiceCommands.is_stop(text), text
    for text in ("Stop using bullet points", "How do I stop it", "Cancel my order"):
        assert not VoiceCommands.is_stop(text), text


def test_app_names(monkeypatch):
    monkeypatch.setattr("jarvis.window_control.VENDORS", {"contoso", "fabrikam"})
    control = WindowControl(list_apps=lambda: {
        "Contoso Browser": "browser", "Fabrikam Mail": "mail", "Sketchpad": "sketchpad", "Code Workshop 2022": "a",
        "Code Workshop Lite": "b", "Contoso Reader": "one", "Fabrikam Reader": "two"})
    assert control.find_app("browser") == ("Contoso Browser", "browser")
    assert control.find_app("Fabrikam Mail")[1] == "mail"
    assert [control.find_app(name) for name in ("code workshop", "reader", "sketch", "file")] == [None] * 4


def test_a_command_is_spoken_and_saved_without_the_model(tmp_path):
    with fixture_server() as server:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        state = State(tmp_path / "state.sqlite3", config.project)
        turns = Turns(config, state, make_runtime(config, config.backend))
        speaker, speech = FixtureSpeaker(), FixtureSpeech()
        voice = Voice(turns, FixtureMic(), speech, speech, speaker,
                      commands=VoiceCommands(turns, windows=Windows(), now=lambda: NOW))
        try:
            task = state.create("admin", "Ask the time")
            turn = voice.submit_audio(task, ["Hey Jarvis, what time is it?"], source="wake")
            assert turn.finished.wait(5)
        finally:
            voice.close()
        assert turn.text == "It’s 3:05 PM." and turn.phase == "Ready"
        assert speaker.played == [(turn.id, "It’s 3:05 PM.")]
        assert server.requests == []
        row = state.history(task)[-1]
        assert (row["user_text"], row["final_text"]) == ("what time is it?", "It’s 3:05 PM.")


def test_status_replies(monkeypatch):
    monkeypatch.setattr(voice_commands, "probe_system_ram", lambda: (16384, 6963, None))
    monkeypatch.setattr(voice_commands, "gpu_snapshot", lambda: {"0": {"used_mib": 1536, "total_mib": 8192}})
    assert voice_commands.memory() == "6.8 of 16 gigabytes of memory are free."
    assert voice_commands.graphics() == "1.5 of 8 gigabytes of graphics memory are in use."
    assert [voice_commands.spoken_time(datetime(2026, 1, 1, hour)) for hour in (0, 12)] == [
        "It’s 12:00 AM.", "It’s 12:00 PM."]
