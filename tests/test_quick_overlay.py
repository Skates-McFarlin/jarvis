"""The quick overlay: what it captures, what it sends, and how the shortcut and "Hey Jarvis" open it."""

from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest
from PySide6.QtGui import QGuiApplication

from jarvis import quick_context
from jarvis.quick_context import ContextRead
from jarvis.screen_capture import Rect
from jarvis.screen_uia import Control, WindowTree
from jarvis.ui.global_hotkey import parse_hotkey
from jarvis.voice import Voice
from jarvis.voice_commands import VoiceCommands
from tests.test_voice import FixtureSpeaker, FixtureSpeech
from tests.test_voice_commands import Windows
from tests.test_wake import ScriptedWake, WakeMic
from tests.test_window_features import FakeVoice, qapp, settle, texts, until, window  # noqa: F401

BOX = Rect(0, 0, 100, 100)


def tree(*names):
    return WindowTree("Plant notes", BOX, [Control("text", name, BOX) for name in names])


class Read:
    """A finished read of another app's window."""

    def __init__(self, selection="", controls=None, done=True):
        self.title, self.selection, self.tree, self.done = "Plant notes", selection, controls, done
        self.selected = threading.Event()
        self.selected.set()


@pytest.fixture()
def quick(window, monkeypatch):  # noqa: F811
    """The overlay of the real window, with the other app and the clipboard replaced."""
    box = SimpleNamespace(vm=window.session.quick_vm, read=Read(), clipboard="", sent=[])

    def reply(messages):
        box.sent.append(messages)
        return "It runs at 47 rpm."

    window.reply = reply
    monkeypatch.setattr(quick_context, "start_context", lambda: box.read)
    monkeypatch.setattr(quick_context, "clipboard_is_private", lambda: False)
    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(
        lambda: SimpleNamespace(text=lambda: box.clipboard, ownsClipboard=lambda: False, setText=lambda _text: None)))
    box.vm._copied_at = None
    return box


def included(quick):
    return [item["kind"] for item in quick.vm.contextItems if item["on"]]


def ask(quick, window, qapp, text):  # noqa: F811
    assert quick.vm.ask(text)
    until(qapp, lambda: not quick.vm.busy)
    settle(window, qapp)


def test_selected_text_is_sent_and_the_open_chat_is_left_alone(quick, window, qapp):  # noqa: F811
    quick.read = Read("Turbine speed 47 rpm", tree("Alpha", "Beta"))
    quick.vm.summon()
    assert quick.vm.visible and included(quick) == ["selection"]
    ask(quick, window, qapp, "How fast is it today?")
    sent = str(quick.sent[-1])
    assert "Turbine speed 47 rpm" in sent and "Alpha" not in sent
    assert "Turbine speed" not in quick.sent[-1][0]["content"]
    assert [block["rawText"] for block in quick.vm.answerBlocks] == ["It runs at 47 rpm."]
    assert texts(window) == []

    # A follow-up keeps the context and the conversation. The window can be added to it.
    quick.vm.toggleContext("window")
    ask(quick, window, qapp, "And the rest?")
    sent = str(quick.sent[-1])
    assert "Turbine speed 47 rpm" in sent and "Alpha" in sent and "How fast is it today?" in sent

    # The saved chat holds the question and answer, not the captured text, and is marked as untrusted.
    state, task = window.ctx.state, quick.vm._task_id
    history = state.history(task)
    assert [turn["user_text"] for turn in history] == ["How fast is it today?", "And the rest?"]
    assert "Turbine speed" not in str(history)
    assert state.turn_taint(history[0]["id"]) == {"attachment"}
    quick.vm.openInJarvis()
    assert not quick.vm.visible and window.chat.activeTaskId == task and len(texts(window)) == 4


def test_one_source_is_chosen_and_private_clipboards_are_skipped(quick, monkeypatch):
    quick.read, quick.clipboard = Read("", tree("Alpha")), "copied words"
    quick.vm.summon()
    assert included(quick) == ["window"]  # The clipboard is only offered, because it may be old.
    quick.vm.close()
    quick.vm._on_copied()
    quick.vm.summon()
    assert included(quick) == ["clipboard"]
    quick.vm.close()
    monkeypatch.setattr(quick_context, "clipboard_is_private", lambda: True)
    quick.vm.summon()
    assert [item["kind"] for item in quick.vm.contextItems] == ["window"]
    quick.vm.close()
    assert quick.vm.contextItems == []


def test_a_question_waits_for_the_window_to_be_read(quick, window, qapp):  # noqa: F811
    quick.read = Read("", tree("Turbine speed 47 rpm"), done=False)
    quick.vm.summon()
    assert quick.vm.reading and quick.vm.ask("How fast?")
    qapp.processEvents()
    assert quick.sent == []
    quick.read.done = True
    until(qapp, lambda: not quick.vm.busy)
    settle(window, qapp)
    assert "Turbine speed 47 rpm" in str(quick.sent[-1])


def test_a_lookup_never_sends_captured_text_to_the_web(quick, window, qapp, monkeypatch):  # noqa: F811
    monkeypatch.setattr(window.ctx.turns, "answer_web", lambda *_a, **_k: pytest.fail("searched the web"))
    quick.read = Read("Turbine speed 47 rpm")
    quick.vm.summon()
    ask(quick, window, qapp, "Search the web for this turbine")
    assert quick.vm.answerBlocks[0]["rawText"].startswith("Offline for this turn.")


def test_shortcut_closes_the_overlay_only_when_it_is_in_use(quick):
    quick.vm.summon()
    quick.vm.setFocused(False)
    quick.read = Read("Second window")
    quick.vm.summon()
    assert quick.vm.visible and included(quick) == ["selection"]
    quick.vm.setFocused(True)
    quick.vm.summon()
    assert not quick.vm.visible


def test_hey_jarvis_answers_about_the_window_in_the_overlay(quick, window, qapp):  # noqa: F811
    quick.read = Read("", tree("Turbine speed 47 rpm"))
    mic = WakeMic()

    class Speech(FixtureSpeech):
        @staticmethod
        def transcribe(frames, cancel):
            return "Hey Jarvis, how fast is it"

    speech = Speech()
    voice = Voice(window.ctx.turns, mic, speech, speech, FixtureSpeaker(), wake=ScriptedWake())
    window.ctx.attach_voice(voice)
    try:
        window.overlay.setWakeEnabled(True)
        until(qapp, mic.opened.is_set)
        mic.frames.put("wake")
        until(qapp, lambda: quick.vm.voiceActive)
        assert quick.vm.visible and not window.overlay.voiceHudVisible
        for frame in ("voice", "voice", *[""] * 8):
            mic.frames.put(frame)
        until(qapp, lambda: quick.vm.hasAnswer and not quick.vm.busy)
        assert "Turbine speed 47 rpm" in str(quick.sent[-1])
        assert quick.vm.question == "how fast is it" and not window.overlay.voiceHudVisible
        assert texts(window) == ["how fast is it", "It runs at 47 rpm."]  # Spoken requests stay in the open chat.

        # With no request after the phrase, the overlay goes away by itself.
        quick.vm.close()
        until(qapp, mic.opened.is_set)
        mic.frames.put("wake")
        until(qapp, lambda: quick.vm.voiceActive)
        for _ in range(40):
            mic.frames.put("")
        until(qapp, lambda: not quick.vm.visible)
        assert len(quick.sent) == 1
    finally:
        voice.close()


@pytest.mark.parametrize("answer", ["approve", "reject", "stop", "timeout"])
def test_hey_jarvis_opens_an_app_only_after_a_click(quick, window, qapp, monkeypatch, answer):  # noqa: F811
    if answer == "timeout":
        monkeypatch.setattr("jarvis.runtime_controller.VOICE_APPROVAL_SECONDS", 0.5)
    mic, windows = WakeMic(), Windows()

    class Speech(FixtureSpeech):
        @staticmethod
        def transcribe(frames, cancel):
            return "Hey Jarvis, open Sketchpad"

    speech = Speech()
    voice = Voice(window.ctx.turns, mic, speech, speech, FixtureSpeaker(), wake=ScriptedWake(),
                  commands=VoiceCommands(window.ctx.turns, windows=windows))
    window.ctx.attach_voice(voice)
    try:
        window.overlay.setWakeEnabled(True)
        until(qapp, mic.opened.is_set)
        mic.frames.put("wake")
        until(qapp, lambda: quick.vm.voiceActive)
        for frame in ("voice", "voice", *[""] * 8):
            mic.frames.put(frame)
        until(qapp, lambda: window.workspace.pendingApprovalCount == 1)
        turn, card = voice.active, window.chat.transcriptModel.messages()[-1].permission
        assert (card.summary, card.details) == ("Open Sketchpad", "Jarvis heard: “open Sketchpad”")
        assert quick.vm.status == "Approve it in the Jarvis window" and windows.done == []
        if answer == "approve":
            window.chat.approvePermission(card.request_id)
        elif answer == "reject":
            window.chat.denyPermission(card.request_id)
        elif answer == "stop":
            quick.vm.stop()
        until(qapp, lambda: turn.finished.is_set() and window.workspace.pendingApprovalCount == 0
              and not quick.vm.busy)
        qapp.processEvents()
        assert windows.done == ([("open", "Sketchpad!App")] if answer == "approve" else [])
        assert not any(message.is_streaming for message in window.chat.transcriptModel.messages())
        if answer != "stop":
            assert texts(window)[-1] == turn.text and quick.sent == []
            assert ("wasn’t approved" in turn.text) is (answer != "approve")
    finally:
        voice.close()


def test_a_chat_started_by_voice_keeps_plan_mode(window):  # noqa: F811
    window.ctx.attach_voice(FakeVoice())
    window.composer.setPlanMode(True)
    window.overlay.setWakeEnabled(True)
    assert window.ctx.state.plan_mode(window.chat.activeTaskId) and window.composer.planMode


@pytest.mark.skipif(sys.platform != "win32", reason="Windows windows")
def test_reading_survives_a_hung_app_and_takes_a_browser_selection_from_the_tree(monkeypatch):
    monkeypatch.setattr(quick_context, "SELECTION_SECONDS", 0.05)
    found = tree("Alpha")
    found.selection = "from the page"
    user = quick_context.DesktopCapture().user
    desktop = SimpleNamespace(title=lambda _h: "A  title", window_bounds=lambda _h: BOX, user=user)
    hung = threading.Event()
    read = ContextRead(desktop, 1, select=lambda: hung.wait(5),
                       read_tree=lambda *_a, **_k: SimpleNamespace(wait=lambda: found))
    assert read.finished.wait(2)
    hung.set()
    assert (read.title, read.selection, read.tree) == ("A title", "from the page", found)


def test_shortcut_text():
    assert parse_hotkey("Ctrl+Alt+J") == (3, ord("J"))
    assert parse_hotkey("win + shift + space") == (12, 0x20)
    assert parse_hotkey("F8") == (0, 0x77)
    for wrong in ("J", "Shift+J", "Ctrl+", "Ctrl+Ctrl+J", "Hyper+J", "F25"):
        assert parse_hotkey(wrong) is None
