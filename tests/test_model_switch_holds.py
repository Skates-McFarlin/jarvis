"""A model switch waits for every kind of run that may be using the model server."""

import threading
import time
from types import SimpleNamespace

import pytest

from jarvis.hardware_probe import simulate_hardware
from jarvis.model_registry import DEFAULT_MODEL_ID, MODEL_ID_QWEN_9B, ModelRegistry
from jarvis.model_switcher import ModelSwitcher
from jarvis.resource_governor import ResourceGovernor
from jarvis.runtime import Result
from jarvis.runtime_controller import RuntimeController
from jarvis.state import State
from jarvis.voice import Voice, VoiceTurn
from tests.test_memory_suggestions import USER, config, facts
from tests.test_multi_model_switcher import _RecordingLifecycle


class BlockingRuntime:
    """Answers once released, like a server in the middle of a reply."""

    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()

    def generate(self, *_args, **_kwargs):
        self.started.set()
        assert self.release.wait(10)
        return Result(text=facts(), finish_reason="stop")


@pytest.fixture
def rig(tmp_path):
    state = State(tmp_path / "jarvis.sqlite3", "demo")
    hardware = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384,
                                 ram_available_mib=12288)
    governor = ResourceGovernor(hardware=hardware)
    lifecycle = _RecordingLifecycle()
    switcher = ModelSwitcher(ModelRegistry(state=state, hardware=hardware), governor=governor, lifecycle=lifecycle,
                             probe_fn=lifecycle.probe, vram_teardown_timeout_s=1.0, vram_poll_interval_s=0.01)
    controller = RuntimeController(lambda _event: None, governor=governor)
    runtime = BlockingRuntime()
    yield SimpleNamespace(state=state, governor=governor, lifecycle=lifecycle, switcher=switcher,
                          controller=controller, runtime=runtime)
    runtime.release.set()
    controller.shutdown(timeout=5)


def until(check):
    deadline = time.monotonic() + 10
    while not check():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def assert_switch_waits(rig):
    assert rig.runtime.started.wait(10)
    assert rig.switcher.request_switch(MODEL_ID_QWEN_9B).status == "queued"
    assert rig.lifecycle.events == []
    rig.runtime.release.set()
    until(lambda: rig.lifecycle.events and rig.lifecycle.events[-1] == ("loaded", MODEL_ID_QWEN_9B))
    assert rig.switcher.active_model_id == MODEL_ID_QWEN_9B
    assert not rig.governor.is_turn_active


def test_a_code_edit_holds_the_switch(rig, monkeypatch):
    def propose(*_args, **_kwargs):
        rig.runtime.generate()
        raise RuntimeError("stop here")

    monkeypatch.setattr("jarvis.runtime_controller.Workspace", lambda *_args, **_kwargs: SimpleNamespace(
        task=1, preview=None, fix_round=0, propose=propose))
    rig.controller.submit_workspace_flow(None, rig.state, rig.runtime, "root", "goal")
    assert_switch_waits(rig)


def test_mail_triage_holds_the_switch(rig, monkeypatch):
    monkeypatch.setattr("jarvis.runtime_controller.MailTriage", lambda *_args, **_kwargs: SimpleNamespace(
        task=1, start=lambda *_start: rig.runtime.generate().text))
    rig.controller.submit_mail_triage(None, rig.runtime)
    assert_switch_waits(rig)


def test_a_direct_tool_run_holds_the_switch(rig):
    flow = SimpleNamespace(direct=lambda *_args, **_kwargs: rig.runtime.generate())
    rig.controller.submit_tool_action(flow, 1, "list_write_emails", "{}")
    assert_switch_waits(rig)


def test_a_spoken_turn_holds_the_switch(rig):
    turns = SimpleNamespace(ask=lambda *_args, **_kwargs: rig.runtime.generate())
    speech = SimpleNamespace(transcribe=lambda _frames, _cancel: "hello", synthesize=lambda _text: (b"", 1))
    voice = Voice(turns, None, speech, speech, SimpleNamespace(play=lambda *_args: None, stop=lambda *_args: None),
                  governor=rig.governor)
    try:
        turn = VoiceTurn(1, offline=True)
        voice.active = turn
        threading.Thread(target=voice._respond, args=(turn, ["audio"]), daemon=True).start()
        assert_switch_waits(rig)
    finally:
        voice.close()


def test_a_memory_suggestion_pass_holds_the_switch(rig):
    turns = SimpleNamespace(config=config(), state=rig.state, runtime=rig.runtime, governor=rig.governor,
                            last_turn_untrusted=True)
    # The pass starts while its chat turn is active and outlives it.
    chat = rig.governor.begin_turn()
    rig.controller.memory_suggester.schedule(turns, 1, USER, Result(text="ok", finish_reason="stop"))
    rig.controller.memory_suggester.flush()
    assert rig.runtime.started.wait(10)
    assert rig.switcher.request_switch(MODEL_ID_QWEN_9B).status == "queued"
    rig.governor.end_turn(chat)
    assert rig.switcher.active_model_id == DEFAULT_MODEL_ID
    assert_switch_waits(rig)


def test_a_new_turn_holds_the_switch_before_it_cancels_the_suggestion_pass(rig, monkeypatch):
    held = []
    monkeypatch.setattr(rig.controller.memory_suggester, "cancel",
                        lambda: held.append(rig.governor.is_turn_active))
    rig.controller.submit_turn(SimpleNamespace(), 1, "hello")
    assert held == [True]


def test_runs_that_do_not_use_the_model_leave_the_switch_alone(rig):
    """The switch itself runs as a model_switch run, so holding it would queue it behind itself."""
    for kind in ("model_switch", "knowledge_sync"):
        held = []
        run = rig.controller.submit_custom(lambda *_args: held.append(rig.governor.is_turn_active), kind=kind)
        until(lambda: run not in rig.controller.active_runs())
        assert held == [False]
