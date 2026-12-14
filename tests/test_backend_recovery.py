"""A failed request reloads the model the switcher runs, and the governor leaves that model's settings alone."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from jarvis.app_context import ShellContext
from jarvis.errors import RuntimeFailureError, make_runtime_failure_error
from jarvis.model_registry import MODEL_ID_MINICPM_15B_MOE
from jarvis.resource_governor import ResourceGovernor
from jarvis.runtime import Llama, Result
from jarvis.runtime_controller import RuntimeController
from tests.test_multi_model_switcher import _make_config, _RecordingLifecycle

CONTEXT = 24576


class Lifecycle(_RecordingLifecycle):
    alive = True
    error = None

    def __init__(self):
        super().__init__()
        self.loads = []

    def unload_current(self, profile):
        super().unload_current(profile)
        self.alive = False

    def load_model(self, profile, *, hardware, vision_active=False):
        self.loads.append(profile.tuning)
        if self.error is not None:
            raise self.error
        super().load_model(profile, hardware=hardware, vision_active=vision_active)
        self.alive = True

    def served_model_alias(self):
        return MODEL_ID_MINICPM_15B_MOE if self.alive else None


class Server(Llama):
    """Replies from a script. An error code in it is a failed request, and a crash stops the server."""

    def _generate_once(self, messages, mode_name, mode, on_text=None, *_args, **_kwargs):
        step = self.script.pop(0) if self.script else "Answer."
        if not self.lifecycle.alive:
            step = "backend_crash"
        if isinstance(step, tuple):
            on_text(step[0])
            step = step[1]
        if step in {"backend_crash", "vram_oom", "gpu_unavailable"}:
            if step == "backend_crash":
                self.lifecycle.alive = False
            raise make_runtime_failure_error(step, detail=step)
        if on_text is not None:
            on_text(step)
        return Result(text=step, finish_reason="stop", chunks=1)


@pytest.fixture
def rig(tmp_path):
    config = _make_config(tmp_path)
    lifecycle = Lifecycle()
    runtime = Server(config.endpoints["llama"], 10, config.context)
    runtime.lifecycle, runtime.script = lifecycle, []
    governor = ResourceGovernor(hardware=lifecycle.probe(), probe_fn=lifecycle.probe)
    context = ShellContext.create(
        config, runtime=runtime, governor=governor, lifecycle=lifecycle,
        adapter=SimpleNamespace(controller=RuntimeController(lambda _event: None)))
    registry = context.model_registry
    registry.update_tuning(MODEL_ID_MINICPM_15B_MOE, replace(
        registry.require(MODEL_ID_MINICPM_15B_MOE).tuning, gpu_layers=77, context_length=CONTEXT,
        kv_cache_k="q4_0", kv_cache_v="q4_0"))
    context.model_switcher.request_switch(MODEL_ID_MINICPM_15B_MOE, force_reload=True)
    lifecycle.loads.clear()
    shown = []
    task = context.state.create("admin", "Recovery")
    return SimpleNamespace(
        context=context, lifecycle=lifecycle, runtime=runtime, governor=governor, shown=shown,
        ask=lambda: context.turns.ask(task, "Hello there", on_text=shown.append, tool_mode="off"))


def test_a_turn_keeps_the_loaded_models_hardware_settings(rig):
    before = dict(rig.context.turns.config.hardware)
    assert (before["gpu_layers"], before["kv_cache_k"]) == (77, "q4_0")
    assert rig.ask().text == "Answer."
    assert rig.context.turns.config.hardware == before
    assert rig.context.turns.config.context == CONTEXT


def test_a_crashed_server_is_restarted_with_the_same_settings(rig):
    preset = rig.governor.active_profile
    rig.runtime.script = ["backend_crash"]
    assert rig.ask().text == "Answer."
    assert [(t.gpu_layers, t.context_length) for t in rig.lifecycle.loads] == [(77, CONTEXT)]
    assert rig.governor.active_profile == preset


def test_a_crash_outside_plain_chat_is_restarted_too(rig):
    rig.runtime.script = ["backend_crash"]
    mode = rig.context.config.modes["fast"]
    assert rig.runtime.generate([{"role": "user", "content": "hi"}], "fast", mode).text == "Answer."
    assert len(rig.lifecycle.loads) == 1


def test_a_server_that_is_already_back_is_not_restarted(rig):
    assert rig.context.model_switcher.recover_backend("backend_crash")
    assert rig.lifecycle.loads == []


def test_running_out_of_vram_reloads_with_less_context_and_does_not_save_it(rig):
    rig.runtime.script = ["vram_oom"]
    assert rig.ask().text == "Answer."
    assert [t.context_length for t in rig.lifecycle.loads] == [CONTEXT // 2]
    turns = rig.context.turns
    assert (turns.config.context, rig.runtime.context) == (CONTEXT // 2, CONTEXT // 2)
    assert turns.last_recovery.recovered and turns.last_recovery.fallback_profile_id is None
    assert rig.context.model_registry.active_profile.tuning.context_length == CONTEXT
    # A later crash keeps the lighter settings.
    rig.runtime.script = ["backend_crash"]
    rig.ask()
    assert rig.lifecycle.loads[-1].context_length == CONTEXT // 2


def test_losing_the_gpu_reloads_on_the_cpu(rig):
    rig.runtime.script = ["gpu_unavailable"]
    assert rig.ask().text == "Answer."
    assert [t.gpu_layers for t in rig.lifecycle.loads] == [0]
    assert rig.context.turns.config.hardware["gpu_layers"] == 0


def test_a_reply_already_on_screen_is_not_started_again(rig):
    rig.runtime.script = [("Half an ans", "backend_crash")]
    with pytest.raises(RuntimeFailureError):
        rig.context.core.runtime.generate([{"role": "user", "content": "hi"}], "fast",
                                          rig.context.config.modes["fast"], rig.shown.append)
    assert rig.shown == ["Half an ans"]
    assert rig.lifecycle.loads == []
    assert rig.ask().text == "Answer."  # The next request restarts the server.
    assert len(rig.lifecycle.loads) == 1


def test_a_failed_restart_is_reported_and_not_repeated(rig):
    rig.lifecycle.error = RuntimeError("no server")
    rig.runtime.script = ["backend_crash"]
    for _ in range(2):
        with pytest.raises(RuntimeFailureError) as caught:
            rig.ask()
        assert caught.value.code == "backend_crash"
        assert caught.value.fallback_profile_id is None
    assert len(rig.lifecycle.loads) == 1
    assert not rig.context.model_switcher.model_loaded


def test_a_server_jarvis_does_not_run_is_not_reported_as_recovered(tmp_path):
    config = _make_config(tmp_path)
    lifecycle = SimpleNamespace(alive=True)
    runtime = Server(config.endpoints["llama"], 10, config.context)
    runtime.lifecycle, runtime.script = lifecycle, ["vram_oom"]
    context = ShellContext.create(
        config, runtime=runtime, governor=ResourceGovernor(hardware=_RecordingLifecycle().probe()),
        adapter=SimpleNamespace(controller=RuntimeController(lambda _event: None)))
    with pytest.raises(RuntimeFailureError) as caught:
        context.turns.ask(context.state.create("admin", "No server"), "Hello there", tool_mode="off")
    assert caught.value.fallback_profile_id is None
    assert "stepped down" not in caught.value.user_message
