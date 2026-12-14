"""The startup load shows as a model switch, and closing ends a load instead of racing it."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis import model_server, model_switcher, qt_app
from jarvis.app_context import ShellContext
from jarvis.config import Config, JarvisError
from jarvis.hardware_probe import simulate_hardware
from jarvis.model_switcher import SubprocessLlamaLifecycle
from jarvis.qml_app import create_qml_shell
from jarvis.runtime_events import RunCompletedEvent
from jarvis.server_key import ServerKey
from tests.test_llama_lifecycle import _FakeProc


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """A window's context whose llama-server never gets ready until healthy is set."""
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    healthy, launched, procs = threading.Event(), threading.Event(), []

    def popen(*_args, **_kwargs):
        procs.append(_FakeProc())
        launched.set()
        return procs[-1]

    monkeypatch.setattr(model_switcher, "resolve_model_paths", lambda *_args, **_kwargs: (gguf, None))
    monkeypatch.setattr(model_switcher.KillOnCloseJob, "assign", lambda *_args: True)
    # Only for the switcher: the hardware probe starts real programs.
    monkeypatch.setattr(model_switcher, "subprocess", SimpleNamespace(
        Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(model_server, "probe_llama_health", lambda *_args: False)
    monkeypatch.setattr("jarvis.model_registry.ModelRegistry.is_model_downloaded", lambda *_args: True)
    lifecycle = SubprocessLlamaLifecycle(
        tmp_path / "llama-server.exe", server_key=ServerKey(tmp_path, 1), port=1, health_check=healthy.is_set)
    monkeypatch.setattr(lifecycle, "_server_answers", lambda: False)
    monkeypatch.setattr(lifecycle, "_verify_serving", lambda _profile: None)
    config = replace(Config.load(Path("jarvis.toml")), state_dir=tmp_path)
    context = ShellContext.create(config, lifecycle=lifecycle, create_runtime=False, auto_connect_quit=False)
    hardware = simulate_hardware(vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536,
                                 ram_available_mib=60000)
    context.model_switcher._probe_fn = lambda: hardware
    yield SimpleNamespace(context=context, switcher=context.model_switcher, lifecycle=lifecycle, healthy=healthy,
                          launched=launched, procs=procs)
    context.adapter.shutdown()
    context.model_switcher.shutdown()


def until(qapp, check):
    deadline = time.monotonic() + 10
    while not check():
        assert time.monotonic() < deadline
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def window(rig, qapp):
    session = create_qml_shell(rig.context, enable_system_tray=False, enable_mica=False, show_window=False, app=qapp)
    yield session
    session.close()
    rig.context.adapter.shutdown()
    qapp.processEvents()


def test_a_message_sent_during_the_startup_load_is_kept(rig, window, qapp):
    state, composer = window.app_state, window.composer_vm
    state.load_active_model()
    assert state.modelSwitching
    assert rig.launched.wait(10)
    assert state.runtimeStatus == "running"
    composer.setText("hello")
    composer.send()
    assert composer.text == "hello"
    assert "finish loading" in state.bannerText

    rig.healthy.set()
    until(qapp, lambda: not state.modelSwitching)
    assert state.runtimeStatus == "ready"
    assert len(rig.procs) == 1
    composer.setText("")


def test_a_failed_startup_load_is_shown(rig, window, qapp, monkeypatch):
    monkeypatch.setattr(rig.lifecycle, "load_model", mock.Mock(side_effect=JarvisError("broken file")))
    window.app_state.load_active_model()
    until(qapp, lambda: not window.app_state.modelSwitching)
    assert window.app_state.bannerTone == "danger"
    assert "No model is loaded" in window.app_state.bannerText


def test_the_window_stays_usable_until_the_shared_server_stops(rig, window, qapp, monkeypatch):
    serving = threading.Event()
    serving.set()
    monkeypatch.setattr(rig.lifecycle, "_server_answers", serving.is_set)
    window.app_state.reclaim_model()
    for _ in range(10):
        qapp.processEvents()
        time.sleep(0.01)
    assert not window.app_state.modelSwitching
    serving.clear()
    until(qapp, lambda: window.app_state.modelSwitching)
    rig.healthy.set()
    until(qapp, lambda: not window.app_state.modelSwitching)
    assert len(rig.procs) == 1


def test_closing_during_a_load_ends_it_quickly_and_leaves_no_server(rig, window):
    before = rig.context.model_registry.active_model_id
    window.app_state.load_active_model()
    assert rig.launched.wait(10)
    started = time.monotonic()
    report = rig.context.adapter.shutdown()
    assert rig.switcher.shutdown()
    assert time.monotonic() - started < 3
    assert report.alive_threads == ()
    # One launch only: closing is not a failed load, so nothing is rolled back.
    assert [proc.terminated for proc in rig.procs] == [True]
    assert rig.lifecycle._process is None
    assert rig.context.model_registry.active_model_id == before


def test_nothing_loads_after_shutdown(rig):
    assert rig.switcher.shutdown()
    with pytest.raises(JarvisError, match="closing"):
        rig.switcher.request_switch(rig.switcher.active_model_id, force_reload=True)
    with pytest.raises(JarvisError, match="closing"):
        rig.lifecycle.load_model(rig.switcher.active_profile, hardware=rig.switcher._probe_fn())
    assert not rig.switcher.recover_backend("vram_oom")
    assert rig.procs == []


def test_a_queued_switch_does_not_start_when_closing_ends_the_turn(rig):
    turn = rig.switcher.begin_turn()
    assert rig.switcher.request_switch(rig.switcher.active_model_id, force_reload=True).status == "queued"
    rig.switcher.cancel_loads()
    assert rig.switcher.end_turn(turn) is None
    assert rig.procs == []


def test_shutdown_gives_up_on_a_load_that_does_not_end(rig):
    held, release = threading.Event(), threading.Event()

    def hold():
        with rig.switcher._lock:
            held.set()
            release.wait(10)

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(5)
    assert rig.switcher.shutdown(timeout=0.1) is False
    release.set()


def test_the_entry_point_loads_through_the_window_and_closes_through_the_switcher(rig, qapp, monkeypatch, tmp_path):
    app_state = mock.Mock()
    quit_calls = []
    monkeypatch.setattr(qt_app.Config, "load", lambda _path: rig.context.config)
    monkeypatch.setattr(qt_app, "isolate_environment", lambda _config: None)
    monkeypatch.setattr(qt_app, "_set_taskbar_identity", lambda: None)
    monkeypatch.setattr(qt_app, "build_llama_lifecycle", lambda _config: rig.lifecycle)
    monkeypatch.setattr(qt_app.ShellContext, "create", lambda *_args, **_kwargs: rig.context)
    monkeypatch.setattr(rig.context.adapter, "follow_events", lambda: None, raising=False)
    monkeypatch.setattr(rig.switcher, "shutdown", lambda: quit_calls.append(True) or True)

    def run(context, *, on_started, app, **_kwargs):
        on_started(SimpleNamespace(app_state=app_state))
        app_state.load_active_model.assert_called_once_with()
        context.adapter.remote_event.emit(RunCompletedEvent(turn_id="t", run_id="r", sequence=1))
        app_state.reclaim_model.assert_called_once_with()
        app.aboutToQuit.emit()
        return 0

    monkeypatch.setattr(qt_app, "run_qml_app", run)
    assert qt_app.main([]) == 0
    assert quit_calls
