"""Tests for multi-plan workspace runs (continues: true, resume between parts, rejection, and plan limits)."""

from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from jarvis.config import Config, JarvisError
from jarvis.runtime_controller import RuntimeController
from jarvis.runtime_events import (
    PermissionRequestedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
)
from jarvis.state import State
from tests.baseline import ROOT

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows workspace file scope")

GOAL = "Rename every OLD_TOKEN constant to NEW_TOKEN across the 5 fixture modules."

FIXTURE_FILES = {
    "mod_a.py": "A1 = 'OLD_TOKEN_A1'\nA2 = 'OLD_TOKEN_A2'\nA3 = 'OLD_TOKEN_A3'\n",
    "mod_b.py": "B1 = 'OLD_TOKEN_B1'\nB2 = 'OLD_TOKEN_B2'\nB3 = 'OLD_TOKEN_B3'\n",
    "mod_c.py": "C1 = 'OLD_TOKEN_C1'\nC2 = 'OLD_TOKEN_C2'\n",
    "mod_d.py": "D1 = 'OLD_TOKEN_D1'\nD2 = 'OLD_TOKEN_D2'\n",
    "mod_e.py": "E1 = 'OLD_TOKEN_E1'\nE2 = 'OLD_TOKEN_E2'\n",
}

EXPECTED_AFTER_PART1 = {
    "mod_a.py": "A1 = 'NEW_TOKEN_A1'\nA2 = 'NEW_TOKEN_A2'\nA3 = 'NEW_TOKEN_A3'\n",
    "mod_b.py": "B1 = 'NEW_TOKEN_B1'\nB2 = 'NEW_TOKEN_B2'\nB3 = 'NEW_TOKEN_B3'\n",
    "mod_c.py": "C1 = 'NEW_TOKEN_C1'\nC2 = 'NEW_TOKEN_C2'\n",
    "mod_d.py": FIXTURE_FILES["mod_d.py"],
    "mod_e.py": FIXTURE_FILES["mod_e.py"],
}

EXPECTED_FINAL = {
    name: text.replace("OLD_TOKEN", "NEW_TOKEN") for name, text in FIXTURE_FILES.items()
}

CHECK_SCRIPT = """import pathlib
root = pathlib.Path('.')
for name in ('mod_a.py', 'mod_b.py', 'mod_c.py', 'mod_d.py', 'mod_e.py'):
    compile((root / name).read_text(encoding='utf-8'), name, 'exec')
(root / 'check_runs.log').open('a', encoding='utf-8').write('ok\\n')
"""


def _read_action(path):
    return {"action": "workspace_read", "arguments": {"path": path, "start": 1, "count": 20}}


def _part1_actions(*, continues=True):
    return [
        _read_action("mod_a.py"),
        _read_action("mod_b.py"),
        _read_action("mod_c.py"),
        {
            "action": "workspace_plan",
            "arguments": {
                "summary": "Part 1: update mod_a, mod_b, and mod_c (8 edits).",
                "edits": [
                    {"path": "mod_a.py", "before": "A1 = 'OLD_TOKEN_A1'", "after": "A1 = 'NEW_TOKEN_A1'"},
                    {"path": "mod_a.py", "before": "A2 = 'OLD_TOKEN_A2'", "after": "A2 = 'NEW_TOKEN_A2'"},
                    {"path": "mod_a.py", "before": "A3 = 'OLD_TOKEN_A3'", "after": "A3 = 'NEW_TOKEN_A3'"},
                    {"path": "mod_b.py", "before": "B1 = 'OLD_TOKEN_B1'", "after": "B1 = 'NEW_TOKEN_B1'"},
                    {"path": "mod_b.py", "before": "B2 = 'OLD_TOKEN_B2'", "after": "B2 = 'NEW_TOKEN_B2'"},
                    {"path": "mod_b.py", "before": "B3 = 'OLD_TOKEN_B3'", "after": "B3 = 'NEW_TOKEN_B3'"},
                    {"path": "mod_c.py", "before": "C1 = 'OLD_TOKEN_C1'", "after": "C1 = 'NEW_TOKEN_C1'"},
                    {"path": "mod_c.py", "before": "C2 = 'OLD_TOKEN_C2'", "after": "C2 = 'NEW_TOKEN_C2'"},
                ],
                "python_source_check": False,
                "manual_checks": [],
                "continues": continues,
            },
            "notes": "Updated mod_a, mod_b, mod_c; mod_d and mod_e remain.",
        },
    ]


def _part2_actions(*, continues=False, bad_syntax=False):
    e2_after = "E2 = 'NEW_TOKEN_E2" if bad_syntax else "E2 = 'NEW_TOKEN_E2'"
    return [
        _read_action("mod_d.py"),
        _read_action("mod_e.py"),
        {
            "action": "workspace_plan",
            "arguments": {
                "summary": "Part 2: update mod_d and mod_e (4 edits).",
                "edits": [
                    {"path": "mod_d.py", "before": "D1 = 'OLD_TOKEN_D1'", "after": "D1 = 'NEW_TOKEN_D1'"},
                    {"path": "mod_d.py", "before": "D2 = 'OLD_TOKEN_D2'", "after": "D2 = 'NEW_TOKEN_D2'"},
                    {"path": "mod_e.py", "before": "E1 = 'OLD_TOKEN_E1'", "after": "E1 = 'NEW_TOKEN_E1'"},
                    {"path": "mod_e.py", "before": "E2 = 'OLD_TOKEN_E2'", "after": e2_after},
                ],
                "python_source_check": False,
                "manual_checks": [],
                "continues": continues,
            },
        },
    ]


class ScriptedRuntime:
    """Deterministic fake runtime that serves scripted JSON replies and records prompt payloads."""

    def __init__(self, handler):
        self.handler = handler
        self.payloads = []

    def generate(self, messages, mode_name, mode, envelope=None, cancel=None):
        payload = json.loads(messages[-1]["content"])
        self.payloads.append(payload)
        reply = self.handler(payload)
        return SimpleNamespace(
            text=json.dumps(reply),
            usable=True,
            cut_off=False,
            canceled=False,
            elapsed_ms=1,
            first_token_ms=1,
            usage={"prompt_tokens": 100, "completion_tokens": 20},
        )


def _setup_fixture(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    for name, text in FIXTURE_FILES.items():
        (project / name).write_text(text, encoding="utf-8")
    (project / "check.py").write_text(CHECK_SCRIPT, encoding="utf-8")
    state = State(tmp_path / "jarvis.db", "test")
    config = Config.load(ROOT / "jarvis.toml")
    # 49152 context gives the 8-edit tier so 12 edits must split across 2 plans.
    config = replace(config, context=49152, hooks={"code": {str(project): [["python", "check.py"]]}})
    return project, state, config


def _disk_files(project: Path):
    return {name: (project / name).read_text(encoding="utf-8") for name in FIXTURE_FILES}


def _check_run_count(project: Path):
    log = project / "check_runs.log"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


@windows_only
def test_twelve_edits_across_five_files_finishes_as_two_approved_plans(tmp_path):
    project, state, config = _setup_fixture(tmp_path)
    part1 = _part1_actions(continues=True)
    part2 = _part2_actions(continues=False)

    def reply(payload):
        step = len(payload["recent_tool_results"])
        if payload.get("current_part") == 2:
            return part2[step]
        return part1[step]

    runtime = ScriptedRuntime(reply)
    approvals = []
    completed = []
    errors = []
    done = threading.Event()
    between_parts_checked = {}
    controller = None

    def on_event(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals.append(event)
            if len(approvals) == 2:
                # Between part 1 and part 2: part 1 is applied, checked, recorded, and task is NOT completable yet.
                task_id = controller.journal.run(event.run_id)["task_id"]
                between_parts_checked["files"] = _disk_files(project)
                between_parts_checked["check_runs"] = _check_run_count(project)
                between_parts_checked["history_len"] = len(state.history(task_id))
                between_parts_checked["artifacts"] = list(state.status(task_id)["state"]["artifacts"])
                try:
                    state.complete(task_id)
                    between_parts_checked["completed_early"] = True
                except JarvisError:
                    between_parts_checked["completed_early"] = False
            controller.permissions.resolve(event.request_id, approved=True)
        elif isinstance(event, RunCompletedEvent):
            completed.append(event)
            done.set()
        elif isinstance(event, (RunCanceledEvent, RunErrorEvent)):
            errors.append(event)
            done.set()

    controller = RuntimeController(on_event, state=state)
    handle = controller.submit_workspace_flow(
        config, state, runtime, project, GOAL, idempotency_key="twelve-edits"
    )
    assert done.wait(30)
    controller.shutdown()
    assert not errors, errors

    assert len(approvals) == 2
    assert approvals[0].idempotency_key == "twelve-edits"
    assert approvals[1].idempotency_key == "twelve-edits:part2"

    assert between_parts_checked["files"] == EXPECTED_AFTER_PART1
    assert between_parts_checked["check_runs"] == 1
    assert between_parts_checked["history_len"] == 1
    assert set(between_parts_checked["artifacts"]) == {"mod_a.py", "mod_b.py", "mod_c.py"}
    assert between_parts_checked["completed_early"] is False

    # Part 2 model context saw part 1 in completed_parts.
    part2_payloads = [p for p in runtime.payloads if p.get("current_part") == 2]
    assert part2_payloads
    assert part2_payloads[0]["completed_parts"] == [{
        "part": 1,
        "summary": "Part 1: update mod_a, mod_b, and mod_c (8 edits).",
        "landed": ["mod_a.py", "mod_b.py", "mod_c.py"],
    }]

    assert _disk_files(project) == EXPECTED_FINAL
    assert _check_run_count(project) == 2
    assert len(completed) == 1 and completed[0].status == "applied"

    task_id = controller.journal.run(handle.run_id)["task_id"]
    assert len(state.history(task_id)) == 2
    assert set(state.status(task_id)["state"]["artifacts"]) == set(FIXTURE_FILES)
    assert all(row["passed"] for row in state.stop_checks(task_id))
    state.complete(task_id)
    assert state.status(task_id)["status"] == "completed"


@windows_only
def test_closing_jarvis_between_parts_and_resuming_continues_with_part_two(tmp_path):
    project, state, config = _setup_fixture(tmp_path)
    part1 = _part1_actions(continues=True)
    part2 = _part2_actions(continues=False)
    calls = []
    part2_started = threading.Event()
    release_part2 = threading.Event()

    approvals1 = []
    controller1 = None

    def on_event1(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals1.append(event)
            controller1.permissions.resolve(event.request_id, approved=True)

    controller1 = RuntimeController(on_event1, state=state)

    def reply1(payload):
        step = len(payload["recent_tool_results"])
        part = payload.get("current_part", 1)
        calls.append((1, part, step))
        if part == 2:
            # Pause right as part 2 begins so the test can close Jarvis via controller1.shutdown().
            part2_started.set()
            release_part2.wait(10)
            return part2[0]
        return part1[step]

    handle1 = controller1.submit_workspace_flow(config, state, ScriptedRuntime(reply1), project, GOAL)
    assert part2_started.wait(30)
    # Close Jarvis between part 1 and part 2.
    release_part2.set()
    report = controller1.shutdown(timeout=10.0)
    assert report.clean

    assert len(approvals1) == 1
    assert _disk_files(project) == EXPECTED_AFTER_PART1
    assert _check_run_count(project) == 1

    run_row = controller1.journal.run(handle1.run_id)
    task_id = run_row["task_id"]
    assert run_row["status"] == "interrupted"
    assert state.status(task_id)["status"] == "active"
    assert len(state.history(task_id)) == 1
    assert set(state.status(task_id)["state"]["artifacts"]) == {"mod_a.py", "mod_b.py", "mod_c.py"}
    with pytest.raises(JarvisError):
        state.complete(task_id)

    # Reopen Jarvis with a brand-new controller and resume the run.
    approvals2 = []
    completed2 = []
    errors2 = []
    done2 = threading.Event()
    controller2 = None

    def reply2(payload):
        step = len(payload["recent_tool_results"])
        part = payload.get("current_part", 1)
        calls.append((2, part, step))
        assert part == 2, f"Resumed run must not repeat part 1, got part={part}"
        return part2[step]

    def on_event2(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals2.append(event)
            controller2.permissions.resolve(event.request_id, approved=True)
        elif isinstance(event, RunCompletedEvent):
            completed2.append(event)
            done2.set()
        elif isinstance(event, (RunCanceledEvent, RunErrorEvent)):
            errors2.append(event)
            done2.set()

    controller2 = RuntimeController(on_event2, state=state)
    controller2.continue_run(handle1.run_id, config=config, turns=object(), runtime=ScriptedRuntime(reply2))
    assert done2.wait(30)
    controller2.shutdown()
    assert not errors2, errors2

    assert len(approvals2) == 1
    assert len(completed2) == 1 and completed2[0].status == "applied"
    assert _disk_files(project) == EXPECTED_FINAL
    assert _check_run_count(project) == 2
    assert len(state.history(task_id)) == 2  # Part 1 was not duplicated.
    assert set(state.status(task_id)["state"]["artifacts"]) == set(FIXTURE_FILES)
    state.complete(task_id)
    assert state.status(task_id)["status"] == "completed"


@windows_only
def test_rejecting_part_two_leaves_part_one_recorded_and_task_open(tmp_path):
    project, state, config = _setup_fixture(tmp_path)
    part1 = _part1_actions(continues=True)
    part2 = _part2_actions(continues=False)

    def reply(payload):
        step = len(payload["recent_tool_results"])
        return part2[step] if payload.get("current_part") == 2 else part1[step]

    approvals = []
    completed = []
    errors = []
    done = threading.Event()
    controller = None

    def on_event(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals.append(event)
            # Approve part 1, reject part 2.
            controller.permissions.resolve(event.request_id, approved=(len(approvals) == 1))
        elif isinstance(event, RunCompletedEvent):
            completed.append(event)
            done.set()
        elif isinstance(event, (RunCanceledEvent, RunErrorEvent)):
            errors.append(event)
            done.set()

    controller = RuntimeController(on_event, state=state)
    handle = controller.submit_workspace_flow(config, state, ScriptedRuntime(reply), project, GOAL)
    assert done.wait(30)
    controller.shutdown()
    assert not errors, errors

    assert len(approvals) == 2
    assert len(completed) == 1 and completed[0].status == "rejected"
    assert _disk_files(project) == EXPECTED_AFTER_PART1
    assert _check_run_count(project) == 1

    run_row = controller.journal.run(handle.run_id)
    task_id = run_row["task_id"]
    assert run_row["status"] == "failed"
    assert state.status(task_id)["status"] == "active"
    assert len(state.history(task_id)) == 1
    assert set(state.status(task_id)["state"]["artifacts"]) == {"mod_a.py", "mod_b.py", "mod_c.py"}
    assert any("Part 1 applied" in fact for fact in state.status(task_id)["state"]["facts"])
    with pytest.raises(JarvisError):
        state.complete(task_id)


@windows_only
def test_max_plans_cap_stops_further_continuations_and_keeps_task_open(tmp_path):
    project, state, config = _setup_fixture(tmp_path)
    part1 = _part1_actions(continues=True)
    part2 = _part2_actions(continues=True)  # Still claims more work at max_plans=2.

    def reply(payload):
        step = len(payload["recent_tool_results"])
        part = payload.get("current_part", 1)
        assert part <= 2, "Should not start part 3 when max_plans=2"
        return part2[step] if part == 2 else part1[step]

    approvals = []
    done = threading.Event()
    errors = []
    controller = None

    def on_event(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals.append(event)
            controller.permissions.resolve(event.request_id, approved=True)
        elif isinstance(event, RunCompletedEvent):
            done.set()
        elif isinstance(event, (RunCanceledEvent, RunErrorEvent)):
            errors.append(event)
            done.set()

    controller = RuntimeController(on_event, state=state)
    handle = controller.submit_workspace_flow(config, state, ScriptedRuntime(reply), project, GOAL, max_plans=2)
    assert done.wait(30)
    controller.shutdown()
    assert not errors, errors

    assert len(approvals) == 2
    assert _disk_files(project) == EXPECTED_FINAL
    run_row = controller.journal.run(handle.run_id)
    task_id = run_row["task_id"]
    assert run_row["status"] == "failed"
    assert state.status(task_id)["status"] == "active"
    assert len(state.history(task_id)) == 2
    with pytest.raises(JarvisError):
        state.complete(task_id)


@windows_only
def test_part_two_required_check_failure_keeps_task_open_until_fixed(tmp_path):
    project, state, config = _setup_fixture(tmp_path)
    part1 = _part1_actions(continues=True)
    part2_broken = _part2_actions(continues=False, bad_syntax=True)
    part2_fix = [
        _read_action("mod_e.py"),
        {
            "action": "workspace_plan",
            "arguments": {
                "summary": "Fix missing closing quote in mod_e.py.",
                "edits": [
                    {"path": "mod_e.py", "before": "E2 = 'NEW_TOKEN_E2", "after": "E2 = 'NEW_TOKEN_E2'"},
                ],
                "python_source_check": False,
                "manual_checks": [],
                "continues": False,
            },
        },
    ]

    def reply(payload):
        step = len(payload["recent_tool_results"])
        if payload.get("previous_check_failure"):
            return part2_fix[step]
        if payload.get("current_part") == 2:
            return part2_broken[step]
        return part1[step]

    approvals = []
    completed = []
    errors = []
    done = threading.Event()
    completable_during_fix = {}
    controller = None

    def on_event(event):
        if isinstance(event, PermissionRequestedEvent):
            approvals.append(event)
            if len(approvals) == 3:
                task_id = controller.journal.run(event.run_id)["task_id"]
                try:
                    state.complete(task_id)
                    completable_during_fix["ok"] = True
                except JarvisError:
                    completable_during_fix["ok"] = False
            controller.permissions.resolve(event.request_id, approved=True)
        elif isinstance(event, RunCompletedEvent):
            completed.append(event)
            done.set()
        elif isinstance(event, (RunCanceledEvent, RunErrorEvent)):
            errors.append(event)
            done.set()

    controller = RuntimeController(on_event, state=state)
    handle = controller.submit_workspace_flow(
        config, state, ScriptedRuntime(reply), project, GOAL, idempotency_key="fix-part2"
    )
    assert done.wait(30)
    controller.shutdown()
    assert not errors, errors

    assert [a.idempotency_key for a in approvals] == ["fix-part2", "fix-part2:part2", "fix-part2:part2:fix1"]
    assert completable_during_fix["ok"] is False
    assert len(completed) == 1 and completed[0].status == "applied"
    assert _disk_files(project) == EXPECTED_FINAL
    task_id = controller.journal.run(handle.run_id)["task_id"]
    state.complete(task_id)
    assert state.status(task_id)["status"] == "completed"
