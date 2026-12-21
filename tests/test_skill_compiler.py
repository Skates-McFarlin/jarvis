"""Tests for Layer 3 Verified Program Asset Bank, Skill Compiler, SleepCycle integration, and CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jarvis import __main__ as jarvis_cli
from jarvis.config import Config, JarvisError, Mode
from jarvis.hardware_probe import GpuDevice, HardwareProfile
from jarvis.resource_governor import ResourceGovernor
from jarvis.runtime import Result
from jarvis.skill_bank import SkillBank
from jarvis.skill_compiler import (
    CompiledSkillProposal,
    SkillCompiler,
    cluster_completed_traces,
    validate_deterministic_code,
    verify_proposal,
)
from jarvis.skill_traces import record_workflow_trace
from jarvis.sleep_cycle import SleepCycle, ensure_sleep_schema, sleep_status
from jarvis.state import State


JARVIS_DIR = Path(__file__).resolve().parent.parent / "jarvis"


def _make_config(folder: Path, **sleep_overrides):
    sleep_cfg = {
        "enabled": True,
        "idle_seconds": 600.0,
        "require_ac": True,
        "stale_days": 7,
        "poll_seconds": 0.05,
        "max_items": 50,
        "max_threads": 10,
        "compile_skills": False,
    }
    sleep_cfg.update(sleep_overrides)
    return SimpleNamespace(
        state_dir=folder / "state",
        config_dir=folder,
        knowledge_root=folder / "docs",
        project="demo",
        modes={
            "fast": Mode(max_tokens=512, temperature=0.7, top_p=0.9, top_k=20),
            "thinking": Mode(max_tokens=2048, temperature=1.0, top_p=0.95, top_k=20),
        },
        decisions={"memory_conflicts": True},
        memory={"suggestions": True, "extraction_schedule": "sleep_only"},
        sleep=sleep_cfg,
    )


def _make_hardware() -> HardwareProfile:
    return HardwareProfile(
        platform_name="Windows",
        cpu_count=8,
        ram_total_mib=16384,
        ram_available_mib=8192,
        gpus=(
            GpuDevice(
                index=0,
                name="Test 8GB GPU",
                backend="cuda",
                total_mib=8192,
                free_mib=6400,
                used_mib=1792,
            ),
        ),
        available_backends=("cuda", "cpu"),
        preferred_backend="cuda",
    )


class _FakeCompilerRuntime:
    def __init__(self, *, on_generate=None, governor: ResourceGovernor | None = None) -> None:
        self._on_generate = on_generate
        self._governor = governor
        self.calls: list[dict] = []
        self.governor_active_during_generate: list[bool] = []

    def generate(self, messages, mode_name, mode, on_text=None, **kwargs):
        cancel = kwargs.get("cancel")
        if self._governor is not None:
            self.governor_active_during_generate.append(self._governor.is_turn_active)
        call = {
            "messages": messages,
            "mode_name": mode_name,
            "mode": mode,
            "envelope": kwargs.get("envelope"),
            "cancel": cancel,
        }
        self.calls.append(call)
        if cancel is not None and cancel.is_set():
            return Result(text="", canceled=True, finish_reason=None)
        if self._on_generate is not None:
            out = self._on_generate(call, len(self.calls))
            if isinstance(out, Result):
                return out
            return Result(text=str(out), finish_reason="stop")
        return Result(text="{}", finish_reason="stop")


def _sample_steps() -> list[dict]:
    return [
        {
            "index": 0,
            "tool": "read_csv",
            "status": "ok",
            "arguments": {"keys": ["name"], "schema": {"name": {"type": "str"}}, "safe_literals": {"name_ext": ".csv"}},
            "output": {"status": "ok", "format": "csv_preview", "row_count": 3},
            "llm_synthesis_followed": False,
        },
        {
            "index": 1,
            "tool": "save_csv",
            "status": "created",
            "arguments": {"keys": ["name", "rows"], "schema": {}, "safe_literals": {"name_ext": ".csv"}},
            "output": {"status": "created", "format": "text"},
            "llm_synthesis_followed": False,
        },
    ]


def _valid_deterministic_proposal_dict(
    *,
    name: str = "filter_active_rows",
    code: str | None = None,
    assertions: list[dict] | None = None,
    fuzzy_step: dict | None = None,
) -> dict:
    default_code = (
        'params = get_inputs()\n'
        'rows = read_csv(params["source_csv"])\n'
        'kept = [row for row in rows if row.get("status", "").lower() == "active"]\n'
        'saved_name = save_csv(params["target_csv"], kept)\n'
        'print(f"kept {len(kept)}")\n'
        'emit_output({"saved": saved_name, "count": len(kept), "emails": [r["email"] for r in kept]})\n'
    )
    default_assertions = [
        {
            "name": "keeps_active_only",
            "inputs": {"source_csv": "contacts.csv", "target_csv": "active.csv"},
            "mock_tools": {
                "read_csv": [
                    {"email": "a@example.test", "status": "active"},
                    {"email": "b@example.test", "status": "paused"},
                    {"email": "c@example.test", "status": "ACTIVE"},
                ]
            },
            "expected_output": {
                "saved": "active.csv",
                "count": 2,
                "emails": ["a@example.test", "c@example.test"],
            },
            "expected_stdout_contains": ["kept 2"],
            "expected_tool_calls": ["read_csv", "save_csv"],
        },
        {
            "name": "handles_empty_matches",
            "inputs": {"source_csv": "contacts.csv", "target_csv": "none.csv"},
            "mock_tools": {
                "read_csv": [{"email": "x@example.test", "status": "closed"}]
            },
            "expected_output": {
                "saved": "none.csv",
                "count": 0,
                "emails": [],
            },
            "expected_stdout_contains": ["kept 0"],
            "expected_tool_calls": ["read_csv", "save_csv"],
        },
    ]
    return {
        "name": name,
        "trigger_examples": ["filter active rows from <file:.csv> into <file:.csv>"],
        "deterministic_code": code if code is not None else default_code,
        "fuzzy_step": fuzzy_step,
        "input_schema": {
            "type": "object",
            "required": ["source_csv", "target_csv"],
            "properties": {
                "source_csv": {"type": "string", "minLength": 1},
                "target_csv": {"type": "string", "minLength": 1},
            },
        },
        "output_schema": {
            "type": "object",
            "required": ["saved", "count", "emails"],
            "properties": {
                "saved": {"type": "string"},
                "count": {"type": "integer", "minimum": 0},
                "emails": {"type": "array", "items": {"type": "string"}},
            },
        },
        "assertions": assertions if assertions is not None else default_assertions,
    }


class SkillCompilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.config = _make_config(self.root, compile_skills=True)
        self.state = State(self.root / "state" / "jarvis.sqlite3", self.config.project)
        self.governor = ResourceGovernor(hardware=_make_hardware())

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _seed_traces(self, intent: str, count: int, *, outcome: str = "completed") -> list[int]:
        ids = []
        for idx in range(count):
            tid = record_workflow_trace(
                self.state,
                run_id=f"run-{intent[:8]}-{idx}",
                task_id=None,
                text=intent,
                harness_tier="compact",
                steps=_sample_steps(),
                outcome=outcome,
                intent_signature=intent,
            )
            ids.append(tid)
        return ids

    def test_zero_pyside6_imports_in_skill_modules(self):
        forbidden = {"PySide6", "PyQt5", "PyQt6", "qasync"}
        for filename in ("skill_bank.py", "skill_compiler.py"):
            path = JARVIS_DIR / filename
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_clustering_threshold_skips_below_three_and_compiles_at_three(self):
        # Cluster A has only 2 completed + 2 failed -> must be skipped (< 3 successes).
        self._seed_traces("summarize notes <file:.md>", 2, outcome="completed")
        self._seed_traces("summarize notes <file:.md>", 2, outcome="failed")

        # Cluster B has 3 completed -> must be compiled.
        trace_ids = self._seed_traces("filter active rows <file:.csv>", 3, outcome="completed")

        clusters = cluster_completed_traces(self.state, min_traces=3)
        self.assertEqual([c.intent_signature for c in clusters], ["filter active rows <file:.csv>"])
        self.assertEqual(sorted(clusters[0].trace_ids), sorted(trace_ids))

        proposal_json = json.dumps(_valid_deterministic_proposal_dict())
        runtime = _FakeCompilerRuntime(on_generate=lambda _c, _i: proposal_json, governor=self.governor)
        compiler = SkillCompiler(self.config, self.state, runtime, governor=self.governor)

        summary = compiler.compile_pending()
        self.assertEqual(summary.clusters_considered, 1)
        self.assertEqual(summary.skills_compiled, 1)
        self.assertEqual(summary.skills_rejected, 0)
        self.assertFalse(summary.canceled)
        # Governor held turn scope while generating.
        self.assertEqual(runtime.governor_active_during_generate, [True])
        self.assertFalse(self.governor.is_turn_active)

        bank = SkillBank(self.state)
        skills = bank.list()
        self.assertEqual(len(skills), 1)
        skill = skills[0]
        self.assertEqual(skill["name"], "filter_active_rows")
        self.assertEqual(skill["version"], 1)
        self.assertEqual(skill["status"], "pending_approval")
        self.assertEqual(skill["pass_count"], 2)
        self.assertEqual(skill["fail_count"], 0)
        self.assertEqual(skill["source_trace_ids"], sorted(trace_ids))
        self.assertIsNone(skill["fuzzy_prompt_template"])

        # Subsequent compilation skips the already-compiled signature.
        summary2 = compiler.compile_pending()
        self.assertEqual(summary2.clusters_considered, 0)
        self.assertEqual(len(runtime.calls), 1)

        # Marking it needs_repair makes it eligible again and stages version 2 as pending_approval.
        bank.mark_needs_repair(skill["id"], "Column rename broke script")
        summary3 = compiler.compile_pending()
        self.assertEqual(summary3.skills_compiled, 1)
        all_versions = bank.list(intent_pattern="filter active rows <file:.csv>")
        self.assertEqual(len(all_versions), 2)
        self.assertEqual(all_versions[0]["version"], 2)
        self.assertEqual(all_versions[0]["status"], "pending_approval")
        self.assertEqual(all_versions[1]["status"], "disabled")

        # Next pass skips again because latest version is now pending_approval.
        self.assertEqual(cluster_completed_traces(self.state, min_traces=3), [])

    def test_ast_rejection_of_unsafe_code_never_saves_skill(self):
        unsafe_snippets = [
            "import os\nos.system('whoami')\nemit_output({'ok': True})",
            "x = ().__class__.__bases__\nemit_output({'ok': True})",
            "with open('secret.txt') as f:\n    data = f.read()",
            "msg = '{0.__class__}'.format(1)\nemit_output({'ok': True})",
            "class Bad:\n    pass",
            "eval('1 + 1')\nemit_output({'ok': True})",
            "assert True",
            "x = __builtins__",
        ]
        for snippet in unsafe_snippets:
            ok, err = validate_deterministic_code(snippet)
            self.assertFalse(ok, f"Unsafe snippet unexpectedly passed AST check: {snippet!r}")
            self.assertTrue(err)

        self._seed_traces("unsafe workflow <file:.csv>", 3, outcome="completed")
        bad_proposal = _valid_deterministic_proposal_dict(
            name="unsafe_skill",
            code="import os\nos.system('echo nope')\nemit_output({'saved': 'a', 'count': 0, 'emails': []})",
        )
        runtime = _FakeCompilerRuntime(on_generate=lambda _c, _i: json.dumps(bad_proposal))
        compiler = SkillCompiler(self.config, self.state, runtime)
        summary = compiler.compile_pending()

        self.assertEqual(summary.skills_compiled, 0)
        self.assertEqual(summary.skills_rejected, 1)
        self.assertFalse(summary.outcomes[0].verification.ast_valid)
        self.assertEqual(SkillBank(self.state).list(), [])

    def test_failing_sandbox_assertions_prevent_saving(self):
        self._seed_traces("mismatch workflow <file:.csv>", 3, outcome="completed")
        # Second assertion expects count=99 while code emits count=0 -> 50% pass rate must reject!
        bad_assertions = _valid_deterministic_proposal_dict()["assertions"]
        bad_assertions[1]["expected_output"]["count"] = 99
        proposal_dict = _valid_deterministic_proposal_dict(name="mismatched_skill", assertions=bad_assertions)

        runtime = _FakeCompilerRuntime(on_generate=lambda _c, _i: json.dumps(proposal_dict))
        compiler = SkillCompiler(self.config, self.state, runtime)
        summary = compiler.compile_pending()

        self.assertEqual(summary.skills_compiled, 0)
        self.assertEqual(summary.skills_rejected, 1)
        report = summary.outcomes[0].verification
        self.assertTrue(report.ast_valid)
        self.assertFalse(report.passed)
        self.assertEqual(report.passed_count, 1)
        self.assertEqual(report.failed_count, 1)
        self.assertEqual(SkillBank(self.state).list(), [])

    def test_selective_decomposition_with_single_fuzzy_step_and_limit_enforcement(self):
        fuzzy_spec = {
            "purpose": "Draft a concise two-line digest from filtered notes.",
            "prompt_template": "Summarize the following items into a single short subject and digest.",
            "input_schema": {
                "type": "object",
                "required": ["items"],
                "properties": {"items": {"type": "array", "items": {"type": "string"}}},
            },
            "output_schema": {
                "type": "object",
                "required": ["summary"],
                "properties": {"summary": {"type": "string", "minLength": 1}},
            },
        }
        good_code = (
            'params = get_inputs()\n'
            'rows = read_csv(params["source_csv"])\n'
            'titles = [r["title"].strip() for r in rows if r.get("title")]\n'
            'digest = fuzzy_step({"items": titles})\n'
            'emit_output({"count": len(titles), "summary": digest["summary"]})\n'
        )
        proposal = CompiledSkillProposal.model_validate({
            "name": "digest_notes_csv",
            "trigger_examples": ["summarize titles from <file:.csv>"],
            "deterministic_code": good_code,
            "fuzzy_step": fuzzy_spec,
            "input_schema": {
                "type": "object",
                "required": ["source_csv"],
                "properties": {"source_csv": {"type": "string"}},
            },
            "output_schema": {
                "type": "object",
                "required": ["count", "summary"],
                "properties": {
                    "count": {"type": "integer"},
                    "summary": {"type": "string"},
                },
            },
            "assertions": [
                {
                    "name": "summarizes_two_titles",
                    "inputs": {"source_csv": "items.csv"},
                    "mock_tools": {
                        "read_csv": [{"title": "Alpha"}, {"title": "Beta"}],
                        "fuzzy_step": {"summary": "Two items: Alpha and Beta."},
                    },
                    "expected_output": {"count": 2, "summary": "Two items: Alpha and Beta."},
                    "expected_tool_calls": ["read_csv", "fuzzy_step"],
                }
            ],
        })
        report = verify_proposal(proposal)
        self.assertTrue(report.passed, report.error)
        self.assertEqual(report.passed_count, 1)

        # Calling fuzzy_step twice must fail verification (at most one narrow fuzzy step).
        two_calls_code = (
            'params = get_inputs()\n'
            'a = fuzzy_step({"items": ["one"]})\n'
            'b = fuzzy_step({"items": ["two"]})\n'
            'emit_output({"count": 2, "summary": a["summary"] + b["summary"]})\n'
        )
        bad_proposal = proposal.model_copy(update={"deterministic_code": two_calls_code})
        bad_report = verify_proposal(bad_proposal)
        self.assertFalse(bad_report.passed)
        self.assertIn("fuzzy_limit", bad_report.error or "")

    def test_pending_approval_default_and_promotion_guards(self):
        bank = SkillBank(self.state)
        with self.assertRaises(JarvisError):
            bank.stage(
                name="direct_active",
                intent_pattern="do thing",
                deterministic_code="emit_output({'ok': True})",
                status="active",
            )
        candidate = bank.stage(
            name="unverified_candidate",
            intent_pattern="do candidate thing",
            deterministic_code="emit_output({'ok': True})",
            status="candidate",
        )
        with self.assertRaises(JarvisError):
            bank.promote(candidate["id"])

        pending = bank.stage(
            name="verified_pending",
            intent_pattern="do verified thing",
            deterministic_code="emit_output({'ok': True})",
            pass_count=2,
        )
        self.assertEqual(pending["status"], "pending_approval")
        active = bank.promote(pending["id"])
        self.assertEqual(active["status"], "active")
        disabled = bank.disable(pending["id"], reason="Superseded by user")
        self.assertEqual(disabled["status"], "disabled")
        self.assertEqual(disabled["last_error"], "Superseded by user")

    def test_sleep_cycle_phase_d_and_cancel_preemption(self):
        self._seed_traces("cluster one <file:.csv>", 3, outcome="completed")
        self._seed_traces("cluster two <file:.csv>", 3, outcome="completed")

        # When compile_skills=False (default), SleepCycle skips Phase D completely.
        cfg_off = _make_config(self.root, compile_skills=False)
        rt_off = _FakeCompilerRuntime(on_generate=lambda _c, _i: json.dumps(_valid_deterministic_proposal_dict()))
        cycle_off = SleepCycle(
            cfg_off,
            self.state,
            rt_off,
            governor=self.governor,
            ac_power_fn=lambda: True,
            idle_seconds_fn=lambda: 1800.0,
        )
        res_off = cycle_off.run(force=True)
        self.assertEqual(res_off["status"], "completed")
        self.assertEqual(res_off["skills_compiled"], 0)
        self.assertEqual(len(rt_off.calls), 0)
        self.assertEqual(SkillBank(self.state).list(), [])

        # When compile_skills=True, cancel set after cluster 1 preempts cluster 2 immediately.
        cancel = threading.Event()

        def on_gen(call, idx):
            if idx == 1:
                # Let cluster 1 finish generating and compiling, then cancel before cluster 2 starts.
                return json.dumps(_valid_deterministic_proposal_dict(name="cluster_one_skill"))
            return json.dumps(_valid_deterministic_proposal_dict(name="cluster_two_skill"))

        class _CancelAfterFirstSkillRuntime(_FakeCompilerRuntime):
            pass

        orig_stage = SkillBank.stage

        def stage_and_cancel(bank_self, **kwargs):
            row = orig_stage(bank_self, **kwargs)
            cancel.set()
            return row

        rt_on = _CancelAfterFirstSkillRuntime(on_generate=on_gen, governor=self.governor)
        cycle_on = SleepCycle(
            self.config,
            self.state,
            rt_on,
            governor=self.governor,
            ac_power_fn=lambda: True,
            idle_seconds_fn=lambda: 1800.0,
        )
        with patch.object(SkillBank, "stage", stage_and_cancel):
            res_canceled = cycle_on.run(force=True, cancel=cancel)

        self.assertEqual(res_canceled["status"], "canceled")
        self.assertEqual(res_canceled["reason"], "preempted")
        self.assertEqual(res_canceled["skills_compiled"], 1)
        self.assertEqual(len(rt_on.calls), 1)
        self.assertEqual(len(SkillBank(self.state).list()), 1)

        # Completing a clean pass compiles the second cluster and records skills_compiled=1.
        rt_finish = _FakeCompilerRuntime(
            on_generate=lambda _c, _i: json.dumps(_valid_deterministic_proposal_dict(name="cluster_two_skill")),
            governor=self.governor,
        )
        cycle_finish = SleepCycle(
            self.config,
            self.state,
            rt_finish,
            governor=self.governor,
            ac_power_fn=lambda: True,
            idle_seconds_fn=lambda: 1800.0,
        )
        self.assertTrue(cycle_finish.has_pending_work())
        res_done = cycle_finish.run(force=True)
        self.assertEqual(res_done["status"], "completed")
        self.assertEqual(res_done["skills_compiled"], 1)

        status = sleep_status(
            self.config,
            self.state,
            ac_power_fn=lambda: True,
            idle_seconds_fn=lambda: 1800.0,
        )
        self.assertEqual(status["compiled_skills"].get("pending_approval"), 2)
        self.assertEqual(status["last_run"]["skills_compiled"], 1)

    def test_ensure_sleep_schema_adds_skills_compiled_to_existing_table(self):
        legacy_db = self.root / "legacy.sqlite3"
        conn = sqlite3.connect(legacy_db)
        try:
            conn.executescript(
                """
                CREATE TABLE projects (name TEXT PRIMARY KEY);
                CREATE TABLE sleep_runs (
                    id INTEGER PRIMARY KEY,
                    project TEXT NOT NULL REFERENCES projects(name),
                    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    finished_at TEXT,
                    status TEXT NOT NULL DEFAULT 'running',
                    items_processed INTEGER NOT NULL DEFAULT 0,
                    suggestions_staged INTEGER NOT NULL DEFAULT 0,
                    merges_suggested INTEGER NOT NULL DEFAULT 0,
                    threads_compacted INTEGER NOT NULL DEFAULT 0,
                    reason TEXT NOT NULL DEFAULT ''
                );
                """
            )
            ensure_sleep_schema(conn)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(sleep_runs)")}
            self.assertIn("skills_compiled", cols)
        finally:
            conn.close()

    def test_config_validates_sleep_compile_skills_toggle(self):
        base_toml = Path("jarvis.toml").read_text(encoding="utf-8")
        good_cfg_path = self.root / "good.toml"
        good_cfg_path.write_text(
            base_toml.replace("compile_skills = false", "compile_skills = true"),
            encoding="utf-8",
        )
        loaded = Config.load(good_cfg_path)
        self.assertTrue(loaded.sleep["compile_skills"])

        bad_cfg_path = self.root / "bad.toml"
        bad_cfg_path.write_text(
            base_toml.replace("compile_skills = false", 'compile_skills = "yes"'),
            encoding="utf-8",
        )
        with self.assertRaises(JarvisError):
            Config.load(bad_cfg_path)

    def test_cli_compiled_skills_list_inspect_approve_disable(self):
        cli_state_dir = self.root / "cli_state"
        cfg_file = self.root / "jarvis.toml"
        cfg_file.write_text(
            Path("jarvis.toml")
            .read_text(encoding="utf-8")
            .replace('state_dir = ".jarvis"', f'state_dir = "{cli_state_dir.as_posix()}"'),
            encoding="utf-8",
        )
        cli_state = State(cli_state_dir / "jarvis.sqlite3", "jarvis")
        staged = SkillBank(cli_state).stage(
            name="cli_demo_skill",
            intent_pattern="filter active rows <file:.csv>",
            trigger_examples=["filter active rows from <file:.csv>"],
            deterministic_code='emit_output({"ok": True})',
            input_schema={"type": "object"},
            output_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
            assertions=[{"name": "ok_case", "inputs": {}, "mock_tools": {}, "expected_output": {"ok": True}}],
            source_trace_ids=[1, 2, 3],
            pass_count=1,
        )
        skill_id = staged["id"]

        captured: list = []
        with patch.object(jarvis_cli, "output", side_effect=captured.append):
            rc_list = jarvis_cli.main(["--config", str(cfg_file), "compiled-skills", "list"])
        self.assertEqual(rc_list, 0)
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]), 1)
        self.assertEqual(captured[0][0]["id"], skill_id)
        self.assertEqual(captured[0][0]["status"], "pending_approval")

        captured.clear()
        with patch.object(jarvis_cli, "output", side_effect=captured.append):
            rc_inspect = jarvis_cli.main(["--config", str(cfg_file), "compiled-skills", "inspect", str(skill_id)])
        self.assertEqual(rc_inspect, 0)
        self.assertEqual(captured[0]["deterministic_code"], 'emit_output({"ok": True})')
        self.assertEqual(captured[0]["source_trace_ids"], [1, 2, 3])

        captured.clear()
        with patch.object(jarvis_cli, "output", side_effect=captured.append):
            rc_approve = jarvis_cli.main(["--config", str(cfg_file), "compiled-skills", "approve", str(skill_id)])
        self.assertEqual(rc_approve, 0)
        self.assertEqual(captured[0]["status"], "active")

        captured.clear()
        with patch.object(jarvis_cli, "output", side_effect=captured.append):
            rc_disable = jarvis_cli.main([
                "--config", str(cfg_file), "compiled-skills", "disable", str(skill_id), "--reason", "User paused",
            ])
        self.assertEqual(rc_disable, 0)
        self.assertEqual(captured[0]["status"], "disabled")
        self.assertEqual(captured[0]["last_error"], "User paused")

        captured.clear()
        with patch.object(jarvis_cli, "output", side_effect=captured.append):
            rc_filtered = jarvis_cli.main([
                "--config", str(cfg_file), "compiled-skills", "list", "--status", "disabled",
            ])
        self.assertEqual(rc_filtered, 0)
        self.assertEqual(len(captured[0]), 1)
        self.assertEqual(captured[0][0]["id"], skill_id)


if __name__ == "__main__":
    unittest.main()
