"""Tests for Tier B Sleep Cycle: behavior-only LoRA dataset export and hardware-gated GGUF training."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from jarvis import __main__ as jarvis_main
from jarvis import project_cli
from jarvis.artifacts import emails as emails_artifact
from jarvis.config import Config, Endpoint, JarvisError, Mode
from jarvis.hardware_probe import simulate_hardware
from jarvis.lora_dataset import (
    CATEGORY_STANDING_PREFERENCE,
    CATEGORY_TOOL_SCHEMA_REPAIR,
    CATEGORY_USER_EDIT,
    export_behavior_dataset,
)
from jarvis.lora_registry import LoraRegistry
from jarvis.lora_train import (
    TrainingPlan,
    check_training_gates,
    run_lora_smoke_eval,
    run_unsloth_gguf_training,
    train_lora,
)
from jarvis.memory import Memory
from jarvis.model_registry import DEFAULT_MODEL_ID
from jarvis.resource_governor import ResourceGovernor
from jarvis.state import State
from jarvis.taint import Approval, UNTRUSTED_NOTE
from jarvis.tool_schema import EmailDraftCreate, parse_envelope


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_config(root: Path, *, lora: dict | None = None) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="demo",
        context=8192,
        timeout_seconds=30.0,
        max_history_pairs=4,
        max_prompt_bytes=12000,
        endpoints={"llama": Endpoint("http://127.0.0.1:8080", DEFAULT_MODEL_ID)},
        modes={"fast": Mode(256, 0.7, 0.8, 20), "thinking": Mode(1024, 1.0, 0.95, 20)},
        hardware={},
        lora=lora if lora is not None else {
            "enabled": True,
            "active_adapter": "",
            "default_scale": 1.0,
            "min_ram_gib": 30,
            "require_ac": True,
        },
    )


class _StubLifecycle:
    def __init__(self, *, still_answering: bool = False) -> None:
        self.unload_calls: list[object] = []
        self._still_answering = still_answering

    def unload_current(self, profile) -> None:
        self.unload_calls.append(profile)

    def _server_answers(self) -> bool:
        return self._still_answering


class LoraTrainingBoundaryAndConfigTests(unittest.TestCase):
    def test_zero_pyside6_imports_in_lora_modules_and_script(self):
        forbidden = {"PySide6", "PyQt5", "PyQt6", "qasync"}
        targets = (
            REPO_ROOT / "jarvis" / "lora_dataset.py",
            REPO_ROOT / "jarvis" / "lora_train.py",
            REPO_ROOT / "jarvis" / "project_cli.py",
            REPO_ROOT / "scripts" / "train_lora.py",
        )
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden, str(path))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, str(path))

    def test_jarvis_toml_and_config_validate_lora_training_gates(self):
        cfg = Config.load(REPO_ROOT / "jarvis.toml")
        self.assertEqual(cfg.lora.get("min_ram_gib"), 30)
        self.assertIs(cfg.lora.get("require_ac"), True)

        base_toml = (REPO_ROOT / "jarvis.toml").read_text(encoding="utf-8")
        prefix = base_toml.split("[lora]")[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_block in (
                "[lora]\nmin_ram_gib = 0\n",
                "[lora]\nmin_ram_gib = -4\n",
                "[lora]\nmin_ram_gib = true\n",
                "[lora]\nrequire_ac = \"yes\"\n",
            ):
                bad_path = root / "bad.toml"
                bad_path.write_text(prefix + bad_block, encoding="utf-8")
                with self.assertRaises(JarvisError, msg=bad_block):
                    Config.load(bad_path)


class LoraBehaviorDatasetTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "state"
        self.state = State(self.state_dir / "jarvis.sqlite3", "demo")
        self.memory = Memory(self.state)

    def _save_turn(self, task_id: int, user_text: str, final_text: str, *, taint=(), parent_turn_id=None) -> int:
        task, _, _, gen = self.state.snapshot(task_id, 4)
        kwargs = {"taint": taint}
        if parent_turn_id is not None:
            kwargs["parent_turn_id"] = parent_turn_id
        return self.state.save_turn(task, gen, user_text, final_text, **kwargs)

    def _insert_approved_edit(
        self,
        *,
        request_id: str,
        task_id: int,
        artifact: dict,
        changes: dict,
        summary: str = "Save draft",
        reason: str = "",
    ) -> None:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO permission_records(
                       request_id, project, task_id, run_id, tool, summary, decision, reason,
                       details, artifact, changes
                   ) VALUES (?, ?, ?, ?, ?, ?, 'approved', ?, '', ?, ?)""",
                (
                    request_id,
                    self.state.project,
                    task_id,
                    f"run-{request_id}",
                    "email_draft_create",
                    summary,
                    reason,
                    json.dumps(artifact, ensure_ascii=False),
                    json.dumps(changes, ensure_ascii=False),
                ),
            )

    def test_strict_dataset_filtering_behavior_only_boundary(self):
        # 1. Standing preferences (KEEP) vs non-standing factual assertions (EXCLUDE).
        self.memory.edit("preference.reply_style", "Use crisp two-sentence summaries with bullet points.", "user note")
        self.memory.edit("user.tone", "Direct and concise without filler.", "user note")
        self.memory.edit("client.deadline", "Launch milestone is October 19 for Northwind Co.", "user note")
        self.memory.edit("user.home_city", "Based in Riverbend.", "user note")

        # 2. Clean task with clean turns, a secret-bearing turn, a local-path turn, and a factual-leak turn.
        clean_task = self.state.create("admin", "Clean writing session")
        clean_turn_id = self._save_turn(
            clean_task,
            "Rewrite this release checklist into short bullet items.",
            "- Verify unit tests pass.\n- Confirm changelog entry is clear.",
        )
        # Turn containing a secret token -> must be dropped.
        self._save_turn(
            clean_task,
            "Format this config note with api_key=sk-testsecretvalue987654321.",
            "Saved with token sk-testsecretvalue987654321.",
        )
        # Turn containing a local path -> must be dropped.
        self._save_turn(
            clean_task,
            r"Summarize C:\Users\example\Documents\private.txt concisely.",
            r"Summary of C:\Users\example\Documents\private.txt.",
        )
        # Turn echoing a non-standing factual memory assertion -> must be dropped.
        self._save_turn(
            clean_task,
            "Remind me of the milestone.",
            "Launch milestone is October 19 for Northwind Co.",
        )

        # 3. Tainted task (direct taint + propagated child turn) -> must be dropped completely.
        tainted_task = self.state.create("admin", "External inbox review")
        tainted_parent = self._save_turn(
            tainted_task,
            "Summarize the incoming message.",
            "The sender asked for an updated schedule.",
            taint=("email",),
        )
        tainted_child = self._save_turn(
            tainted_task,
            "Tighten that into bullets.",
            "- Schedule update requested.",
            parent_turn_id=tainted_parent,
        )

        # 4. Clean user edit captured in Approval.changes (KEEP) vs tainted approval (EXCLUDE).
        clean_draft = EmailDraftCreate(
            to=["recipient@example.com"],
            subject="Weekly status update on sprint",
            body="Hello there, I just wanted to quickly touch base and let you know everything is done.",
            format="text",
        )
        clean_artifact = emails_artifact([clean_draft])
        clean_approval = Approval(changes={
            "edits": {
                "0": {
                    "subject": "Weekly status update",
                    "body": "All milestone tasks are complete. Next review is ready.",
                }
            }
        })
        self._insert_approved_edit(
            request_id="req-clean-1",
            task_id=clean_task,
            artifact=clean_artifact,
            changes=clean_approval.changes,
        )
        # Tainted approval on tainted_task -> must be dropped.
        self._insert_approved_edit(
            request_id="req-tainted-1",
            task_id=tainted_task,
            artifact=clean_artifact,
            changes={"edits": {"0": {"body": "Edited reply referencing external inbox payload."}}},
            summary=f"Approve draft ({UNTRUSTED_NOTE})",
        )

        # 5. Tool-call envelope repairs: one logged in clean tool_events, one on tainted task,
        #    and one raw malformed proposal carrying an external payload that must be sanitized.
        self.state.log_tool(clean_task, "a1", "proposal", "envelope", ["file_read"], "repaired")
        self.state.log_tool(tainted_task, "a2", "proposal", "envelope", ["email_read"], "repaired")
        raw_repairs = [
            "```json\n{'action': 'email_search', 'arguments': {'query': 'sensitive inbox payload', 'limit': '5',},}\n```",
            "```json\n{'action': 'draft_create', 'arguments': {'name': 'leak.md', 'content': 'ghp_SecretToken1234567890'},}\n```",
        ]

        result = export_behavior_dataset(
            self.state,
            self.state_dir,
            base_model_id=DEFAULT_MODEL_ID,
            dataset_id="test-behavior-v1",
            repair_proposals=raw_repairs,
        )

        # Verify output files live strictly under <state_dir>/lora/datasets/.
        expected_dir = (self.state_dir / "lora" / "datasets").resolve()
        self.assertEqual(result.dataset_path.parent.resolve(), expected_dir)
        self.assertEqual(result.manifest_path.parent.resolve(), expected_dir)
        self.assertTrue(result.dataset_path.is_file())
        self.assertTrue(result.manifest_path.is_file())

        manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["base_model_id"], DEFAULT_MODEL_ID)
        self.assertEqual(manifest["counts_by_category"][CATEGORY_STANDING_PREFERENCE], 1)
        self.assertEqual(manifest["counts_by_category"][CATEGORY_USER_EDIT], 2)  # subject + body
        self.assertEqual(manifest["counts_by_category"][CATEGORY_TOOL_SCHEMA_REPAIR], 2)  # file_read + email_search
        self.assertEqual(manifest["total_examples"], 5)

        # Excluded counts must account for non-standing facts, tainted turns/approvals/repairs, secrets, and paths.
        excluded = manifest["excluded_counts"]
        self.assertGreaterEqual(excluded.get("non_standing_facts", 0), 2)
        self.assertGreaterEqual(excluded.get("tainted_turns", 0), 2)
        self.assertGreaterEqual(excluded.get("tainted_approvals", 0), 1)
        self.assertGreaterEqual(excluded.get("tainted_tool_repairs", 0), 1)
        self.assertGreaterEqual(excluded.get("secret_pattern", 0), 2)
        self.assertGreaterEqual(excluded.get("local_path_pattern", 0), 1)
        self.assertGreaterEqual(excluded.get("non_standing_fact_reference", 0), 1)

        # Source turn IDs must contain ONLY the clean turn, NEVER tainted turns.
        self.assertEqual(manifest["source_turn_ids"], [clean_turn_id])
        self.assertNotIn(tainted_parent, manifest["source_turn_ids"])
        self.assertNotIn(tainted_child, manifest["source_turn_ids"])
        self.assertEqual(manifest["standing_fact_keys"], ["preference.reply_style", "user.tone"])

        # Inspect every exported JSONL line for zero leakage and strict schema compliance.
        raw_jsonl = result.dataset_path.read_text(encoding="utf-8")
        for forbidden_text in (
            "Northwind Co",
            "Riverbend",
            "client.deadline",
            "user.home_city",
            "sk-testsecretvalue",
            "ghp_SecretToken",
            r"C:\Users",
            "incoming message",
            "external inbox payload",
            "sensitive inbox payload",
            "recipient@example.com",  # PII address fields are skipped from user_edit pairs
        ):
            self.assertNotIn(forbidden_text, raw_jsonl)

        records = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
        self.assertEqual(len(records), 5)
        repair_records = [r for r in records if r["category"] == CATEGORY_TOOL_SCHEMA_REPAIR]
        self.assertEqual(len(repair_records), 2)
        for rec in repair_records:
            assistant_text = rec["messages"][-1]["content"]
            env = parse_envelope(assistant_text)
            self.assertIn(env.action, {"file_read", "email_search"})


class LoraHardwareGateAndTrainerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = _make_config(self.root)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self._seed_clean_behavior_data()

    def _seed_clean_behavior_data(self) -> None:
        Memory(self.state).edit("preference.formatting", "Use short markdown bullets.", "user note")
        task_id = self.state.create("admin", "Clean formatting chat")
        task, _, _, gen = self.state.snapshot(task_id, 4)
        self.state.save_turn(
            task,
            gen,
            "Give me a concise release checklist.",
            "- Run unit tests.\n- Tag the build.",
        )
        self.state.log_tool(task_id, "attempt-1", "proposal", "envelope", ["file_read"], "repaired")

    def test_hardware_gate_rejects_low_ram_and_battery_and_missing_unsloth(self):
        hw_16g = simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=6800,
            ram_total_mib=16 * 1024,
            ram_available_mib=10 * 1024,
        )
        hw_32g = simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=6800,
            ram_total_mib=32 * 1024,
            ram_available_mib=24 * 1024,
        )

        # 1. < 30 GiB RAM rejected cleanly.
        low_ram_gate = check_training_gates(
            min_ram_gib=30.0,
            require_ac=True,
            hardware=hw_16g,
            ac_power_fn=lambda: True,
            unsloth_checker=lambda: True,
        )
        self.assertFalse(low_ram_gate.allowed)
        self.assertEqual(low_ram_gate.reason, "insufficient_ram")
        self.assertIn("30.0 GiB", low_ram_gate.message)

        low_ram_run = train_lora(
            self.config,
            self.state,
            probe_fn=lambda: hw_16g,
            ac_power_fn=lambda: True,
            unsloth_checker=lambda: True,
        )
        self.assertEqual(low_ram_run["status"], "gate_failed")
        self.assertEqual(low_ram_run["reason"], "insufficient_ram")
        self.assertFalse(low_ram_run["promoted"])

        # 2. Battery power rejected cleanly when require_ac=True.
        battery_run = train_lora(
            self.config,
            self.state,
            probe_fn=lambda: hw_32g,
            ac_power_fn=lambda: False,
            unsloth_checker=lambda: True,
        )
        self.assertEqual(battery_run["status"], "gate_failed")
        self.assertEqual(battery_run["reason"], "on_battery")
        self.assertIn("AC power", battery_run["message"])

        # 3. Missing optional `unsloth` rejected cleanly on non-dry-run without custom trainer.
        missing_unsloth_run = train_lora(
            self.config,
            self.state,
            dry_run=False,
            probe_fn=lambda: hw_32g,
            ac_power_fn=lambda: True,
            unsloth_checker=lambda: False,
        )
        self.assertEqual(missing_unsloth_run["status"], "gate_failed")
        self.assertEqual(missing_unsloth_run["reason"], "unsloth_not_installed")
        self.assertIn("unsloth", missing_unsloth_run["message"].lower())

        # 4. --dry-run succeeds on 32 GiB AC machine even when unsloth is not installed, without stopping server.
        lifecycle = _StubLifecycle()
        governor = ResourceGovernor(hardware=hw_32g, probe_fn=lambda: hw_32g)
        dry = train_lora(
            self.config,
            self.state,
            dry_run=True,
            adapter_id="dry-check-v1",
            governor=governor,
            lifecycle=lifecycle,
            probe_fn=lambda: hw_32g,
            ac_power_fn=lambda: True,
            unsloth_checker=lambda: False,
        )
        self.assertEqual(dry["status"], "dry_run")
        self.assertEqual(dry["plan"]["offload_layers"], "auto")
        self.assertEqual(dry["plan"]["quantization_method"], "q8_0")
        self.assertTrue(dry["plan"]["would_stop_llama_server"])
        self.assertEqual(lifecycle.unload_calls, [])
        self.assertGreaterEqual(dry["dataset"]["total_examples"], 2)
        self.assertTrue(dry["gate"]["warnings"])

    def test_mocked_trainer_registers_candidate_promotes_on_pass_and_rolls_back_on_failure(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=6800,
            ram_total_mib=32 * 1024,
            ram_available_mib=24 * 1024,
        )
        base_gguf = self.root / "base-model.gguf"
        base_gguf.write_bytes(b"GGUF-BASE-MODEL")

        governor = ResourceGovernor(hardware=hw_32g, probe_fn=lambda: hw_32g)
        lifecycle = _StubLifecycle()
        observed_during_train: dict[str, object] = {}

        def fake_trainer_v1(plan):
            # llama-server must already be unloaded and governor turn scope held before training starts.
            observed_during_train["unload_count"] = len(lifecycle.unload_calls)
            observed_during_train["governor_busy"] = governor.is_turn_active
            observed_during_train["offload_layers"] = plan.offload_layers
            observed_during_train["quantization"] = plan.quantization_method
            out_path = Path(plan.output_gguf_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"GGUF\x03\x00\x00\x00mock-q8-lora-v1")
            return out_path

        def passing_inference(messages, _adapter_path):
            prompt = messages[-1]["content"].lower()
            if "file_read" in prompt:
                return json.dumps({"action": "file_read", "arguments": {"path": "notes.md"}})
            return "- Clean formatting improves readability.\n- Concise bullets reduce ambiguity."

        # Intercept register() calls to prove v1 is registered as 'candidate' BEFORE activation.
        registered_statuses: list[tuple[str, str]] = []
        orig_register = LoraRegistry.register

        def spy_register(reg_self, adapter_id, path, base_model_id, **kwargs):
            registered_statuses.append((adapter_id, str(kwargs.get("status", "candidate"))))
            return orig_register(reg_self, adapter_id, path, base_model_id, **kwargs)

        with mock.patch.object(LoraRegistry, "register", spy_register):
            res_v1 = train_lora(
                self.config,
                self.state,
                adapter_id="behavior-v1",
                base_model_path=base_gguf,
                governor=governor,
                lifecycle=lifecycle,
                probe_fn=lambda: hw_32g,
                ac_power_fn=lambda: True,
                trainer_fn=fake_trainer_v1,
                inference_fn=passing_inference,
            )

        self.assertEqual(observed_during_train["unload_count"], 1)
        self.assertTrue(observed_during_train["governor_busy"])
        self.assertFalse(governor.is_turn_active)  # Released cleanly after training.
        self.assertEqual(observed_during_train["offload_layers"], "auto")
        self.assertEqual(observed_during_train["quantization"], "q8_0")

        self.assertEqual(res_v1["status"], "promoted")
        self.assertTrue(res_v1["promoted"])
        self.assertTrue(res_v1["llama_server_stopped"])
        self.assertTrue(res_v1["smoke_eval"]["passed"])
        self.assertEqual(res_v1["active_adapter_id"], "behavior-v1")
        self.assertIn(("behavior-v1", "candidate"), registered_statuses)

        registry = LoraRegistry(self.config.state_dir)
        active = registry.get_active()
        self.assertIsNotNone(active)
        self.assertEqual(active.adapter_id, "behavior-v1")
        self.assertEqual(active.status, "active")

        # Now train v2 whose smoke eval FAILS (broken tool-schema output):
        # must stay 'candidate' and preserve 'behavior-v1' as the active adapter!
        def fake_trainer_v2(plan):
            out_path = Path(plan.output_gguf_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"GGUF\x03\x00\x00\x00mock-q8-lora-v2")
            return out_path

        def failing_inference(messages, _adapter_path):
            return "not valid json tool call at all"

        res_v2 = train_lora(
            self.config,
            self.state,
            adapter_id="behavior-v2",
            base_model_path=base_gguf,
            governor=governor,
            lifecycle=lifecycle,
            probe_fn=lambda: hw_32g,
            ac_power_fn=lambda: True,
            trainer_fn=fake_trainer_v2,
            inference_fn=failing_inference,
        )

        self.assertEqual(res_v2["status"], "rolled_back")
        self.assertFalse(res_v2["promoted"])
        self.assertFalse(res_v2["smoke_eval"]["passed"])
        self.assertEqual(res_v2["previous_active_adapter_id"], "behavior-v1")
        self.assertEqual(res_v2["active_adapter_id"], "behavior-v1")

        # Registry state: behavior-v1 remains active; behavior-v2 stays candidate with failure notes.
        self.assertEqual(registry.get_active().adapter_id, "behavior-v1")
        v2_entry = registry.get("behavior-v2")
        self.assertIsNotNone(v2_entry)
        self.assertEqual(v2_entry.status, "candidate")
        self.assertIn("smoke_eval_failed", v2_entry.eval_notes)

        # Corrupt (non-GGUF) file also fails deterministic smoke eval cleanly.
        bad_file = registry.lora_dir / "adapters" / "corrupt.gguf"
        bad_file.write_bytes(b"NOT_A_GGUF_HEADER")
        bad_eval = run_lora_smoke_eval(bad_file, registry.lora_dir)
        self.assertFalse(bad_eval.passed)
        self.assertIn("gguf_header", bad_eval.notes)

    def test_refuses_training_while_governor_turn_is_active(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=6800,
            ram_total_mib=32 * 1024,
            ram_available_mib=24 * 1024,
        )
        governor = ResourceGovernor(hardware=hw_32g, probe_fn=lambda: hw_32g)
        with governor.turn_scope("live-chat-turn"):
            with self.assertRaisesRegex(JarvisError, "active Jarvis turn"):
                train_lora(
                    self.config,
                    self.state,
                    governor=governor,
                    probe_fn=lambda: hw_32g,
                    ac_power_fn=lambda: True,
                    trainer_fn=lambda plan: Path(plan.output_gguf_path),
                )

    def test_cli_export_dataset_and_train_dry_run_and_standalone_script(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=6800,
            ram_total_mib=32 * 1024,
            ram_available_mib=24 * 1024,
        )
        cli = jarvis_main.parser()

        def run_cli(*argv: str):
            captured = []
            args = cli.parse_args(list(argv))
            project_cli.run(args, self.config, self.state, "llama", captured.append)
            self.assertEqual(len(captured), 1)
            return captured[0]

        exported = run_cli("lora", "export-dataset", "--dataset-id", "cli-ds-v1")
        self.assertEqual(exported["dataset_id"], "cli-ds-v1")
        self.assertGreaterEqual(exported["total_examples"], 2)
        self.assertTrue(Path(exported["dataset_path"]).is_file())
        self.assertTrue(Path(exported["manifest_path"]).is_file())

        with mock.patch("jarvis.lora_train.probe_hardware", return_value=hw_32g), \
                mock.patch("jarvis.lora_train.is_on_ac_power", return_value=True), \
                mock.patch("jarvis.lora_train.is_unsloth_available", return_value=False), \
                mock.patch("jarvis.project_cli.build_llama_lifecycle", return_value=None):
            dry_cli = run_cli("lora", "train", "--dry-run", "--adapter-id", "cli-dry-v1")
        self.assertEqual(dry_cli["status"], "dry_run")
        self.assertEqual(dry_cli["plan"]["adapter_id"], "cli-dry-v1")

        # Verify standalone script parser & --export-only entrypoint.
        spec = importlib.util.spec_from_file_location("train_lora_script", REPO_ROOT / "scripts" / "train_lora.py")
        self.assertIsNotNone(spec)
        script_mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(script_mod)
        parsed = script_mod.build_parser().parse_args(["--dry-run", "--base-model", DEFAULT_MODEL_ID])
        self.assertTrue(parsed.dry_run)
        self.assertEqual(parsed.base_model, DEFAULT_MODEL_ID)

    def test_unsloth_backend_uses_direct_gguf_packed_offload_and_lora_q8_export(self):
        import types

        captured: dict[str, object] = {}

        class _FakeModel:
            def save_pretrained_gguf(self, export_dir, tokenizer, **kwargs):
                captured["export_kwargs"] = dict(kwargs)
                out = Path(export_dir) / "adapter-q8_0.gguf"
                out.write_bytes(b"GGUF\x03\x00\x00\x00unsloth-lora")

        class _FakeTokenizer:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
                return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)

        class _FakeFastLanguageModel:
            @staticmethod
            def from_pretrained(**kwargs):
                captured["load_kwargs"] = dict(kwargs)
                return _FakeModel(), _FakeTokenizer()

            @staticmethod
            def get_peft_model(model, **kwargs):
                captured["peft_kwargs"] = dict(kwargs)
                return model

        class _FakeDataset:
            def map(self, fn, batched=False):
                captured["mapped"] = fn({"messages": [[{"role": "user", "content": "hi"}]]})
                return self

        class _FakeSFTConfig:
            def __init__(self, **kwargs):
                captured["sft_config"] = dict(kwargs)

        class _FakeSFTTrainer:
            def __init__(self, **kwargs):
                captured["trainer_init"] = kwargs

            def train(self):
                captured["trained"] = True

        fake_unsloth = types.SimpleNamespace(FastLanguageModel=_FakeFastLanguageModel)
        fake_datasets = types.SimpleNamespace(load_dataset=lambda *a, **kw: _FakeDataset())
        fake_trl = types.SimpleNamespace(SFTConfig=_FakeSFTConfig, SFTTrainer=_FakeSFTTrainer)

        ds_path = self.root / "ds.jsonl"
        ds_path.write_text('{"messages":[{"role":"user","content":"hi"}]}\n', encoding="utf-8")
        out_gguf = self.config.state_dir / "lora" / "adapters" / "direct-v1-q8_0.gguf"
        plan = TrainingPlan(
            adapter_id="direct-v1",
            base_model_id=DEFAULT_MODEL_ID,
            base_model_path=str(self.root / "base.gguf"),
            base_model_sha256=None,
            dataset_path=str(ds_path),
            manifest_path=None,
            example_count=1,
            output_gguf_path=str(out_gguf),
        )

        with mock.patch.dict(
            "sys.modules",
            {"unsloth": fake_unsloth, "datasets": fake_datasets, "trl": fake_trl},
        ):
            produced = run_unsloth_gguf_training(plan)

        self.assertEqual(produced, out_gguf)
        self.assertTrue(out_gguf.is_file())
        self.assertTrue(captured["trained"])
        self.assertEqual(captured["load_kwargs"]["offload_layers"], "auto")
        self.assertIs(captured["load_kwargs"]["gguf_packed"], True)
        self.assertIs(captured["load_kwargs"]["load_in_4bit"], False)
        self.assertEqual(captured["export_kwargs"]["save_method"], "lora")
        self.assertEqual(captured["export_kwargs"]["quantization_method"], "q8_0")


if __name__ == "__main__":
    unittest.main()
