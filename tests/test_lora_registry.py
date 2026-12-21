"""Tests for versioned LoRA GGUF adapter registry, safe llama-server argv wiring, and CLI controls."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from jarvis import __main__ as jarvis_main
from jarvis import model_switcher, project_cli
from jarvis.config import Config, Endpoint, JarvisError, Mode
from jarvis.hardware_probe import simulate_hardware
from jarvis.lora_registry import (
    LoraRegistry,
    compute_file_sha256,
    resolve_contained_adapter_path,
)
from jarvis.model_registry import (
    DEFAULT_MODEL_ID,
    MODEL_ID_QWEN_9B,
    ModelRegistry,
    build_default_model_profiles,
)
from jarvis.model_switcher import ModelSwitcher, SubprocessLlamaLifecycle
from jarvis.server_key import ServerKey


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeProc:
    stdout = None
    returncode = None

    def __init__(self, *args, **kwargs):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


class LoraRegistryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "state"
        self.registry = LoraRegistry(self.state_dir)
        self.lora_dir = self.registry.lora_dir
        self.lora_dir.mkdir(parents=True, exist_ok=True)

    def _write_adapter(self, rel_path: str, payload: bytes = b"GGUF-LORA") -> Path:
        target = self.lora_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return target

    def test_import_boundary_has_no_pyside6(self):
        forbidden = {"PySide6", "PyQt5", "PyQt6", "qasync"}
        for name in ("lora_registry.py", "model_registry.py", "model_switcher.py", "config.py", "project_cli.py"):
            path = REPO_ROOT / "jarvis" / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden, name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, name)

    def test_llama_server_args_emits_lora_and_lora_scaled(self):
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        profile = next(p for p in build_default_model_profiles(hw) if p.id == DEFAULT_MODEL_ID)
        server = self.root / "llama-server.exe"
        adapter_file = self._write_adapter("v1-q8_0.gguf")

        base_cmd = profile.llama_server_args(server)
        self.assertNotIn("--lora", base_cmd)
        self.assertNotIn("--lora-scaled", base_cmd)

        unscaled_cmd = profile.llama_server_args(server, lora_path=adapter_file, lora_scale=1.0)
        idx = unscaled_cmd.index("--lora")
        self.assertEqual(unscaled_cmd[idx + 1], str(adapter_file))
        self.assertNotIn("--lora-scaled", unscaled_cmd)

        scaled_cmd = profile.llama_server_args(server, lora_path=adapter_file, lora_scale=0.65)
        s_idx = scaled_cmd.index("--lora-scaled")
        self.assertEqual(scaled_cmd[s_idx + 1], str(adapter_file))
        self.assertEqual(scaled_cmd[s_idx + 2], "0.65")
        self.assertNotIn("--lora", scaled_cmd)

        for bad_scale in (0.0, -0.25, 2.01, float("nan"), float("inf"), True):
            with self.assertRaises(JarvisError):
                profile.llama_server_args(server, lora_path=adapter_file, lora_scale=bad_scale)  # type: ignore[arg-type]

    def test_path_containment_rejects_traversal_and_external_paths(self):
        outside = self.root / "outside.gguf"
        outside.write_bytes(b"GGUF-OUTSIDE")

        for bad_path in (
            "../outside.gguf",
            "sub/../../outside.gguf",
            str(outside),
            "not-a-gguf.bin",
            "",
            "C:relative-drive.gguf",
        ):
            with self.assertRaises(JarvisError, msg=f"Expected rejection for {bad_path!r}"):
                resolve_contained_adapter_path(self.lora_dir, bad_path)
            with self.assertRaises(JarvisError, msg=f"Expected register rejection for {bad_path!r}"):
                self.registry.register("bad-adapter", bad_path, DEFAULT_MODEL_ID)

        # Valid nested relative path and absolute path inside <state_dir>/lora/ are accepted.
        nested = self._write_adapter("qwen/run-01-q8_0.gguf")
        entry = self.registry.register("qwen-v1", nested, MODEL_ID_QWEN_9B, eval_notes="held-out pass")
        self.assertEqual(entry.path, "qwen/run-01-q8_0.gguf")
        self.assertEqual(self.registry.resolve_adapter_path(entry), nested.resolve())

    def test_scale_validation_and_missing_file_rejected_on_activate(self):
        self._write_adapter("v1-q8_0.gguf")
        for bad_scale in (0.0, -1.0, 2.1, True, float("inf")):
            with self.assertRaises(JarvisError):
                self.registry.register("bad-scale", "v1-q8_0.gguf", DEFAULT_MODEL_ID, scale=bad_scale)  # type: ignore[arg-type]

        # Registering a candidate before file exists is allowed; activating while missing is rejected.
        self.registry.register("missing-file", "does-not-exist.gguf", DEFAULT_MODEL_ID)
        with self.assertRaisesRegex(JarvisError, "missing"):
            self.registry.activate("missing-file")

    def test_activate_disable_and_rollback_lifecycle(self):
        self._write_adapter("v1-q8_0.gguf")
        self._write_adapter("v2-q8_0.gguf")
        self._write_adapter("v3-q8_0.gguf")

        a1 = self.registry.register("adapter-v1", "v1-q8_0.gguf", DEFAULT_MODEL_ID, scale=1.0, eval_notes="v1 ok")
        a2 = self.registry.register("adapter-v2", "v2-q8_0.gguf", DEFAULT_MODEL_ID, scale=0.8, eval_notes="v2 ok")
        self.registry.register("adapter-v3", "v3-q8_0.gguf", DEFAULT_MODEL_ID, scale=1.2)
        self.assertEqual(a1.status, "candidate")
        self.assertEqual(a2.status, "candidate")
        self.assertIsNone(self.registry.get_active())

        # Activate v1 -> v2 -> v3.
        self.assertEqual(self.registry.activate("adapter-v1").status, "active")
        self.assertEqual(self.registry.activate("adapter-v2").status, "active")
        self.assertEqual(self.registry.get("adapter-v1").status, "candidate")
        self.assertEqual(self.registry.activate("adapter-v3").status, "active")

        # Delete v2's file before rolling back: rollback must skip v2 and restore v1.
        (self.lora_dir / "v2-q8_0.gguf").unlink()
        rb1 = self.registry.rollback()
        self.assertEqual(rb1["status"], "rolled_back")
        self.assertEqual(rb1["rolled_back_adapter_id"], "adapter-v3")
        self.assertEqual(rb1["active_adapter_id"], "adapter-v1")
        self.assertEqual(self.registry.get("adapter-v3").status, "rolled_back")
        self.assertEqual(self.registry.get("adapter-v1").status, "active")

        # Rolling back with no remaining previous adapter disables LoRA.
        rb2 = self.registry.rollback()
        self.assertEqual(rb2["status"], "disabled")
        self.assertEqual(rb2["rolled_back_adapter_id"], "adapter-v1")
        self.assertIsNone(rb2["active_adapter_id"])
        self.assertEqual(self.registry.get("adapter-v1").status, "rolled_back")
        self.assertIsNone(self.registry.get_active())

        # Re-activate v1, then disable.
        self.registry.activate("adapter-v1", scale=0.75)
        self.assertEqual(self.registry.get_active().scale, 0.75)
        disabled = self.registry.disable()
        self.assertEqual(disabled["status"], "disabled")
        self.assertEqual(disabled["previous_adapter_id"], "adapter-v1")
        self.assertIsNone(self.registry.get_active())
        self.assertEqual(self.registry.get("adapter-v1").status, "candidate")


class SubprocessLlamaLifecycleLoraTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state_dir = self.root / "state"
        self.gguf = self.root / "base-model.gguf"
        self.gguf.write_bytes(b"BASE-GGUF-BYTES")
        self.gguf_sha256 = hashlib.sha256(b"BASE-GGUF-BYTES").hexdigest()

        self.hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        profiles = {p.id: p for p in build_default_model_profiles(self.hw)}
        self.profile = profiles[DEFAULT_MODEL_ID]
        self.other_profile = profiles[MODEL_ID_QWEN_9B]
        self.server_path = self.root / "llama-server.exe"

        self.registry = LoraRegistry(self.state_dir)
        self.lora_dir = self.registry.lora_dir
        self.lora_dir.mkdir(parents=True, exist_ok=True)

        patcher = mock.patch.object(model_switcher, "resolve_model_paths", return_value=(self.gguf, None))
        patcher.start()
        self.addCleanup(patcher.stop)
        assign = mock.patch.object(model_switcher._KillOnCloseJob, "assign", return_value=True)
        assign.start()
        self.addCleanup(assign.stop)

    def _make_lifecycle(self, lora_config=None) -> SubprocessLlamaLifecycle:
        return SubprocessLlamaLifecycle(
            self.server_path,
            server_key=ServerKey(self.state_dir, 8080),
            port=8080,
            health_check=None,
            startup_timeout_s=2.0,
            shutdown_timeout_s=0.2,
            lora_config=lora_config,
            state_dir=self.state_dir,
        )

    def _launch(self, lifecycle: SubprocessLlamaLifecycle, profile=None) -> list[str]:
        launched: list[list[str]] = []

        def fake_popen(cmd, **kwargs):
            launched.append(list(cmd))
            return _FakeProc()

        with mock.patch.object(lifecycle, "_wait_until_port_free", return_value=True), \
                mock.patch.object(model_switcher.subprocess, "Popen", side_effect=fake_popen):
            lifecycle.load_model(profile or self.profile, hardware=self.hw)
        self.assertEqual(len(launched), 1)
        return launched[0]

    def test_enabled_matching_adapter_appends_lora_and_lora_scaled(self):
        adapter_v1 = self.lora_dir / "v1-q8_0.gguf"
        adapter_v1.write_bytes(b"LORA-V1")
        self.registry.register(
            "v1",
            "v1-q8_0.gguf",
            self.profile.id,
            base_model_sha256=self.gguf_sha256,
            scale=1.0,
        )
        self.registry.activate("v1")

        # Disabled by default -> no --lora flag.
        lc_disabled = self._make_lifecycle({"enabled": False, "active_adapter": "", "default_scale": 1.0})
        cmd_disabled = self._launch(lc_disabled)
        self.assertNotIn("--lora", cmd_disabled)
        self.assertNotIn("--lora-scaled", cmd_disabled)
        self.assertIsNone(lc_disabled.last_lora_adapter)

        # Enabled + matching base model + matching sha256 + scale 1.0 -> --lora <path>.
        lc_enabled = self._make_lifecycle({"enabled": True, "active_adapter": "", "default_scale": 1.0})
        cmd_v1 = self._launch(lc_enabled)
        idx = cmd_v1.index("--lora")
        self.assertEqual(Path(cmd_v1[idx + 1]), adapter_v1.resolve())
        self.assertNotIn("--lora-scaled", cmd_v1)
        self.assertEqual(lc_enabled.last_lora_adapter, "v1")

        # Non-unit scale -> --lora-scaled <path> <scale>.
        self.registry.activate("v1", scale=0.7)
        cmd_scaled = self._launch(lc_enabled)
        s_idx = cmd_scaled.index("--lora-scaled")
        self.assertEqual(Path(cmd_scaled[s_idx + 1]), adapter_v1.resolve())
        self.assertEqual(cmd_scaled[s_idx + 2], "0.7")
        self.assertNotIn("--lora", cmd_scaled)

    def test_base_model_mismatch_logs_warning_and_launches_without_lora(self):
        adapter_file = self.lora_dir / "qwen-q8_0.gguf"
        adapter_file.write_bytes(b"LORA-QWEN")
        self.registry.register("qwen-v1", "qwen-q8_0.gguf", self.other_profile.id, scale=1.0)
        self.registry.activate("qwen-v1")

        lifecycle = self._make_lifecycle({"enabled": True, "active_adapter": "", "default_scale": 1.0})
        with self.assertLogs("jarvis.lora_registry", level="WARNING") as logs:
            cmd = self._launch(lifecycle, profile=self.profile)
        self.assertNotIn("--lora", cmd)
        self.assertNotIn("--lora-scaled", cmd)
        self.assertIsNone(lifecycle.last_lora_adapter)
        self.assertTrue(any("targets base model" in msg for msg in logs.output))

    def test_base_model_sha256_mismatch_logs_warning_and_launches_without_lora(self):
        adapter_file = self.lora_dir / "v1-q8_0.gguf"
        adapter_file.write_bytes(b"LORA-V1")
        wrong_sha = "0" * 64
        self.registry.register("v1-wrong-sha", "v1-q8_0.gguf", self.profile.id, base_model_sha256=wrong_sha)
        self.registry.activate("v1-wrong-sha")

        lifecycle = self._make_lifecycle({"enabled": True, "active_adapter": "", "default_scale": 1.0})
        with self.assertLogs("jarvis.lora_registry", level="WARNING") as logs:
            cmd = self._launch(lifecycle, profile=self.profile)
        self.assertNotIn("--lora", cmd)
        self.assertNotIn("--lora-scaled", cmd)
        self.assertTrue(any("SHA-256 mismatch" in msg for msg in logs.output))

    def test_missing_adapter_file_logs_warning_and_launches_without_lora(self):
        adapter_file = self.lora_dir / "vanished-q8_0.gguf"
        adapter_file.write_bytes(b"LORA-VANISH")
        self.registry.register("vanished", "vanished-q8_0.gguf", self.profile.id)
        self.registry.activate("vanished")
        adapter_file.unlink()

        lifecycle = self._make_lifecycle({"enabled": True, "active_adapter": "", "default_scale": 1.0})
        with self.assertLogs("jarvis.lora_registry", level="WARNING") as logs:
            cmd = self._launch(lifecycle, profile=self.profile)
        self.assertNotIn("--lora", cmd)
        self.assertNotIn("--lora-scaled", cmd)
        self.assertTrue(any("missing" in msg for msg in logs.output))

    def test_tampered_manifest_traversal_logs_warning_and_launches_without_lora(self):
        outside = self.root / "escape.gguf"
        outside.write_bytes(b"ESCAPE")
        self.registry.manifest_path.write_text(
            json.dumps({
                "version": 1,
                "active_adapter_id": "tampered",
                "history": [],
                "adapters": [{
                    "adapter_id": "tampered",
                    "path": "../escape.gguf",
                    "base_model_id": self.profile.id,
                    "base_model_sha256": None,
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "status": "active",
                    "scale": 1.0,
                    "eval_notes": "",
                }],
            }),
            encoding="utf-8",
        )

        lifecycle = self._make_lifecycle({"enabled": True, "active_adapter": "", "default_scale": 1.0})
        with self.assertLogs("jarvis.lora_registry", level="WARNING") as logs:
            cmd = self._launch(lifecycle, profile=self.profile)
        self.assertNotIn("--lora", cmd)
        self.assertNotIn("--lora-scaled", cmd)
        self.assertTrue(any("escapes" in msg for msg in logs.output))

    def test_model_switcher_wires_config_lora_into_lifecycle(self):
        adapter_file = self.lora_dir / "wired-q8_0.gguf"
        adapter_file.write_bytes(b"LORA-WIRED")
        self.registry.register("wired", "wired-q8_0.gguf", self.profile.id, scale=1.25)
        self.registry.activate("wired")

        config = Config(
            state_dir=self.state_dir,
            fixtures_dir=self.root / "fixtures",
            backend="llama",
            project="demo",
            context=8192,
            timeout_seconds=30.0,
            max_history_pairs=4,
            max_prompt_bytes=12000,
            endpoints={"llama": Endpoint("http://127.0.0.1:8080", self.profile.id)},
            modes={"fast": Mode(256, 0.7, 0.8, 20), "thinking": Mode(1024, 1.0, 0.95, 20)},
            hardware={},
            lora={"enabled": True, "active_adapter": "", "default_scale": 1.0},
        )
        # Construct lifecycle without explicit lora_config (same as model_server.build_llama_lifecycle).
        lifecycle = SubprocessLlamaLifecycle(
            self.server_path,
            server_key=ServerKey(self.state_dir, 8080),
            port=8080,
            health_check=None,
        )
        model_reg = ModelRegistry(
            storage_path=self.state_dir / "models.json",
            hardware=self.hw,
            auto_discover_local=False,
        )
        ModelSwitcher(model_reg, config=config, lifecycle=lifecycle, probe_fn=lambda: self.hw)

        cmd = self._launch(lifecycle, profile=self.profile)
        idx = cmd.index("--lora-scaled")
        self.assertEqual(Path(cmd[idx + 1]), adapter_file.resolve())
        self.assertEqual(cmd[idx + 2], "1.25")
        self.assertEqual(compute_file_sha256(self.gguf), self.gguf_sha256)

    def test_config_active_adapter_override_and_unknown_fallback(self):
        adapter_file = self.lora_dir / "pinned-q8_0.gguf"
        adapter_file.write_bytes(b"LORA-PINNED")
        self.registry.register("pinned", "pinned-q8_0.gguf", self.profile.id, scale=1.0)

        # Even while status is 'candidate', explicit [lora] active_adapter selects it when enabled.
        lc_pinned = self._make_lifecycle({"enabled": True, "active_adapter": "pinned", "default_scale": 1.0})
        cmd = self._launch(lc_pinned)
        idx = cmd.index("--lora")
        self.assertEqual(Path(cmd[idx + 1]), adapter_file.resolve())

        # Unknown active_adapter logs a warning and launches without --lora.
        lc_unknown = self._make_lifecycle({"enabled": True, "active_adapter": "no-such-adapter", "default_scale": 1.0})
        with self.assertLogs("jarvis.lora_registry", level="WARNING") as logs:
            cmd_unknown = self._launch(lc_unknown)
        self.assertNotIn("--lora", cmd_unknown)
        self.assertNotIn("--lora-scaled", cmd_unknown)
        self.assertTrue(any("not registered" in msg for msg in logs.output))


class LoraConfigAndCliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_jarvis_toml_loads_default_lora_section(self):
        config = Config.load(REPO_ROOT / "jarvis.toml")
        self.assertEqual(config.lora.get("enabled"), False)
        self.assertEqual(config.lora.get("active_adapter"), "")
        self.assertEqual(config.lora.get("default_scale"), 1.0)

    def test_config_rejects_invalid_lora_settings(self):
        base_toml = (REPO_ROOT / "jarvis.toml").read_text(encoding="utf-8")
        # Strip default [lora] block to replace it with invalid variants.
        prefix = base_toml.split("[lora]")[0]

        for bad_block in (
            "[lora]\nenabled = \"yes\"\n",
            "[lora]\nactive_adapter = 123\n",
            "[lora]\ndefault_scale = 0.0\n",
            "[lora]\ndefault_scale = 2.5\n",
            "[lora]\nunknown_key = true\n",
        ):
            cfg_path = self.root / "bad_jarvis.toml"
            cfg_path.write_text(prefix + bad_block, encoding="utf-8")
            with self.assertRaises(JarvisError, msg=f"Expected Config.load error for:\n{bad_block}"):
                Config.load(cfg_path)

    def test_cli_lora_list_activate_disable_rollback(self):
        state_dir = self.root / "state"
        config = Config(
            state_dir=state_dir,
            fixtures_dir=self.root / "fixtures",
            backend="llama",
            project="demo",
            context=8192,
            timeout_seconds=30.0,
            max_history_pairs=4,
            max_prompt_bytes=12000,
            endpoints={"llama": Endpoint("http://127.0.0.1:8080", DEFAULT_MODEL_ID)},
            modes={"fast": Mode(256, 0.7, 0.8, 20), "thinking": Mode(1024, 1.0, 0.95, 20)},
            hardware={},
            lora={"enabled": True, "active_adapter": "", "default_scale": 1.0},
        )
        reg = LoraRegistry(state_dir)
        reg.lora_dir.mkdir(parents=True, exist_ok=True)
        (reg.lora_dir / "v1.gguf").write_bytes(b"V1")
        (reg.lora_dir / "v2.gguf").write_bytes(b"V2")
        reg.register("v1", "v1.gguf", DEFAULT_MODEL_ID, scale=1.0)
        reg.register("v2", "v2.gguf", DEFAULT_MODEL_ID, scale=0.9)

        cli = jarvis_main.parser()

        def run_cli(*argv: str):
            captured = []
            args = cli.parse_args(list(argv))
            project_cli.run(args, config, None, "llama", captured.append)
            self.assertEqual(len(captured), 1)
            return captured[0]

        listed = run_cli("lora", "list")
        self.assertTrue(listed["enabled"])
        self.assertIsNone(listed["active_adapter_id"])
        self.assertEqual([a["adapter_id"] for a in listed["adapters"]], ["v1", "v2"])

        act1 = run_cli("lora", "activate", "v1")
        self.assertEqual(act1["status"], "activated")
        self.assertEqual(act1["adapter"]["adapter_id"], "v1")
        self.assertEqual(act1["adapter"]["status"], "active")

        act2 = run_cli("lora", "activate", "v2", "--scale", "0.85")
        self.assertEqual(act2["adapter"]["adapter_id"], "v2")
        self.assertEqual(act2["adapter"]["scale"], 0.85)

        rb = run_cli("lora", "rollback")
        self.assertEqual(rb["status"], "rolled_back")
        self.assertEqual(rb["rolled_back_adapter_id"], "v2")
        self.assertEqual(rb["active_adapter_id"], "v1")

        dis = run_cli("lora", "disable")
        self.assertEqual(dis["status"], "disabled")
        self.assertEqual(dis["previous_adapter_id"], "v1")
        self.assertIsNone(dis["active_adapter_id"])

        listed_after = run_cli("lora", "list")
        self.assertIsNone(listed_after["active_adapter_id"])


if __name__ == "__main__":
    unittest.main()
