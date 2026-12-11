"""The loaded model's context, not the Resource Governor's preset, sets the prompt budget."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from jarvis.config import Config, Endpoint, Mode
from jarvis.core import Core
from jarvis.hardware_probe import simulate_hardware
from jarvis.model_registry import ModelRegistry
from jarvis.model_switcher import ModelSwitcher, _server_context_from_props
from jarvis.resource_governor import ResourceGovernor, dynamic_prompt_bytes
from jarvis.runtime import Llama
from jarvis.state import State
from jarvis.turns import Turns


def _config(root: Path) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="context-source-test",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=10800,
        endpoints={"llama": Endpoint(url="http://127.0.0.1:9", model="test-model")},
        modes={
            "fast": Mode(max_tokens=512, temperature=0.7, top_p=0.8, top_k=20),
            "thinking": Mode(max_tokens=8192, temperature=1.0, top_p=0.95, top_k=20),
        },
        hardware={"gpu_layers": 99},
        config_dir=root,
    )


class _Lifecycle:
    def __init__(self, n_ctx: int | None = None):
        self.n_ctx = n_ctx
        self.loaded: list[int] = []

    def unload_current(self, profile) -> None:
        pass

    def load_model(self, profile, *, hardware, vision_active=False) -> None:
        self.loaded.append(profile.tuning.context_length)

    def loaded_context(self) -> int | None:
        return self.n_ctx


class LoadedContextIsSourceOfTruthTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.config = _config(root)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=7000, ram_total_mib=16384,
                                    ram_available_mib=12288)
        self.gov = ResourceGovernor(hardware=self.hw, probe_fn=lambda: self.hw)
        self.runtime = Llama(self.config.endpoints["llama"], self.config.timeout_seconds, self.config.context)
        self.core = Core(self.config, self.state, self.runtime, governor=self.gov)
        self.turns = Turns(self.config, self.state, self.runtime, governor=self.gov)
        self.registry = ModelRegistry(state=self.state, hardware=self.hw)

    def tearDown(self):
        self._tmp.cleanup()

    def _switcher(self, lifecycle):
        return ModelSwitcher(
            self.registry, config=self.config, state=self.state, runtime=self.runtime, core=self.core,
            turns=self.turns, governor=self.gov, lifecycle=lifecycle, probe_fn=lambda: self.hw,
            vram_teardown_timeout_s=0.05, vram_poll_interval_s=0.005,
        )

    def _set_context(self, ctx: int) -> None:
        active = self.registry.active_profile
        self.registry.update_tuning(active.id, replace(active.tuning, context_length=ctx))

    def _assert_budget(self, ctx: int) -> None:
        for owner in (self.turns, self.core):
            self.assertEqual(owner.config.context, ctx)
            self.assertEqual(owner.config.max_prompt_bytes, dynamic_prompt_bytes(ctx))
        self.assertEqual(self.runtime.context, ctx)

    def test_chosen_context_survives_between_turn_governor_sync(self):
        self.assertLess(self.gov.active_profile.context_size, 32768)
        self._set_context(32768)
        switcher = self._switcher(_Lifecycle())
        decision = switcher.request_switch(self.registry.active_model_id, force_reload=True, reason="test")
        self.assertEqual(decision.status, "reloaded")
        self.turns._sync_governor_between_turns()
        self.core._sync_governor_between_turns()
        self._assert_budget(32768)
        self.assertGreater(self.turns.config.modes["thinking"].max_tokens, 1024)

    def test_server_reported_context_wins_over_profile(self):
        self._set_context(32768)
        switcher = self._switcher(_Lifecycle(n_ctx=16384))
        switcher.request_switch(self.registry.active_model_id, force_reload=True, reason="test")
        self.turns._sync_governor_between_turns()
        self._assert_budget(16384)

    def test_governor_preset_larger_than_server_does_not_overflow(self):
        big = max(self.gov.validated_profiles(), key=lambda p: p.context_size)
        self.gov.select_preset(big.id)
        self.assertGreater(self.gov.active_profile.context_size, 4096)
        self._set_context(4096)
        switcher = self._switcher(_Lifecycle())
        switcher.request_switch(self.registry.active_model_id, force_reload=True, reason="test")
        self.turns._sync_governor_between_turns()
        self._assert_budget(4096)

    def test_failure_fallback_may_only_lower_context(self):
        self._set_context(32768)
        self._switcher(_Lifecycle()).request_switch(self.registry.active_model_id, force_reload=True,
                                                    reason="test")
        small = min(self.gov.validated_profiles(), key=lambda p: p.context_size)
        lowered = self.gov.config_for(self.turns.config, small, lower=True)
        self.assertEqual(lowered.context, min(small.context_size, 32768))
        big = replace(small, context_size=65536)
        kept = self.gov.config_for(self.turns.config, big, lower=True)
        self.assertEqual(kept.context, 32768)


class PropsParsingTests(unittest.TestCase):
    def test_reads_per_slot_context(self):
        self.assertEqual(_server_context_from_props({"default_generation_settings": {"n_ctx": 24576}}), 24576)

    def test_missing_or_bad_values_give_none(self):
        for props in (None, {}, {"default_generation_settings": {}}, {"default_generation_settings": {"n_ctx": 0}},
                      {"default_generation_settings": {"n_ctx": "x"}}, {"default_generation_settings": []}):
            self.assertIsNone(_server_context_from_props(props))


if __name__ == "__main__":
    unittest.main()
