"""Builds and connects the services behind the desktop window."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .bridge_api import BridgeServer, bridge_enabled
from .config import Config, JarvisError
from .core import Core
from .hardware_probe import HardwareProfile, probe_hardware
from .model_downloader import ModelDownloadManager
from .model_registry import ModelRegistry
from .model_switcher import BackendLifecycleAdapter, ModelSwitcher
from .resource_governor import ResourceGovernor
from .runtime import Runtime, make_runtime
from .sleep_cycle import SleepScheduler, sleep_enabled
from .state import State
from .turns import Turns

if TYPE_CHECKING:
    from .qt_adapter import QtRuntimeAdapter

_CACHED_INITIAL_HARDWARE: HardwareProfile | None = None


def _initial_host_hardware() -> HardwareProfile:
    global _CACHED_INITIAL_HARDWARE
    if _CACHED_INITIAL_HARDWARE is None:
        _CACHED_INITIAL_HARDWARE = probe_hardware()
    return _CACHED_INITIAL_HARDWARE


@dataclass
class ShellContext:
    """Holds the services the desktop window needs and builds them from a Config."""

    config: Config
    state: State
    adapter: QtRuntimeAdapter
    runtime: Runtime | None = None
    core: Core | None = None
    turns: Turns | None = None
    governor: ResourceGovernor | None = None
    model_registry: ModelRegistry | None = None
    model_switcher: ModelSwitcher | None = None
    model_downloader: ModelDownloadManager | None = None
    voice: Any | None = None
    sleep_scheduler: SleepScheduler | None = None
    bridge_server: BridgeServer | None = None

    def attach_voice(self, voice: Any) -> Any:
        """Bind a single shared Voice instance to ShellContext and QtRuntimeAdapter."""
        self.voice = voice
        if voice is not None:
            if self.governor is not None and getattr(voice, "governor", None) is None:
                voice.governor = self.governor
            self.adapter.attach_voice(voice)
        return voice

    def ensure_voice(self, factory: Callable[[Config, Turns], Any] | None = None) -> Any | None:
        """Lazily initialize and attach the shared Voice service without duplicating Runtime."""
        if self.voice is not None:
            if self.adapter.voice is not self.voice:
                self.adapter.attach_voice(self.voice)
            return self.voice
        if self.turns is None:
            return None
        builder = factory
        if builder is None:
            from .voice_devices import local_voice
            builder = local_voice
        try:
            voice = builder(self.config, self.turns)
        except JarvisError:
            return None
        return self.attach_voice(voice)

    @classmethod
    def create(
        cls,
        config: Config,
        *,
        runtime: Runtime | None = None,
        state: State | None = None,
        adapter: QtRuntimeAdapter | None = None,
        governor: ResourceGovernor | None = None,
        model_registry: ModelRegistry | None = None,
        model_switcher: ModelSwitcher | None = None,
        model_downloader: ModelDownloadManager | None = None,
        lifecycle: BackendLifecycleAdapter | None = None,
        voice: Any | None = None,
        auto_connect_quit: bool = True,
        create_runtime: bool = True,
    ) -> ShellContext:
        db_path = Path(config.state_dir) / "jarvis.sqlite3"
        resolved_state = state if state is not None else State(db_path, config.project)
        resolved_governor = (
            governor
            if governor is not None
            else ResourceGovernor(hardware=_initial_host_hardware())
        )
        resolved_runtime = runtime
        if resolved_runtime is None and create_runtime:
            resolved_runtime = make_runtime(config, config.backend)
        resolved_core = (
            Core(config, resolved_state, resolved_runtime, governor=resolved_governor)
            if resolved_runtime is not None
            else None
        )
        resolved_turns = (
            Turns(config, resolved_state, resolved_runtime, governor=resolved_governor)
            if resolved_runtime is not None
            else None
        )
        if adapter is None:
            # jarvis exec passes its own adapter and runs without PySide6.
            from .qt_adapter import QtRuntimeAdapter
        resolved_adapter = (
            adapter
            if adapter is not None
            else QtRuntimeAdapter(
                state=resolved_state,
                governor=resolved_governor,
                auto_connect_quit=auto_connect_quit,
            )
        )
        if adapter is not None and getattr(resolved_adapter.controller, "governor", None) is None:
            resolved_adapter.controller.governor = resolved_governor
        resolved_registry = (
            model_registry
            if model_registry is not None
            else ModelRegistry(state=resolved_state, hardware=resolved_governor.hardware)
        )
        resolved_downloader = (
            model_downloader
            if model_downloader is not None
            else ModelDownloadManager(
                on_completed=lambda mid, gguf, mm: resolved_registry.attach_downloaded_files(mid, gguf, mm),
            )
        )
        resolved_sleep_scheduler = (
            SleepScheduler(
                config,
                resolved_state,
                resolved_runtime,
                governor=resolved_governor,
            )
            if sleep_enabled(config) and resolved_runtime is not None
            else None
        )
        resolved_adapter.controller.sleep_scheduler = resolved_sleep_scheduler
        ctx = cls(
            config=config,
            state=resolved_state,
            adapter=resolved_adapter,
            runtime=resolved_runtime,
            core=resolved_core,
            turns=resolved_turns,
            governor=resolved_governor,
            model_registry=resolved_registry,
            model_switcher=model_switcher,
            model_downloader=resolved_downloader,
            voice=voice,
            sleep_scheduler=resolved_sleep_scheduler,
            bridge_server=None,
        )
        if bridge_enabled(config):
            ctx.bridge_server = BridgeServer(config, resolved_state, lambda: ctx.turns)
        if voice is not None:
            ctx.attach_voice(voice)
        if ctx.model_switcher is None:
            ctx.model_switcher = ModelSwitcher(
                resolved_registry,
                config=ctx.config,
                state=resolved_state,
                runtime=resolved_runtime,
                core=resolved_core,
                turns=resolved_turns,
                governor=resolved_governor,
                lifecycle=lifecycle,
                on_config_updated=lambda next_cfg: setattr(ctx, "config", next_cfg),
            )
        # A run that waits for a model to load would otherwise hold up closing.
        resolved_adapter.controller.on_closing = ctx.model_switcher.cancel_loads
        resolved_adapter.controller.model_switcher = ctx.model_switcher
        if config.backend == "llama":
            ctx._connect_recovery()
        return ctx

    def _connect_recovery(self) -> None:
        """Let the model switcher bring the model server back after a failed request of any kind."""
        switcher = self.model_switcher
        if self.runtime is not None and getattr(self.runtime, "on_recover", self) is None:
            self.runtime.on_recover = lambda code, _error, _attempt: switcher.recover_backend(code)
