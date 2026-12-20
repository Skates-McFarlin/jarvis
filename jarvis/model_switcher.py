"""Safe Multi-Model Switching Lifecycle with sequential VRAM teardown, mid-turn queuing, and OOM rollback.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Protocol
from uuid import uuid4

from .config import (
    COMPACT_HARNESS,
    VALID_HARNESS_OVERRIDES,
    Config,
    HarnessSettings,
    JarvisError,
    harness_settings_for,
)
from .context_budget import ContextBudgetAllocator, ContextBudgetPlan
from .errors import StructuredError, classify_error, classify_runtime_failure
from .hardware_probe import HardwareProfile, probe_hardware
from .model_registry import (
    MemoryFitEstimate,
    ModelCapabilities,
    ModelProfile,
    ModelRegistry,
    ModelTuningConfig,
    estimate_memory_fit,
    resolve_model_paths,
)
from .server_key import ServerKey, new_key, server_env
from .win_job import KillOnCloseJob


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# How long closing Jarvis may wait for the server to stop. Windows stops one that is still there when Jarvis exits.
CLOSING_WAIT_S = 2.0
# How long closing Jarvis may wait for a canceled load to end.
CANCELED_LOAD_WAIT_S = 5.0


class MemoryFitExceeded(JarvisError):
    """The load was not started because its estimated memory use exceeds what is free."""


class LoadCanceled(JarvisError):
    """Jarvis is closing, so no model is loaded any more."""

    def __init__(self) -> None:
        super().__init__("Jarvis is closing, so the model was not loaded.")


# Kept under its old name for callers and tests that import it from here.
_KillOnCloseJob = KillOnCloseJob


class BackendLifecycleAdapter(Protocol):
    """Protocol for tearing down and loading the local inference backend."""

    def unload_current(self, profile: ModelProfile | None) -> None: ...

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None: ...


class NoOpBackendLifecycle:
    """Default lifecycle adapter when no local server subprocess is managed directly."""

    def unload_current(self, profile: ModelProfile | None) -> None:
        return None

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None:
        return None

    def loaded_context(self) -> int | None:
        return None


def _server_context_from_props(props: Any) -> int | None:
    """Return the per-slot context llama-server reports in /props, or None."""
    if not isinstance(props, dict):
        return None
    settings = props.get("default_generation_settings")
    value = settings.get("n_ctx") if isinstance(settings, dict) else None
    try:
        n_ctx = int(value)
    except (TypeError, ValueError):
        return None
    return n_ctx if n_ctx > 0 else None


class SubprocessLlamaLifecycle:
    """Manages a local llama-server subprocess with clean process termination before relaunch."""

    def __init__(
        self,
        server_path: Path,
        *,
        server_key: ServerKey,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_dir: Path | None = None,
        health_check: Callable[[], bool] | None = None,
        startup_timeout_s: float = 120.0,
        shutdown_timeout_s: float = 8.0,
    ) -> None:
        self.server_path = Path(server_path)
        self._server_key = server_key
        self._launch_key: str | None = None  # The key of the server this process started.
        self.host = host
        self.port = int(port)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.health_check = health_check
        self.startup_timeout_s = float(startup_timeout_s)
        self.shutdown_timeout_s = float(shutdown_timeout_s)
        self._process: subprocess.Popen | None = None
        self._recent_output: deque[str] = deque(maxlen=120)
        self.last_command: list[str] = []
        self._job: _KillOnCloseJob | None = None
        self._closing = threading.Event()

    def cancel_loads(self) -> None:
        """End a load in progress and refuse later ones, because Jarvis is closing. Safe from any thread."""
        self._closing.set()

    def _read_props(self) -> dict[str, Any] | None:
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
            key = self._launch_key or self._server_key.read()
            conn.request("GET", "/props", headers={"Authorization": f"Bearer {key}"} if key else {})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            props = json.loads(body.decode("utf-8"))
            return props if isinstance(props, dict) else None
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            if conn is not None:
                conn.close()

    def _server_answers(self) -> bool:
        """True while any HTTP server answers on the port, including one still loading (503)."""
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=1.0)
            conn.request("GET", "/health")
            conn.getresponse().read()
            return True
        except OSError:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def _wait_until_port_free(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._closing.is_set() and self._server_answers():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True

    def served_model_alias(self) -> str | None:
        """The model alias the server on the port reports in /props, or None."""
        props = self._read_props()
        alias = props.get("model_alias") if props is not None else None
        return alias if isinstance(alias, str) and alias else None

    def loaded_context(self) -> int | None:
        """Read the context the running server was started with from its /props endpoint."""
        return _server_context_from_props(self._read_props())

    def unload_current(self, profile: ModelProfile | None) -> None:
        proc = self._process
        self._process = None
        key, self._launch_key = self._launch_key, None
        if key is not None:
            self._server_key.clear(key)
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            closing = self._closing.is_set()
            try:
                proc.wait(timeout=min(CLOSING_WAIT_S, self.shutdown_timeout_s) if closing else self.shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                if not closing:
                    proc.wait(timeout=5.0)
        # The process can be gone before the socket is released. Wait so the next load starts on a
        # free port; load_model refuses to start while anything still answers there.
        self._wait_until_port_free(self.shutdown_timeout_s)

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None:
        resolved_gguf, resolved_mmproj = resolve_model_paths(profile, model_dir=self.model_dir)
        if resolved_gguf is None or not resolved_gguf.is_file():
            raise JarvisError(
                f"{profile.name} is not downloaded yet. Download it from the model picker first."
            )
        effective_profile = replace(
            profile,
            gguf_path=str(resolved_gguf),
            mmproj_path=str(resolved_mmproj) if resolved_mmproj is not None else profile.mmproj_path,
        )
        cmd = effective_profile.llama_server_args(
            self.server_path,
            host=self.host,
            port=self.port,
            alias=effective_profile.id,
            backend=hardware.preferred_backend,
            vision_active=vision_active,
            model_dir=self.model_dir,
        )
        self.last_command = list(cmd)
        if not self._wait_until_port_free(self.shutdown_timeout_s):
            raise JarvisError(
                f"Another server is already running on {self.host}:{self.port}, so Jarvis cannot "
                f"start {profile.name}. Close the other server (or the Jarvis copy that started it) "
                "and try again."
            )
        if self._closing.is_set():
            raise LoadCanceled()
        key = new_key()
        proc = subprocess.Popen(
            cmd,
            env=server_env(key),
            cwd=self.server_path.parent if self.server_path.parent.is_dir() else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=NO_WINDOW,
        )
        if self._job is None:
            self._job = _KillOnCloseJob()
        if not self._job.assign(proc):
            # The next load makes a new job.
            self._job.close()
            self._job = None
            # Windows also refuses a process that has already exited. The health check below reports that one.
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                raise JarvisError(
                    f"Windows could not tie llama-server to Jarvis, so {profile.name} was not loaded. "
                    "The server could have kept running after Jarvis closed. Try again."
                )
        self._process = proc
        self._launch_key = key
        recent_output: deque[str] = deque(maxlen=120)
        self._recent_output = recent_output

        def _drain_stdout() -> None:
            stream = proc.stdout
            if stream is None:
                return
            try:
                for raw_line in stream:
                    recent_output.append(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        drain_thread = threading.Thread(
            target=_drain_stdout,
            name="jarvis-llama-stdout-drain",
            daemon=True,
        )
        drain_thread.start()
        if self.health_check is not None:
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                if self._closing.is_set():
                    self.unload_current(profile)
                    raise LoadCanceled()
                if proc.poll() is not None:
                    self._launch_key = None
                    drain_thread.join(timeout=0.5)
                    out = "\n".join(recent_output)[-1000:]
                    raise JarvisError(f"llama-server exited during model load (code {proc.returncode}): {out}")
                if self.health_check():
                    self._verify_serving(profile)
                    break
                time.sleep(0.2)
            else:
                self.unload_current(profile)
                raise JarvisError(f"llama-server timed out loading {profile.name}.")
        # Shared only once this server holds the port, so a launch that lost a race cannot replace the winner's key.
        try:
            self._server_key.publish(key)
        except JarvisError:
            self.unload_current(profile)
            raise

    def _verify_serving(self, profile: ModelProfile) -> None:
        """Check that the server answering on the port is the one serving profile, not another."""
        props = self._read_props()
        alias = props.get("model_alias") if props is not None else None
        if alias == profile.id:
            return
        self.unload_current(profile)
        found = f"'{alias}'" if isinstance(alias, str) and alias else "an unknown model"
        raise JarvisError(
            f"The server on {self.host}:{self.port} is serving {found}, not {profile.name}. "
            "Another server may be using the port."
        )


@dataclass(frozen=True)
class SwitchDecision:
    """Result of a model switch or reload request."""

    # "refused": the target was estimated too large for the hardware and the running model was kept.
    status: str  # "switched" | "reloaded" | "queued" | "unchanged" | "refused" | "rolled_back" | "failed"
    previous_model_id: str | None
    active_model_id: str
    target_model_id: str
    reason: str
    lifecycle_steps: tuple[str, ...] = ()
    vram_after_teardown_mib: int | None = None
    budget_plan: ContextBudgetPlan | None = None
    capabilities: ModelCapabilities | None = None
    error: StructuredError | None = None
    timestamp_utc: str = ""
    # False when the switch ended with no model server running: the load and its rollback both failed.
    model_loaded: bool = True
    harness_tier: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "previous_model_id": self.previous_model_id,
            "active_model_id": self.active_model_id,
            "target_model_id": self.target_model_id,
            "reason": self.reason,
            "lifecycle_steps": list(self.lifecycle_steps),
            "vram_after_teardown_mib": self.vram_after_teardown_mib,
            "budget_plan": self.budget_plan.as_dict() if self.budget_plan else None,
            "capabilities": self.capabilities.to_dict() if self.capabilities else None,
            "error": self.error.as_dict() if self.error else None,
            "timestamp_utc": self.timestamp_utc,
            "model_loaded": self.model_loaded,
            "harness_tier": self.harness_tier,
        }


# A context smaller than this leaves too little room for a prompt and its answer.
MIN_RECOVERY_CONTEXT = 4096


def _lighter_profile(profile: ModelProfile, failure_code: str) -> ModelProfile | None:
    """The same model with settings that need less of what ran out, or None if there are none."""
    tuning = profile.tuning
    if failure_code == "gpu_unavailable":
        if tuning.gpu_layers == 0:
            return None
        placement = "cpu" if tuning.mmproj_placement == "gpu" else tuning.mmproj_placement
        return replace(profile, tuning=replace(tuning, gpu_layers=0, mmproj_placement=placement))
    if failure_code in {"vram_oom", "ram_oom"} and tuning.context_length > MIN_RECOVERY_CONTEXT:
        context = max(MIN_RECOVERY_CONTEXT, tuning.context_length // 2)
        return replace(profile, tuning=replace(tuning, context_length=context))
    return None


@dataclass(frozen=True)
class _PendingSwitch:
    target_model_id: str
    force_reload: bool
    reason: str
    vision_active: bool
    previous_profile_backup: ModelProfile | None = None


class ModelSwitcher:
    """Coordinates safe multi-model switching with sequential VRAM teardown, queuing, and rollback."""

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        config: Config | None = None,
        state: Any | None = None,
        runtime: Any | None = None,
        core: Any | None = None,
        turns: Any | None = None,
        governor: Any | None = None,
        lifecycle: BackendLifecycleAdapter | None = None,
        probe_fn: Callable[[], HardwareProfile] | None = None,
        on_config_updated: Callable[[Config], None] | None = None,
        on_model_switched: Callable[[SwitchDecision, ModelProfile], None] | None = None,
        on_error_event: Callable[[StructuredError, str], None] | None = None,
        vram_teardown_timeout_s: float = 5.0,
        vram_poll_interval_s: float = 0.05,
        vram_freed_margin_mib: int = 256,
    ) -> None:
        self._lock = threading.RLock()
        self._closing = threading.Event()
        self.registry = registry
        self._config = config
        self._state = state
        self._runtime = runtime
        self._core = core
        self._turns = turns
        self._governor = governor
        self._lifecycle: BackendLifecycleAdapter = lifecycle or NoOpBackendLifecycle()
        self._probe_fn = probe_fn or (
            getattr(governor, "_probe_fn", None) if governor is not None else None
        ) or probe_hardware
        self._on_config_updated = on_config_updated
        self._on_model_switched = on_model_switched
        self._on_error_event = on_error_event
        self._vram_teardown_timeout_s = max(0.05, float(vram_teardown_timeout_s))
        self._vram_poll_interval_s = max(0.005, float(vram_poll_interval_s))
        self._vram_freed_margin_mib = max(0, int(vram_freed_margin_mib))

        self._active_turns: set[str] = set()
        self._pending: _PendingSwitch | None = None
        self._history: list[SwitchDecision] = []
        self._last_budget_plan: ContextBudgetPlan | None = None
        # Set when a load and its rollback both failed. The registry still names the rollback model,
        # which startup should load, but no server runs it, so asking for it must load it again.
        self._model_unloaded = False
        # The settings the server was last loaded with. Recovery may have lowered them below the saved ones.
        self._running_profile: ModelProfile = self.registry.active_profile
        self._active_harness: HarnessSettings = COMPACT_HARNESS

        # Register post-turn callback on ResourceGovernor if supported.
        if self._governor is not None and hasattr(self._governor, "add_turn_idle_listener"):
            self._governor.add_turn_idle_listener(self._on_governor_turn_idle)

        # Synchronize initial active profile to attached runtime services without reloading.
        self._sync_services_locked(self.registry.active_profile)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def active_profile(self) -> ModelProfile:
        return self.registry.active_profile

    @property
    def active_model_id(self) -> str:
        return self.registry.active_model_id

    @property
    def running_profile(self) -> ModelProfile:
        """The active model with the settings its server runs. Recovery may have lowered them for now."""
        return self._running_profile

    @property
    def active_harness(self) -> HarnessSettings:
        """The HarnessSettings currently applied to runtime services."""
        return self._active_harness

    def set_harness_override(self, mode: str) -> HarnessSettings:
        """Set manual harness override ('auto' | 'compact' | 'expanded') and resync services atomically."""
        normalized = str(mode or "auto").strip().lower()
        if normalized not in VALID_HARNESS_OVERRIDES:
            raise JarvisError("Harness override must be one of auto, compact, or expanded.")
        with self._lock:
            self.registry.set_harness_override(normalized)
            active = self.registry.active_profile
            if active.tuning.harness_override != "auto":
                cleared_tuning = replace(active.tuning, harness_override="auto")
                active = self.registry.update_tuning(active.id, cleared_tuning)
            if self._running_profile.id == active.id and self._running_profile.tuning.harness_override != "auto":
                self._running_profile = replace(
                    self._running_profile,
                    tuning=replace(self._running_profile.tuning, harness_override="auto"),
                )
            if self._config is not None:
                self._config = replace(self._config, harness_override=normalized)  # type: ignore[arg-type]
            self._sync_services_locked(self._running_profile)
            return self._active_harness

    # These two read without the lock: a switch holds it for the whole model load, and the window
    # reads them while it runs. Reading one attribute is atomic, so the snapshot is safe.
    @property
    def model_loaded(self) -> bool:
        """False after a failed load whose rollback also failed: no model server is running."""
        return not self._model_unloaded

    @property
    def pending_model_id(self) -> str | None:
        pending = self._pending
        return pending.target_model_id if pending is not None else None

    @property
    def closing(self) -> bool:
        """True once Jarvis started to close. No model is loaded after that."""
        return self._closing.is_set()

    @property
    def is_turn_active(self) -> bool:
        if self._active_turns:
            return True
        if self._governor is not None and getattr(self._governor, "is_turn_active", False):
            return True
        return False

    @property
    def history(self) -> tuple[SwitchDecision, ...]:
        with self._lock:
            return tuple(self._history)

    @property
    def last_budget_plan(self) -> ContextBudgetPlan | None:
        with self._lock:
            return self._last_budget_plan

    # ------------------------------------------------------------------
    # Turn tracking (never unload or swap mid-turn)
    # ------------------------------------------------------------------
    def begin_turn(self, turn_id: str | None = None) -> str:
        tid = turn_id or uuid4().hex
        with self._lock:
            self._active_turns.add(tid)
        return tid

    def end_turn(self, turn_id: str) -> SwitchDecision | None:
        with self._lock:
            self._active_turns.discard(turn_id)
        return self.apply_pending_if_idle()

    def _on_governor_turn_idle(self) -> None:
        self.apply_pending_if_idle()

    def apply_pending_if_idle(self) -> SwitchDecision | None:
        """Drain any queued model switch once all active turns have finished or been canceled."""
        with self._lock:
            if self._closing.is_set() or self.is_turn_active or self._pending is None:
                return None
            pending = self._pending
            self._pending = None
            return self._execute_switch_locked(
                pending.target_model_id,
                force_reload=pending.force_reload,
                reason=f"{pending.reason}:applied_between_turns",
                vision_active=pending.vision_active,
                previous_profile_backup=pending.previous_profile_backup,
            )

    # ------------------------------------------------------------------
    # Public switch & tuning reload API
    # ------------------------------------------------------------------
    def request_switch(
        self,
        target_model_id: str,
        *,
        force_reload: bool = False,
        reason: str = "user_switch",
        vision_active: bool = False,
        previous_profile_backup: ModelProfile | None = None,
    ) -> SwitchDecision:
        """Switch to target_model_id (or reload if force_reload=True). Queues safely if a turn is active."""
        with self._lock:
            if self._closing.is_set():
                raise LoadCanceled()
            target = self.registry.require(target_model_id)
            current = self.registry.active_profile

            if not force_reload and target.id == current.id and not self._model_unloaded:
                self._pending = None
                return SwitchDecision(
                    status="unchanged",
                    previous_model_id=current.id,
                    active_model_id=current.id,
                    target_model_id=target.id,
                    reason=reason,
                    budget_plan=self._last_budget_plan,
                    capabilities=current.effective_capabilities(),
                    timestamp_utc=self._now_utc(),
                    harness_tier=self._active_harness.tier,
                )

            if self.is_turn_active:
                self._pending = _PendingSwitch(
                    target_model_id=target.id,
                    force_reload=force_reload,
                    reason=reason,
                    vision_active=vision_active,
                    previous_profile_backup=previous_profile_backup,
                )
                decision = SwitchDecision(
                    status="queued",
                    previous_model_id=current.id,
                    active_model_id=current.id,
                    target_model_id=target.id,
                    reason=reason,
                    budget_plan=self._last_budget_plan,
                    capabilities=current.effective_capabilities(),
                    timestamp_utc=self._now_utc(),
                    harness_tier=self._active_harness.tier,
                )
                self._history.append(decision)
                return decision

            self._pending = None
            return self._execute_switch_locked(
                target.id,
                force_reload=force_reload,
                reason=reason,
                vision_active=vision_active,
                previous_profile_backup=previous_profile_backup,
            )

    def apply_tuning_and_reload(
        self,
        model_id: str,
        tuning: ModelTuningConfig,
        *,
        reason: str = "tuning_apply_reload",
        vision_active: bool = False,
    ) -> SwitchDecision:
        """Persist per-model tuning changes and reload/switch safely (rolling back tuning if reload fails)."""
        with self._lock:
            if self._closing.is_set():
                raise LoadCanceled()
            previous_backup = self.registry.require(model_id)
            self.registry.update_tuning(model_id, tuning)
            return self.request_switch(
                model_id,
                force_reload=True,
                reason=reason,
                vision_active=vision_active,
                previous_profile_backup=previous_backup,
            )

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------
    def cancel_loads(self) -> None:
        """End a load in progress and refuse later ones, because Jarvis is closing.

        This does not wait for the lock, which a load holds until the model is ready.
        """
        self._closing.set()
        cancel = getattr(self._lifecycle, "cancel_loads", None)
        if callable(cancel):
            cancel()

    def shutdown(self, timeout: float = CANCELED_LOAD_WAIT_S) -> bool:
        """Cancel a load in progress, then stop the server. Returns False if the load did not end in time.

        The server then stops when Jarvis exits, because Windows closes its job.
        """
        self.cancel_loads()
        if not self._lock.acquire(timeout=timeout):
            return False
        try:
            self._pending = None
            self._lifecycle.unload_current(self._running_profile)
            return True
        finally:
            self._lock.release()

    # ------------------------------------------------------------------
    # Sequential VRAM teardown + load + OOM rollback
    # ------------------------------------------------------------------
    def _confirm_vram_freed(
        self,
        hw_before: HardwareProfile,
        previous_profile: ModelProfile,
    ) -> tuple[HardwareProfile, int]:
        """Poll hardware probe until VRAM from previous model is confirmed released."""
        if not hw_before.has_gpu or previous_profile.tuning.gpu_layers == 0:
            hw_now = self._probe_fn()
            return hw_now, hw_now.used_vram_mib

        # Target threshold: either used VRAM dropped meaningfully below pre-teardown used VRAM,
        # or free VRAM is at least 70% of total VRAM (desktop idle headroom).
        target_free_floor = int(hw_before.total_vram_mib * 0.65)
        expected_drop = min(
            max(self._vram_freed_margin_mib, previous_profile.estimated_weights_mib // 4),
            max(0, hw_before.used_vram_mib),
        )
        max_allowed_used = max(0, hw_before.used_vram_mib - expected_drop)

        deadline = time.monotonic() + self._vram_teardown_timeout_s
        latest = self._probe_fn()
        while time.monotonic() < deadline and not self._closing.is_set():
            if not latest.has_gpu:
                return latest, 0
            if latest.used_vram_mib <= max_allowed_used or latest.free_vram_mib >= target_free_floor:
                return latest, latest.used_vram_mib
            time.sleep(self._vram_poll_interval_s)
            latest = self._probe_fn()

        return latest, latest.used_vram_mib

    def _execute_switch_locked(
        self,
        target_model_id: str,
        *,
        force_reload: bool,
        reason: str,
        vision_active: bool,
        previous_profile_backup: ModelProfile | None = None,
    ) -> SwitchDecision:
        previous_profile = self.registry.active_profile
        target_profile = self.registry.require(target_model_id)
        steps: list[str] = []

        hw_before = self._probe_fn()

        # Jarvis passes --n-gpu-layers and --ctx-size itself, so the server's own fitting cannot
        # shrink an oversized load, and on Windows the driver may spill VRAM into shared memory
        # instead of failing. A load larger than the hardware is refused before anything unloads.
        fit = estimate_memory_fit(target_profile, hw_before, vision_active=vision_active)
        if fit.exceeds_capacity:
            return self._refuse_load_locked(
                previous_profile,
                target_profile,
                fit,
                reason=reason,
                previous_profile_backup=previous_profile_backup,
            )

        # Phase 1: Tear down previous model cleanly.
        steps.append("teardown")
        self._lifecycle.unload_current(previous_profile)

        # Phase 2: Confirm VRAM is freed BEFORE allocating the target model.
        hw_after_teardown, vram_used_after = self._confirm_vram_freed(hw_before, previous_profile)
        hw_after_teardown, fit = self._wait_for_fit(target_profile, hw_after_teardown, vision_active)
        self.registry.update_hardware(hw_after_teardown)
        steps.append("confirm_vram_freed")

        # Phase 3: Load the target model, if it fits in the memory that is free now.
        try:
            if self._closing.is_set():
                raise LoadCanceled()
            if fit.overall_status == "oom_risk":
                steps.append("memory_fit_refused")
                raise MemoryFitExceeded(fit.over_limit_message(target_profile.name))
            steps.append("load")
            self._lifecycle.load_model(
                target_profile,
                hardware=hw_after_teardown,
                vision_active=vision_active,
            )
        except Exception as exc:
            if self._closing.is_set():
                # The load did not fail by itself. Rolling back would change the model that loads next time.
                raise LoadCanceled() from exc
            steps.append("load_failed")
            structured = self._classify_switch_error(exc, target_profile)
            self._emit_error(structured, target_profile.id)

            # Determine rollback profile:
            # - If we were reloading the same model with newly modified tuning, restore previous_profile_backup.
            # - Otherwise fall back to last_known_good_model_id (or previous_profile).
            if previous_profile_backup is not None and previous_profile_backup.id == target_profile.id:
                rollback_profile = previous_profile_backup
                self.registry.upsert_profile(rollback_profile)
            else:
                lkg_id = self.registry.last_known_good_model_id
                rollback_profile = self.registry.get(lkg_id) or previous_profile

            # A refused load started nothing, so there is nothing to tear down.
            fit_refused = isinstance(exc, MemoryFitExceeded)
            hw_rollback = hw_after_teardown
            if not fit_refused:
                steps.append("rollback_teardown")
                try:
                    self._lifecycle.unload_current(target_profile)
                except Exception:
                    pass

                hw_rollback, _ = self._confirm_vram_freed(hw_after_teardown, target_profile)
                self.registry.update_hardware(hw_rollback)
                steps.append("rollback_confirm_vram_freed")

            rollback_ok = False
            if fit_refused and rollback_profile == target_profile:
                # Rolling back would repeat the same oversized load, e.g. at startup.
                steps.append("rollback_skipped")
            else:
                try:
                    steps.append("rollback_load")
                    self._lifecycle.load_model(
                        rollback_profile,
                        hardware=hw_rollback,
                        vision_active=False,
                    )
                    rollback_ok = True
                except Exception as rollback_exc:
                    steps.append("rollback_failed")
                    rb_err = self._classify_switch_error(rollback_exc, rollback_profile)
                    self._emit_error(rb_err, rollback_profile.id)

            # The registry names the rollback model either way, since that is the model to load next.
            # When its load failed, no server runs it: the decision says so and a request for it reloads.
            self.registry.set_active_model(rollback_profile.id, mark_known_good=False)
            self._model_unloaded = not rollback_ok
            budget = self._sync_services_locked(
                rollback_profile, server_context=self._read_loaded_context() if rollback_ok else None
            )
            decision = SwitchDecision(
                status="rolled_back" if rollback_ok else "failed",
                previous_model_id=previous_profile.id,
                active_model_id=rollback_profile.id,
                target_model_id=target_profile.id,
                reason=f"{reason}:rollback_after_{structured.code}",
                lifecycle_steps=tuple(steps),
                vram_after_teardown_mib=vram_used_after,
                budget_plan=budget,
                capabilities=rollback_profile.effective_capabilities(),
                error=structured,
                timestamp_utc=self._now_utc(),
                model_loaded=rollback_ok,
                harness_tier=self._active_harness.tier,
            )
            self._history.append(decision)
            if self._on_model_switched is not None:
                try:
                    self._on_model_switched(decision, rollback_profile)
                except Exception:
                    pass
            return decision

        # Load succeeded: persist active + last known good and synchronize services.
        self.registry.set_active_model(target_profile.id, mark_known_good=True)
        self._model_unloaded = False
        budget = self._sync_services_locked(target_profile, server_context=self._read_loaded_context())
        status = "reloaded" if (force_reload and target_profile.id == previous_profile.id) else "switched"
        decision = SwitchDecision(
            status=status,
            previous_model_id=previous_profile.id,
            active_model_id=target_profile.id,
            target_model_id=target_profile.id,
            reason=reason,
            lifecycle_steps=tuple(steps),
            vram_after_teardown_mib=vram_used_after,
            budget_plan=budget,
            capabilities=target_profile.effective_capabilities(),
            timestamp_utc=self._now_utc(),
            harness_tier=self._active_harness.tier,
        )
        self._history.append(decision)
        if self._on_model_switched is not None:
            try:
                self._on_model_switched(decision, target_profile)
            except Exception:
                pass
        return decision

    def recover_backend(self, failure_code: str) -> bool:
        """Bring the model server back after a request failed. Return whether the request can be tried again.

        Unlike a switch this runs inside the failed turn, because that turn cannot go on without the server.
        A crash reloads the same settings. Running out of memory, or losing the GPU, reloads lighter ones,
        which last until the user loads a model and are not saved.
        """
        with self._lock:
            if self._closing.is_set():
                return False
            if isinstance(self._lifecycle, NoOpBackendLifecycle):
                return False  # Jarvis did not start this server and cannot restart it.
            profile = self._running_profile
            if failure_code == "backend_crash":
                # Startup or another turn may have loaded the server while this one waited for the lock.
                served = getattr(self._lifecycle, "served_model_alias", None)
                if callable(served) and served() is not None:
                    return True
            else:
                lighter = _lighter_profile(profile, failure_code)
                if lighter is None:
                    return False
                profile = lighter
            if self._model_unloaded:
                return False  # Loading already failed. The user has been asked to choose a model.

            hardware = self._probe_fn()
            try:
                self._lifecycle.unload_current(self._running_profile)
                hardware, _ = self._confirm_vram_freed(hardware, self._running_profile)
                hardware, fit = self._wait_for_fit(profile, hardware, False)
                self.registry.update_hardware(hardware)
                if self._closing.is_set():
                    raise LoadCanceled()
                if fit.overall_status == "oom_risk":
                    raise MemoryFitExceeded(fit.over_limit_message(profile.name))
                self._lifecycle.load_model(profile, hardware=hardware)
            except Exception as exc:
                if self._closing.is_set():
                    return False
                try:
                    self._lifecycle.unload_current(profile)
                except Exception:
                    pass
                self._model_unloaded = True
                self._emit_error(StructuredError(
                    code=failure_code,
                    user_message=f"The model server stopped and {profile.name} could not be loaded again. "
                                 "Choose the model again to retry.",
                    detail=str(exc), recoverable=True, category="runtime",
                ), profile.id)
                return False
            self._sync_services_locked(profile, server_context=self._read_loaded_context())
            running = self._running_profile.tuning
            self._emit_error(StructuredError(
                code=failure_code,
                user_message=f"The model server failed and {profile.name} was loaded again with a "
                             f"{running.context_length}-token context and {running.gpu_layers} GPU layers.",
                recoverable=True, category="runtime",
            ), profile.id)
            return True

    def _read_loaded_context(self) -> int | None:
        reader = getattr(self._lifecycle, "loaded_context", None)
        if not callable(reader):
            return None
        try:
            value = reader()
        except Exception:
            return None
        return int(value) if isinstance(value, int) and value > 0 else None

    def refresh_server_context(self) -> int | None:
        """Adopt the context of a server that is already running, such as one found at startup."""
        if self.is_turn_active:
            return None
        n_ctx = self._read_loaded_context()
        if n_ctx is None:
            return None
        with self._lock:
            self._sync_services_locked(self.registry.active_profile, server_context=n_ctx)
        return n_ctx

    def _sync_services_locked(self, profile: ModelProfile, *, server_context: int | None = None) -> ContextBudgetPlan:
        """Apply active model profile to Config, Runtime, Core, Turns, and recalculate Phase 10A context budget.

        The model profile is the single source of truth for the context window. server_context, the n_ctx
        the loaded server reports, overrides the profile's value when it differs (the server is what runs).
        """
        if server_context and server_context != profile.tuning.context_length:
            profile = replace(profile, tuning=replace(profile.tuning, context_length=int(server_context)))
        if self._governor is not None and hasattr(self._governor, "set_server_context"):
            self._governor.set_server_context(profile.tuning.context_length)
        self._running_profile = profile
        reg_override = getattr(self.registry, "harness_override", "auto")
        explicit_override = reg_override if reg_override != "auto" else None
        effective_tier = profile.effective_harness(override=explicit_override)
        self._active_harness = harness_settings_for(effective_tier)
        if self._config is not None:
            self._config = profile.apply_to_config(self._config, harness_override=explicit_override)
            if self._config.harness is not None:
                self._active_harness = self._config.harness
            if self._on_config_updated is not None:
                try:
                    self._on_config_updated(self._config)
                except Exception:
                    pass

        if self._runtime is not None:
            if hasattr(self._runtime, "context"):
                self._runtime.context = profile.tuning.context_length
            if hasattr(self._runtime, "endpoint") and self._runtime.endpoint is not None:
                try:
                    self._runtime.endpoint = replace(self._runtime.endpoint, model=profile.id)
                except TypeError:
                    pass
            setattr(self._runtime, "active_model_profile", profile)

        if self._core is not None:
            if self._config is not None:
                self._core.config = self._config
            setattr(self._core, "active_model_profile", profile)

        if self._turns is not None:
            if self._config is not None:
                self._turns.config = self._config
            setattr(self._turns, "active_model_profile", profile)

        # Recalculate Phase 10A context budget for the newly active model.
        ctx_limit = int(profile.tuning.context_length)
        reserved_out = min(
            profile.sampling.thinking_max_tokens if profile.effective_capabilities().thinking_mode else profile.sampling.max_tokens,
            max(128, ctx_limit // 4),
        )
        allocator = ContextBudgetAllocator(
            context_limit=ctx_limit,
            reserved_output_tokens=reserved_out,
            max_prompt_bytes=profile.effective_max_prompt_bytes(),
            profile="standard",
        )
        buckets = allocator.allocate()
        plan = allocator.make_plan(buckets=buckets, used={name: 0 for name in buckets}, total_input_tokens=0)
        self._last_budget_plan = plan
        if self._core is not None:
            self._core.last_budget_plan = plan
        if self._turns is not None:
            self._turns.last_budget_plan = plan
        return plan

    def _wait_for_fit(
        self,
        profile: ModelProfile,
        hardware: HardwareProfile,
        vision_active: bool,
    ) -> tuple[HardwareProfile, MemoryFitEstimate]:
        """Re-probe until profile fits or the teardown timeout passes: freed VRAM can take a moment to show."""
        fit = estimate_memory_fit(profile, hardware, vision_active=vision_active)
        deadline = time.monotonic() + self._vram_teardown_timeout_s
        while fit.overall_status == "oom_risk" and time.monotonic() < deadline and not self._closing.is_set():
            time.sleep(self._vram_poll_interval_s)
            hardware = self._probe_fn()
            fit = estimate_memory_fit(profile, hardware, vision_active=vision_active)
        return hardware, fit

    def _refuse_load_locked(
        self,
        previous_profile: ModelProfile,
        target_profile: ModelProfile,
        fit: MemoryFitEstimate,
        *,
        reason: str,
        previous_profile_backup: ModelProfile | None,
    ) -> SwitchDecision:
        """Leave the running model alone and restore any tuning saved for this load."""
        if previous_profile_backup is not None and previous_profile_backup.id == target_profile.id:
            self.registry.upsert_profile(previous_profile_backup)
        structured = StructuredError(
            code="memory_fit_exceeded",
            user_message=fit.over_limit_message(target_profile.name)
            + (" No model is loaded." if self._model_unloaded else " Kept the current model."),
            detail=fit.summary_text(),
            recoverable=True,
            category="resource",
        )
        self._emit_error(structured, target_profile.id)
        decision = SwitchDecision(
            status="refused",
            previous_model_id=previous_profile.id,
            active_model_id=previous_profile.id,
            target_model_id=target_profile.id,
            reason=f"{reason}:memory_fit_exceeded",
            lifecycle_steps=("memory_fit_refused",),
            budget_plan=self._last_budget_plan,
            capabilities=previous_profile.effective_capabilities(),
            error=structured,
            timestamp_utc=self._now_utc(),
            model_loaded=not self._model_unloaded,
            harness_tier=self._active_harness.tier,
        )
        self._history.append(decision)
        return decision

    def _classify_switch_error(self, exc: BaseException, target: ModelProfile) -> StructuredError:
        if isinstance(exc, MemoryFitExceeded):
            return StructuredError(
                code="memory_fit_exceeded",
                user_message=f"{exc} Did not load it with these settings.",
                detail=str(exc),
                recoverable=True,
                category="resource",
            )
        rt_code = classify_runtime_failure(exc)
        if rt_code in {"vram_oom", "ram_oom", "gpu_unavailable", "backend_crash"}:
            return StructuredError(
                code=rt_code,
                user_message=(
                    f"Failed to load {target.name} ({rt_code}). "
                    "Rolled back to the last known-good model profile."
                ),
                detail=str(exc) or rt_code,
                recoverable=True,
                category="resource" if rt_code in {"vram_oom", "ram_oom", "gpu_unavailable"} else "runtime",
            )
        base = classify_error(exc)
        return StructuredError(
            code=base.code if base.code != "jarvis_error" else "model_switch_failed",
            user_message=(
                f"Failed to load {target.name}: {base.user_message} "
                "Rolled back to the last known-good model profile."
            ),
            detail=base.detail,
            recoverable=True,
            category=base.category,
        )

    def _emit_error(self, structured: StructuredError, target_model_id: str) -> None:
        if self._state is not None:
            try:
                self._state.log_error(
                    structured.code,
                    structured.user_message,
                    detail=structured.detail,
                    recoverable=structured.recoverable,
                    category=structured.category,
                )
            except Exception:
                pass
        if self._on_error_event is not None:
            try:
                self._on_error_event(structured, target_model_id)
            except Exception:
                pass

    @staticmethod
    def _now_utc() -> str:
        return datetime.now(timezone.utc).isoformat()
