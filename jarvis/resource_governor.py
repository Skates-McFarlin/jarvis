"""Resource Governor for validated hardware-aware profile selection and between-turn reconfiguration.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import logging
from pathlib import Path
import threading
from typing import Any, Callable, Iterable
from uuid import uuid4

from .config import Config, JarvisError
from .hardware_probe import HardwareProfile, VramVerificationResult, probe_hardware, verify_loaded_vram
from .runtime_profiles import (
    CANDIDATE_OPTIMIZATION_PROFILES,
    DEFAULT_VALIDATED_PROFILES,
    RuntimeProfile,
    WorkloadState,
    dynamic_prompt_bytes,
    governor_llm_scope,
    is_governor_preempted,
    sync_governor_between_turns,
)
from .time_utils import utc_iso_now


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GovernorDecision:
    status: str  # "unchanged" | "applied" | "deferred"
    previous_profile_id: str | None
    active_profile_id: str
    target_profile_id: str
    reason: str
    active_turn_count: int
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceGovernor:
    """Selects validated runtime profiles and strictly defers reconfiguration until between turns."""

    def __init__(
        self,
        profiles: Iterable[RuntimeProfile] | None = None,
        *,
        hardware: HardwareProfile | None = None,
        workload: WorkloadState | None = None,
        on_reconfigure: Callable[[RuntimeProfile | None, RuntimeProfile], None] | None = None,
        max_quality_drop_pp: float = 0.0,
        probe_fn: Callable[[], HardwareProfile] = probe_hardware,
    ) -> None:
        self._lock = threading.RLock()
        self._probe_fn = probe_fn
        self._on_reconfigure = on_reconfigure
        self._max_quality_drop_pp = max(0.0, float(max_quality_drop_pp))
        self._profiles: list[RuntimeProfile] = list(
            profiles if profiles is not None else DEFAULT_VALIDATED_PROFILES
        )
        self._hardware: HardwareProfile = hardware if hardware is not None else self._probe_fn()
        self._workload: WorkloadState = workload if workload is not None else WorkloadState()
        self._active_turns: set[str] = set()
        self._pending_profile: RuntimeProfile | None = None
        self._pending_reason: str | None = None
        self._manual_profile_id: str | None = None
        self._custom_override_active: bool = False
        self._failed_profile_ids: set[str] = set()
        self._history: list[GovernorDecision] = []
        self._turn_idle_listeners: list[Callable[[], None]] = []
        # Context of the model server the model switcher started; None while no switcher manages one.
        self._server_context: int | None = None
        self._active_profile: RuntimeProfile = self.select_profile(self._hardware, self._workload)

    @property
    def hardware(self) -> HardwareProfile:
        with self._lock:
            return self._hardware

    @property
    def workload(self) -> WorkloadState:
        with self._lock:
            return self._workload

    @property
    def active_profile(self) -> RuntimeProfile:
        with self._lock:
            return self._active_profile

    @property
    def pending_profile(self) -> RuntimeProfile | None:
        with self._lock:
            return self._pending_profile

    @property
    def is_turn_active(self) -> bool:
        with self._lock:
            return bool(self._active_turns)

    @property
    def active_turn_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._active_turns))

    @property
    def history(self) -> tuple[GovernorDecision, ...]:
        with self._lock:
            return tuple(self._history)

    def validated_profiles(self) -> tuple[RuntimeProfile, ...]:
        with self._lock:
            return tuple(
                p for p in self._profiles
                if p.quality_gate_ok(max_quality_drop_pp=self._max_quality_drop_pp)[0]
            )

    @property
    def manual_profile_id(self) -> str | None:
        with self._lock:
            return self._manual_profile_id

    @property
    def is_custom_override(self) -> bool:
        with self._lock:
            return self._custom_override_active

    @property
    def failed_profile_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._failed_profile_ids))

    def register_profile(self, profile: RuntimeProfile) -> None:
        """Register a validated profile (or replace an existing one with the same id)."""
        ok, reason = profile.quality_gate_ok(max_quality_drop_pp=self._max_quality_drop_pp)
        if not ok:
            raise JarvisError(f"Cannot register profile {profile.id!r}: {reason}.")
        with self._lock:
            self._profiles = [p for p in self._profiles if p.id != profile.id]
            self._profiles.append(profile)

    def select_profile(
        self,
        hardware: HardwareProfile | None = None,
        workload: WorkloadState | None = None,
    ) -> RuntimeProfile:
        """Deterministically choose the best validated profile for hardware and workload."""
        with self._lock:
            hw = hardware if hardware is not None else self._hardware
            wl = workload if workload is not None else self._workload
            candidates = []
            for profile in self._profiles:
                eligible, _ = profile.is_eligible(
                    hw, wl, max_quality_drop_pp=self._max_quality_drop_pp
                )
                if eligible:
                    candidates.append(profile)

            if not candidates:
                # Last-resort fallback: pick any validated CPU-only profile if RAM check was strict.
                cpu_fallbacks = [
                    p for p in self._profiles
                    if p.gpu_layers == 0
                    and p.quality_gate_ok(max_quality_drop_pp=self._max_quality_drop_pp)[0]
                ]
                if not cpu_fallbacks:
                    raise JarvisError("No validated runtime profile is eligible for the detected hardware.")
                return max(cpu_fallbacks, key=lambda p: (p.supports_vision == wl.vision_active, p.priority))

            def score(profile: RuntimeProfile) -> tuple:
                vision_match = 1 if (wl.vision_active and profile.supports_vision) else (
                    1 if (not wl.vision_active and profile.vision_projector_placement == "disabled") else 0
                )
                long_ctx_match = 1 if (wl.long_context and profile.supports_long_context) else 0
                low_mem_bonus = 1 if (wl.prefer_low_memory and profile.quant == "IQ4_XS") else 0
                return (
                    vision_match,
                    long_ctx_match,
                    low_mem_bonus,
                    profile.priority,
                    profile.gpu_layers,
                    profile.context_size,
                )

            return max(candidates, key=score)

    def _now_utc(self) -> str:
        return utc_iso_now()

    def _apply_locked(self, target: RuntimeProfile, reason: str, *, status: str = "applied") -> GovernorDecision:
        previous = self._active_profile
        self._active_profile = target
        self._pending_profile = None
        self._pending_reason = None
        decision = GovernorDecision(
            status=status,
            previous_profile_id=previous.id if previous else None,
            active_profile_id=target.id,
            target_profile_id=target.id,
            reason=reason,
            active_turn_count=len(self._active_turns),
            timestamp_utc=self._now_utc(),
        )
        self._history.append(decision)
        callback = self._on_reconfigure
        if callback is not None:
            callback(previous, target)
        return decision

    def _schedule_or_apply_locked(self, target: RuntimeProfile, reason: str) -> GovernorDecision:
        if target == self._active_profile:
            self._pending_profile = None
            self._pending_reason = None
            return GovernorDecision(
                status="unchanged",
                previous_profile_id=self._active_profile.id,
                active_profile_id=self._active_profile.id,
                target_profile_id=target.id,
                reason=reason,
                active_turn_count=len(self._active_turns),
                timestamp_utc=self._now_utc(),
            )
        if self._active_turns:
            # STRICT INVARIANT: Never reload or reconfigure mid-turn.
            self._pending_profile = target
            self._pending_reason = reason
            decision = GovernorDecision(
                status="deferred",
                previous_profile_id=self._active_profile.id,
                active_profile_id=self._active_profile.id,
                target_profile_id=target.id,
                reason=reason,
                active_turn_count=len(self._active_turns),
                timestamp_utc=self._now_utc(),
            )
            self._history.append(decision)
            return decision
        return self._apply_locked(target, reason)

    def select_preset(self, profile_id: str, *, reason: str = "user_preset") -> GovernorDecision:
        """Select a validated performance preset by ID (strictly deferred if a turn is active)."""
        with self._lock:
            target = None
            for p in self._profiles:
                if p.id == profile_id:
                    target = p
                    break
            if target is None:
                raise JarvisError(f"Unknown runtime profile preset: {profile_id!r}.")
            ok, gate_reason = target.quality_gate_ok(max_quality_drop_pp=self._max_quality_drop_pp)
            if not ok:
                raise JarvisError(f"Preset {profile_id!r} failed quality gate: {gate_reason}.")
            self._manual_profile_id = target.id
            self._custom_override_active = False
            self._failed_profile_ids.discard(target.id)
            return self._schedule_or_apply_locked(target, reason)

    def select_fallback_profile(
        self,
        failure_code: str,
        *,
        current_profile: RuntimeProfile | None = None,
    ) -> RuntimeProfile | None:
        """Choose the next safer validated profile (or emergency CPU/reduced-context fallback)."""
        with self._lock:
            current = current_profile or self._active_profile
            validated = [
                p for p in self._profiles
                if p.quality_gate_ok(max_quality_drop_pp=self._max_quality_drop_pp)[0]
                and p.id != current.id
                and p.id not in self._failed_profile_ids
            ]

            def cpu_candidates() -> list[RuntimeProfile]:
                return sorted(
                    [p for p in validated if p.gpu_layers == 0],
                    key=lambda p: (p.priority, -p.context_size),
                    reverse=True,
                )

            if failure_code == "gpu_unavailable":
                if current.gpu_layers == 0:
                    return None
                cpus = cpu_candidates()
                if cpus:
                    return cpus[0]
                return replace(
                    current,
                    id="cpu_only_emergency_fallback",
                    label="CPU-Only Safe Fallback",
                    backend="cpu",
                    gpu_layers=0,
                    flash_attn="off",
                    model_residency="ondemand",
                    vision_projector_placement="cpu" if current.supports_vision else "disabled",
                    voice_cpu_threads=min(2, max(1, current.voice_cpu_threads)),
                    supported_backends=("cpu",),
                    validated=True,
                    validation_source="runtime_failure_fallback",
                )

            if failure_code in {"vram_oom", "health_check_failed", "vram_ceiling_exceeded"}:
                # If a 12K/16K quantized-KV profile triggers OOM or fails health checks,
                # roll back directly to the proven 4K profile when available.
                if current.context_size > 4096 and (current.id.startswith("gpu_8gb_") or current.kv_cache_v != "f16"):
                    safe_4k = next((p for p in validated if p.id == "gpu_8gb_balanced_4k"), None)
                    if safe_4k is not None:
                        return safe_4k
                # Prefer profiles that strictly reduce GPU/VRAM footprint:
                # 1. Lighter quant or smaller context or disabled/CPU projector at same/lower GPU layers
                # 2. Fewer GPU layers (e.g. 4GB hybrid)
                # 3. CPU-only fallback
                quant_weight = {"IQ4_XS": 1, "Q4_K_M": 2, "Q8_0": 3, "F16": 4}
                proj_weight = {"disabled": 0, "cpu": 1, "gpu": 2}
                cur_footprint = (
                    current.gpu_layers,
                    proj_weight.get(current.vision_projector_placement, 1),
                    current.context_size,
                    quant_weight.get(current.quant, 2),
                )
                lighter = [
                    p for p in validated
                    if (
                        p.gpu_layers,
                        proj_weight.get(p.vision_projector_placement, 1),
                        p.context_size,
                        quant_weight.get(p.quant, 2),
                    ) < cur_footprint
                ]
                if lighter:
                    return max(lighter, key=lambda p: (p.priority, p.gpu_layers, p.context_size))
                cpus = cpu_candidates()
                if cpus and current.gpu_layers > 0:
                    return cpus[0]
                if current.context_size > 2048:
                    smaller_ctx = max(1024, current.context_size // 2)
                    return replace(
                        current,
                        id=f"{current.id}:safe_{smaller_ctx}",
                        label=f"{current.label} (Safe {smaller_ctx} ctx)",
                        context_size=smaller_ctx,
                        max_prompt_bytes=max(4096, int(round(smaller_ctx * 2.65))),
                        gpu_layers=0,
                        backend="cpu",
                        flash_attn="off",
                        model_residency="ondemand",
                        validated=True,
                        validation_source="runtime_failure_fallback",
                    )
                return None

            if failure_code == "ram_oom":
                # Prefer on-demand / smaller context / lighter quant profiles.
                lighter = [
                    p for p in validated
                    if (p.context_size < current.context_size)
                    or (p.model_residency == "ondemand" and current.model_residency != "ondemand")
                    or (p.gpu_layers == 0 and current.gpu_layers > 0 and p.model_residency == "ondemand")
                ]
                if lighter:
                    return max(lighter, key=lambda p: (p.model_residency == "ondemand", -p.context_size, p.priority))
                if current.context_size > 2048:
                    smaller_ctx = max(1024, current.context_size // 2)
                    return replace(
                        current,
                        id=f"{current.id}:low_ram_{smaller_ctx}",
                        label=f"{current.label} (Low-RAM {smaller_ctx} ctx)",
                        context_size=smaller_ctx,
                        max_prompt_bytes=max(4096, int(round(smaller_ctx * 2.65))),
                        model_residency="ondemand",
                        voice_residency="ondemand",
                        voice_cpu_threads=min(2, max(1, current.voice_cpu_threads)),
                        validated=True,
                        validation_source="runtime_failure_fallback",
                    )
                return None

            if failure_code == "backend_crash":
                # Step down to a safer lighter GPU profile or CPU fallback.
                safer = [
                    p for p in validated
                    if p.priority < current.priority or p.gpu_layers < current.gpu_layers
                ]
                if safer:
                    return max(safer, key=lambda p: (p.priority, p.gpu_layers))
                cpus = cpu_candidates()
                if cpus and current.gpu_layers > 0:
                    return cpus[0]
                return None

            return None

    def apply_failure_fallback(
        self,
        failure_code: str,
        *,
        reason: str = "",
    ) -> tuple[GovernorDecision | None, RuntimeProfile | None]:
        """Step down immediately after an aborted inference failure so recovery can proceed safely."""
        with self._lock:
            self._failed_profile_ids.add(self._active_profile.id)
            fallback = self.select_fallback_profile(failure_code, current_profile=self._active_profile)
            if fallback is None:
                return None, None
            self._manual_profile_id = None
            self._custom_override_active = False
            detail = f"{failure_code}: {reason}".strip(": ")
            decision = self._apply_locked(fallback, detail, status="fallback_applied")
            return decision, fallback

    def verify_loaded_vram(
        self,
        *,
        hardware: HardwareProfile | None = None,
        server_log: str | None = None,
        min_free_headroom_mib: int = 384,
        max_used_ratio: float = 0.95,
        auto_rollback: bool = True,
    ) -> tuple[VramVerificationResult, GovernorDecision | None]:
        """Verify loaded VRAM after server startup and optionally roll back to 4K on ceiling breach."""
        with self._lock:
            profile = self._active_profile
            hw = hardware if hardware is not None else self._probe_fn()
        result = verify_loaded_vram(
            profile_id=profile.id,
            kv_cache_k=profile.kv_cache_k,
            kv_cache_v=profile.kv_cache_v,
            flash_attn=profile.effective_flash_attn,
            context_size=profile.context_size,
            hardware=hw,
            server_log=server_log,
            min_free_headroom_mib=min_free_headroom_mib,
            max_used_ratio=max_used_ratio,
        )
        decision: GovernorDecision | None = None
        if not result.ok and auto_rollback:
            failure_code = "vram_ceiling_exceeded" if result.silent_f16_fallback_suspected else "vram_oom"
            decision, _ = self.apply_failure_fallback(failure_code, reason=result.reason)
        return result, decision

    def request_reconfigure(
        self,
        *,
        hardware: HardwareProfile | None = None,
        workload: WorkloadState | None = None,
        reprobe: bool = False,
        reason: str = "policy_evaluation",
    ) -> GovernorDecision:
        """Evaluate hardware/workload and either apply immediately (if idle) or defer until between turns."""
        with self._lock:
            if hardware is not None:
                self._hardware = hardware
            elif reprobe:
                self._hardware = self._probe_fn()
            if workload is not None:
                self._workload = workload

            target = self.select_profile(self._hardware, self._workload)
            if target.id == self._active_profile.id:
                self._pending_profile = None
                self._pending_reason = None
                decision = GovernorDecision(
                    status="unchanged",
                    previous_profile_id=self._active_profile.id,
                    active_profile_id=self._active_profile.id,
                    target_profile_id=target.id,
                    reason=reason,
                    active_turn_count=len(self._active_turns),
                    timestamp_utc=self._now_utc(),
                )
                return decision

            return self._schedule_or_apply_locked(target, reason)

    def begin_turn(self, turn_id: str | None = None, *, workload: WorkloadState | None = None) -> str:
        """Mark a turn as active. Any reconfiguration requested while active is strictly deferred."""
        tid = turn_id or uuid4().hex
        with self._lock:
            self._active_turns.add(tid)
            if workload is not None:
                self.request_reconfigure(workload=workload, reason="turn_workload_update")
            return tid

    def add_turn_idle_listener(self, callback: Callable[[], None]) -> None:
        """Register a callback notified whenever the last active turn ends."""
        with self._lock:
            if callback not in self._turn_idle_listeners:
                self._turn_idle_listeners.append(callback)

    def end_turn(self, turn_id: str) -> GovernorDecision | None:
        """Mark a turn complete. Applies any pending reconfiguration once all active turns have ended."""
        decision: GovernorDecision | None = None
        listeners: list[Callable[[], None]] = []
        with self._lock:
            self._active_turns.discard(turn_id)
            if not self._active_turns:
                if self._pending_profile is not None:
                    target = self._pending_profile
                    reason = self._pending_reason or "deferred_between_turns"
                    decision = self._apply_locked(target, f"{reason}:applied_between_turns")
                listeners = list(self._turn_idle_listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:
                pass
        return decision

    def apply_pending_if_idle(self) -> GovernorDecision | None:
        """Explicitly flush pending reconfiguration if and only if no turn is active."""
        with self._lock:
            if self._active_turns or self._pending_profile is None:
                return None
            target = self._pending_profile
            reason = self._pending_reason or "deferred_between_turns"
            return self._apply_locked(target, f"{reason}:applied_between_turns")

    @contextmanager
    def turn_scope(self, turn_id: str | None = None, *, workload: WorkloadState | None = None):
        tid = self.begin_turn(turn_id, workload=workload)
        try:
            yield tid
        finally:
            self.end_turn(tid)

    @property
    def server_context(self) -> int | None:
        with self._lock:
            return self._server_context

    def set_server_context(self, context_size: int | None) -> None:
        """Record the context the loaded model server runs with. While set, presets never override it."""
        with self._lock:
            self._server_context = int(context_size) if context_size else None

    def config_for(self, config: Config, profile: RuntimeProfile | None = None, *,
                   lower: bool = False) -> Config:
        """Apply a preset (the active one by default) to config without overriding the server's context."""
        with self._lock:
            target = profile if profile is not None else self._active_profile
            return target.apply_to_config(
                config, hardware=self._hardware, workload=self._workload,
                server_context=self._server_context, lower=lower,
            )

    def apply_to_runtime(self, runtime: Any) -> bool:
        """Safely sync the context to Runtime only when between turns."""
        with self._lock:
            if self._active_turns:
                return False
            if runtime is not None and hasattr(runtime, "context"):
                runtime.context = (
                    self._server_context if self._server_context is not None
                    else self._active_profile.context_size
                )
            return True

    def apply_to_voice(self, voice: Any) -> bool:
        """Safely sync active profile voice thread budget only when between turns."""
        with self._lock:
            if self._active_turns:
                return False
            threads = self._active_profile.effective_voice_threads(self._hardware, self._workload)
            if voice is not None:
                if hasattr(voice, "recognizer") and hasattr(voice.recognizer, "threads"):
                    voice.recognizer.threads = threads
                if hasattr(voice, "synthesizer") and hasattr(voice.synthesizer, "threads"):
                    voice.synthesizer.threads = threads
            return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hardware": self._hardware.to_dict(),
                "workload": asdict(self._workload),
                "active_profile": self._active_profile.to_dict(),
                "pending_profile_id": self._pending_profile.id if self._pending_profile else None,
                "pending_reason": self._pending_reason,
                "manual_profile_id": self._manual_profile_id,
                "is_custom_override": self._custom_override_active,
                "failed_profile_ids": sorted(self._failed_profile_ids),
                "is_turn_active": bool(self._active_turns),
                "active_turn_count": len(self._active_turns),
                "validated_profile_count": len(self.validated_profiles()),
                "history_count": len(self._history),
            }
