"""Resource Governor for validated hardware-aware profile selection and between-turn reconfiguration.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
from typing import Any, Callable, Iterable
from uuid import uuid4

from .config import Config, JarvisError
from .hardware_probe import HardwareProfile, VramVerificationResult, probe_hardware, verify_loaded_vram


logger = logging.getLogger(__name__)


def dynamic_prompt_bytes(context_size: int) -> int:
    """Compute a dynamic UTF-8 prompt byte ceiling from the active context window."""
    return max(4096, int(round(max(256, int(context_size)) * 2.65)))


@dataclass(frozen=True)
class WorkloadState:
    vision_active: bool = False
    voice_active: bool = False
    long_context: bool = False
    mode: str = "fast"
    prefer_low_memory: bool = False


@dataclass(frozen=True)
class RuntimeProfile:
    id: str
    label: str
    backend: str
    quant: str
    context_size: int
    max_prompt_bytes: int
    kv_cache_k: str
    kv_cache_v: str
    flash_attn: str
    gpu_layers: int
    model_residency: str
    vision_projector_placement: str
    voice_cpu_threads: int
    voice_residency: str
    min_vram_mib: int
    min_free_vram_mib: int
    min_ram_mib: int
    min_available_ram_mib: int
    supported_backends: tuple[str, ...]
    supports_vision: bool = False
    supports_long_context: bool = False
    priority: int = 0
    validated: bool = False
    validation_source: str = "unvalidated"
    quality_delta_pp: float | None = None
    quality_delta_documented: bool = False
    notes: str = ""

    def quality_gate_ok(self, *, max_quality_drop_pp: float = 0.0) -> tuple[bool, str]:
        if not self.validated:
            return False, "profile_not_validated"
        if self.quality_delta_pp is not None and self.quality_delta_pp < 0.0:
            if not self.quality_delta_documented:
                return False, "undocumented_quality_degradation"
            if abs(self.quality_delta_pp) > abs(max_quality_drop_pp):
                return False, f"quality_drop_exceeds_limit ({self.quality_delta_pp:+.2f} pp)"
        return True, "ok"

    def is_eligible(
        self,
        hardware: HardwareProfile,
        workload: WorkloadState,
        *,
        max_quality_drop_pp: float = 0.0,
    ) -> tuple[bool, str]:
        ok, reason = self.quality_gate_ok(max_quality_drop_pp=max_quality_drop_pp)
        if not ok:
            return False, reason

        if self.gpu_layers > 0:
            if not hardware.has_gpu:
                return False, "no_gpu_available"
            if hardware.preferred_backend not in self.supported_backends:
                return False, f"backend_mismatch ({hardware.preferred_backend})"
            if hardware.total_vram_mib < self.min_vram_mib:
                return False, f"insufficient_total_vram ({hardware.total_vram_mib} < {self.min_vram_mib} MiB)"
            if hardware.free_vram_mib < self.min_free_vram_mib:
                return False, f"insufficient_free_vram ({hardware.free_vram_mib} < {self.min_free_vram_mib} MiB)"
        else:
            if "cpu" not in self.supported_backends:
                return False, "cpu_not_supported"

        if hardware.ram_total_mib > 0 and hardware.ram_total_mib < self.min_ram_mib:
            return False, f"insufficient_total_ram ({hardware.ram_total_mib} < {self.min_ram_mib} MiB)"
        if hardware.ram_available_mib > 0 and hardware.ram_available_mib < self.min_available_ram_mib:
            return False, f"insufficient_available_ram ({hardware.ram_available_mib} < {self.min_available_ram_mib} MiB)"

        if workload.vision_active and not self.supports_vision:
            return False, "vision_not_supported"

        return True, "eligible"

    def effective_voice_threads(self, hardware: HardwareProfile, workload: WorkloadState) -> int:
        """Bound voice CPU threads to prevent oversubscription during concurrent inference."""
        cap = max(1, hardware.cpu_count // 2)
        if self.gpu_layers == 0 and workload.voice_active:
            # Leave most CPU cores for CPU inference while keeping STT/TTS responsive.
            return max(1, min(self.voice_cpu_threads, 2, cap))
        return max(1, min(self.voice_cpu_threads, cap))

    @property
    def kv_cache_type(self) -> str:
        """Compact KV cache precision label (e.g. 'q8_0', 'f16', or 'q8_0/f16')."""
        if self.kv_cache_k == self.kv_cache_v:
            return self.kv_cache_k
        return f"{self.kv_cache_k}/{self.kv_cache_v}"

    @property
    def effective_flash_attn(self) -> str:
        """Require flash attention ON whenever quantized V-cache is enabled."""
        if self.kv_cache_v.lower() != "f16":
            return "on"
        return self.flash_attn

    def ollama_env(self) -> dict[str, str]:
        """Environment variables for Ollama parity when extended context or quantized KV is enabled."""
        if self.context_size > 4096 or self.kv_cache_k.lower() != "f16" or self.kv_cache_v.lower() != "f16":
            return {
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": self.kv_cache_k,
            }
        return {}

    def llama_server_args(
        self,
        server: Path,
        model: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        alias: str = "jarvis",
        projector: Path | None = None,
    ) -> list[str]:
        effective_fa = self.effective_flash_attn
        cmd = [
            str(server),
            "--model", str(model),
            "--alias", alias,
            "--host", host,
            "--port", str(port),
            "--ctx-size", str(self.context_size),
            "--parallel", "1",
            "--n-gpu-layers", str(self.gpu_layers),
            "--jinja",
            "--no-context-shift",
            "--cache-type-k", self.kv_cache_k,
            "--cache-type-v", self.kv_cache_v,
            "--flash-attn", effective_fa,
            "--reasoning-format", "deepseek",
            "--slots",
        ]
        if self.gpu_layers > 0 and self.backend == "cuda":
            cmd.extend(("--device", "CUDA0"))
        if self.vision_projector_placement == "disabled" or projector is None:
            cmd.append("--no-mmproj")
        else:
            cmd.extend(("--mmproj", str(projector), "--image-max-tokens", "1024"))
            if self.vision_projector_placement == "cpu":
                cmd.append("--no-mmproj-offload")
        return cmd

    def apply_to_config(self, config: Config, *, hardware: HardwareProfile | None = None,
                        workload: WorkloadState | None = None, server_context: int | None = None,
                        lower: bool = False) -> Config:
        """Apply this preset onto config.

        server_context is the context the running model server was started with. When it is given, the
        prompt budget follows the server, not this preset: lower=True lets a smaller preset shrink the
        budget (recovery after a failure), and the budget never grows past the server's context.
        """
        hw = dict(config.hardware)
        hw["gpu_layers"] = self.gpu_layers
        hw["active_profile"] = self.id
        hw["kv_cache_k"] = self.kv_cache_k
        hw["kv_cache_v"] = self.kv_cache_v
        hw["kv_cache_type"] = self.kv_cache_type
        hw["flash_attn"] = self.effective_flash_attn
        hw["ollama_env"] = self.ollama_env()
        hw["model_residency"] = self.model_residency
        hw["vision_projector_placement"] = self.vision_projector_placement

        voice_cfg = dict(config.voice)
        if hardware is not None and workload is not None:
            voice_cfg["cpu_threads"] = self.effective_voice_threads(hardware, workload)
        else:
            voice_cfg["cpu_threads"] = self.voice_cpu_threads
        voice_cfg["residency"] = self.voice_residency

        if server_context is None:
            context_size, prompt_bytes = self.context_size, self.max_prompt_bytes
        elif lower and self.context_size < server_context:
            context_size, prompt_bytes = self.context_size, min(self.max_prompt_bytes,
                                                                dynamic_prompt_bytes(self.context_size))
        else:
            context_size, prompt_bytes = int(server_context), dynamic_prompt_bytes(server_context)

        # Ensure every mode's max_tokens remains strictly smaller than context_size.
        modes = {}
        for name, mode_cfg in config.modes.items():
            capped = min(mode_cfg.max_tokens, max(128, context_size // 4))
            modes[name] = replace(mode_cfg, max_tokens=capped)

        return replace(
            config,
            context=context_size,
            max_prompt_bytes=prompt_bytes,
            modes=modes,
            hardware=hw,
            voice=voice_cfg,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["supported_backends"] = list(self.supported_backends)
        data["kv_cache_type"] = self.kv_cache_type
        data["effective_flash_attn"] = self.effective_flash_attn
        data["ollama_env"] = self.ollama_env()
        return data


# Validated profiles selectable by the Resource Governor.
# Only profiles with verified zero-degradation (or explicitly accepted/documented)
# quality impact are marked validated=True.
DEFAULT_VALIDATED_PROFILES: tuple[RuntimeProfile, ...] = (
    RuntimeProfile(
        id="gpu_12gb_vision_gpu_8k",
        label="High-VRAM GPU (12+ GB) · Q4_K_M · 8K · GPU Projector",
        backend="cuda",
        quant="Q4_K_M",
        context_size=8192,
        max_prompt_bytes=21600,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="auto",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="gpu",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=11_500,
        min_free_vram_mib=9_200,
        min_ram_mib=12_288,
        min_available_ram_mib=2_048,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=True,
        supports_long_context=True,
        priority=100,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="Full GPU offload + FP16 KV cache + GPU vision projector for 12+ GB VRAM GPUs.",
    ),
    RuntimeProfile(
        id="gpu_8gb_balanced_4k",
        label="RTX 4060 / 8 GB VRAM · Q4_K_M · 4K · Text Resident",
        backend="cuda",
        quant="Q4_K_M",
        context_size=4096,
        max_prompt_bytes=10800,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="auto",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_500,
        min_free_vram_mib=5_600,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=False,
        priority=85,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="Primary 8 GB laptop text profile: Q4_K_M full offload, FP16 KV, FA auto, projector off.",
    ),
    RuntimeProfile(
        id="gpu_8gb_deep_16k",
        label="RTX 4060 / 8 GB VRAM · Q4_K_M · 16K · Q8_0 KV + FA On",
        backend="cuda",
        quant="Q4_K_M",
        context_size=16384,
        max_prompt_bytes=dynamic_prompt_bytes(16384),
        kv_cache_k="q8_0",
        kv_cache_v="q8_0",
        flash_attn="on",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_500,
        min_free_vram_mib=6_000,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=True,
        priority=84,
        validated=True,
        validation_source="qwen35_hybrid_kv_q8_profile",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="8 GB deep-context profile leveraging Qwen 3.5 9B hybrid attention with Q8_0 KV cache and FA on.",
    ),
    RuntimeProfile(
        id="gpu_8gb_extended_12k",
        label="RTX 4060 / 8 GB VRAM · Q4_K_M · 12K · Q8_0 KV + FA On",
        backend="cuda",
        quant="Q4_K_M",
        context_size=12288,
        max_prompt_bytes=dynamic_prompt_bytes(12288),
        kv_cache_k="q8_0",
        kv_cache_v="q8_0",
        flash_attn="on",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_500,
        min_free_vram_mib=5_600,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=True,
        priority=82,
        validated=True,
        validation_source="qwen35_hybrid_kv_q8_profile",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="8 GB extended-context profile leveraging Qwen 3.5 9B hybrid attention with Q8_0 KV cache and FA on.",
    ),
    RuntimeProfile(
        id="gpu_8gb_iq4xs_4k",
        label="8 GB VRAM (Tight Headroom) · IQ4_XS · 4K · Text Resident",
        backend="cuda",
        quant="IQ4_XS",
        context_size=4096,
        max_prompt_bytes=10800,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="auto",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=6_500,
        min_free_vram_mib=4_600,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=False,
        priority=75,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="Fallback 8 GB profile when desktop load reduces free VRAM below 5.6 GiB (~0.51 GB lighter weights).",
    ),
    RuntimeProfile(
        id="gpu_8gb_vision_cpu_4k",
        label="8 GB VRAM · IQ4_XS · 4K · Vision CPU Projector",
        backend="cuda",
        quant="IQ4_XS",
        context_size=4096,
        max_prompt_bytes=10800,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="auto",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="cpu",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=6_500,
        min_free_vram_mib=4_600,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=True,
        supports_long_context=False,
        priority=70,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="8 GB vision profile keeping mmproj on CPU (--no-mmproj-offload) to preserve VRAM headroom.",
    ),
    RuntimeProfile(
        id="gpu_4gb_hybrid_4k",
        label="4 GB VRAM Hybrid · IQ4_XS · 4K · Partial GPU Offload",
        backend="cuda",
        quant="IQ4_XS",
        context_size=4096,
        max_prompt_bytes=10800,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="auto",
        gpu_layers=18,
        model_residency="resident",
        vision_projector_placement="cpu",
        voice_cpu_threads=3,
        voice_residency="resident",
        min_vram_mib=3_500,
        min_free_vram_mib=2_400,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=True,
        supports_long_context=False,
        priority=50,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="Portable 4 GB VRAM hybrid profile: partial layer offload (18 layers) + CPU projector.",
    ),
    RuntimeProfile(
        id="cpu_only_portable_4k",
        label="CPU-Only Portable · IQ4_XS · 4K · On-Demand",
        backend="cpu",
        quant="IQ4_XS",
        context_size=4096,
        max_prompt_bytes=10800,
        kv_cache_k="f16",
        kv_cache_v="f16",
        flash_attn="off",
        gpu_layers=0,
        model_residency="ondemand",
        vision_projector_placement="cpu",
        voice_cpu_threads=2,
        voice_residency="ondemand",
        min_vram_mib=0,
        min_free_vram_mib=0,
        min_ram_mib=4_096,
        min_available_ram_mib=512,
        supported_backends=("cpu",),
        supports_vision=True,
        supports_long_context=False,
        priority=10,
        validated=True,
        validation_source="phase11a_validated_baseline",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="Portable CPU-only fallback: 0 GPU layers, FA off, 2 voice threads to avoid CPU contention.",
    ),
)

# Experimental optimization candidates that MUST NOT be selected by the governor
# until live held-out answer-quality benchmarks validate their quality delta.
CANDIDATE_OPTIMIZATION_PROFILES: tuple[RuntimeProfile, ...] = (
    RuntimeProfile(
        id="gpu_8gb_q8kv_8k_candidate",
        label="8 GB VRAM Candidate · Q4_K_M · 8K · Q8_0 KV + FA On",
        backend="cuda",
        quant="Q4_K_M",
        context_size=8192,
        max_prompt_bytes=21600,
        kv_cache_k="q8_0",
        kv_cache_v="q8_0",
        flash_attn="on",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_500,
        min_free_vram_mib=5_400,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=True,
        priority=90,
        validated=False,
        validation_source="pending_live_quality_gate",
        quality_delta_pp=None,
        quality_delta_documented=False,
        notes="Requires live Qwen 3.5 9B held-out quality & VRAM validation before promotion.",
    ),
    RuntimeProfile(
        id="gpu_8gb_q4kv_8k_candidate",
        label="8 GB VRAM Candidate · IQ4_XS · 8K · Q4_0 KV + FA On",
        backend="cuda",
        quant="IQ4_XS",
        context_size=8192,
        max_prompt_bytes=21600,
        kv_cache_k="q4_0",
        kv_cache_v="q4_0",
        flash_attn="on",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_000,
        min_free_vram_mib=4_800,
        min_ram_mib=8_192,
        min_available_ram_mib=1_536,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=True,
        priority=88,
        validated=False,
        validation_source="pending_live_quality_gate",
        quality_delta_pp=None,
        quality_delta_documented=False,
        notes="Aggressive Q4_0 KV cache quantization; blocked until held-out recall quality delta is measured.",
    ),
)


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
        self._auxiliary_models: dict[str, Any] = {}
        # Context of the model server the model switcher started; None while no switcher manages one.
        self._server_context: int | None = None
        self._active_profile: RuntimeProfile = self.select_profile(self._hardware, self._workload)

    def register_auxiliary_model(self, slot: str, model: Any | None) -> None:
        """Register an optional CPU-only auxiliary model slot (e.g. 'system_one')."""
        with self._lock:
            if model is None:
                self._auxiliary_models.pop(slot, None)
            else:
                self._auxiliary_models[slot] = model

    def register_system_one(self, classifier: Any | None) -> None:
        """Register or clear the optional CPU-only System One classifier slot."""
        self.register_auxiliary_model("system_one", classifier)

    @property
    def system_one(self) -> Any | None:
        with self._lock:
            return self._auxiliary_models.get("system_one")

    def unload_auxiliary_under_pressure(self, *, available_ram_mib: int | None = None) -> list[str]:
        """Unload registered auxiliary CPU models when RAM is tight or after an OOM failure."""
        with self._lock:
            items = list(self._auxiliary_models.items())
            ram_avail = (
                available_ram_mib
                if available_ram_mib is not None
                else (self._hardware.ram_available_mib if self._hardware.ram_available_mib > 0 else None)
            )
        unloaded: list[str] = []
        for slot, model in items:
            try:
                fn = getattr(model, "unload_for_memory_pressure", None)
                if callable(fn):
                    if fn(available_ram_mib=ram_avail):
                        unloaded.append(slot)
                elif hasattr(model, "unload") and callable(model.unload):
                    if model.unload():
                        unloaded.append(slot)
            except Exception:
                pass
        return unloaded

    def check_auxiliary_idle_unload(self, *, now: float | None = None) -> list[str]:
        """Unload idle auxiliary CPU models between turns."""
        with self._lock:
            if self._active_turns:
                return []
            items = list(self._auxiliary_models.items())
        unloaded: list[str] = []
        for slot, model in items:
            try:
                fn = getattr(model, "unload_if_idle", None)
                if callable(fn) and fn(now=now):
                    unloaded.append(slot)
            except Exception:
                pass
        return unloaded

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

    def profile_by_id(self, profile_id: str) -> RuntimeProfile | None:
        with self._lock:
            for p in self._profiles:
                if p.id == profile_id:
                    return p
            return None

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
        return datetime.now(timezone.utc).isoformat()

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

    def apply_advanced_overrides(
        self,
        *,
        context_size: int | None = None,
        gpu_layers: int | None = None,
        kv_cache_k: str | None = None,
        kv_cache_v: str | None = None,
        flash_attn: str | None = None,
        voice_cpu_threads: int | None = None,
        vision_projector_placement: str | None = None,
        model_residency: str | None = None,
        reason: str = "advanced_override",
    ) -> GovernorDecision:
        """Apply bounded advanced engine overrides (strictly deferred if a turn is active)."""
        with self._lock:
            base = self._pending_profile or self._active_profile
            next_ctx = base.context_size if context_size is None else int(context_size)
            next_layers = base.gpu_layers if gpu_layers is None else int(gpu_layers)
            next_kv_k = base.kv_cache_k if kv_cache_k is None else str(kv_cache_k)
            next_kv_v = base.kv_cache_v if kv_cache_v is None else str(kv_cache_v)
            next_fa = base.flash_attn if flash_attn is None else str(flash_attn)
            next_voice_threads = base.voice_cpu_threads if voice_cpu_threads is None else int(voice_cpu_threads)
            next_proj = base.vision_projector_placement if vision_projector_placement is None else str(vision_projector_placement)
            next_residency = base.model_residency if model_residency is None else str(model_residency)

            if not (1024 <= next_ctx <= 32768):
                raise JarvisError("Context size must be between 1024 and 32768 tokens.")
            if not (0 <= next_layers <= 256):
                raise JarvisError("GPU layers must be between 0 and 256.")
            if next_kv_k not in {"f16", "q8_0", "q4_0"} or next_kv_v not in {"f16", "q8_0", "q4_0"}:
                raise JarvisError("KV cache precision must be one of f16, q8_0, or q4_0.")
            if next_fa not in {"auto", "on", "off"}:
                raise JarvisError("Flash attention must be one of auto, on, or off.")
            if next_kv_v.lower() != "f16" and next_fa != "on":
                # Quantized V-cache requires flash attention ON to prevent silent f16 fallback.
                next_fa = "on"
            if not (1 <= next_voice_threads <= max(1, self._hardware.cpu_count)):
                raise JarvisError(f"Voice CPU threads must be between 1 and {max(1, self._hardware.cpu_count)}.")
            if next_proj not in {"disabled", "cpu", "gpu"}:
                raise JarvisError("Vision projector placement must be disabled, cpu, or gpu.")
            if next_residency not in {"resident", "ondemand"}:
                raise JarvisError("Model residency must be resident or ondemand.")

            next_backend = "cpu" if next_layers == 0 else (
                self._hardware.preferred_backend if self._hardware.preferred_backend != "cpu" else base.backend
            )
            next_prompt_bytes = max(4096, int(round(next_ctx * 2.65)))
            base_id = base.id[:-len(":custom")] if base.id.endswith(":custom") else base.id
            tuned = replace(
                base,
                id=f"{base_id}:custom",
                label=f"{base.label.split(' (Custom)')[0]} (Custom)",
                backend=next_backend,
                context_size=next_ctx,
                max_prompt_bytes=next_prompt_bytes,
                kv_cache_k=next_kv_k,
                kv_cache_v=next_kv_v,
                flash_attn=next_fa,
                gpu_layers=next_layers,
                model_residency=next_residency,
                vision_projector_placement=next_proj,
                voice_cpu_threads=next_voice_threads,
                supports_vision=(next_proj != "disabled"),
                supports_long_context=(next_ctx >= 8192),
                validated=True,
                validation_source="user_override",
            )
            self._custom_override_active = True
            return self._schedule_or_apply_locked(tuned, reason)

    def restore_known_good_defaults(
        self,
        *,
        reprobe: bool = False,
        reason: str = "restore_known_good_defaults",
    ) -> GovernorDecision:
        """Clear manual presets, custom overrides, and failure exclusions, returning to known-good defaults."""
        with self._lock:
            if reprobe:
                self._hardware = self._probe_fn()
            self._manual_profile_id = None
            self._custom_override_active = False
            self._failed_profile_ids.clear()
            self._workload = WorkloadState()
            target = self.select_profile(self._hardware, self._workload)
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
        if failure_code == "ram_oom":
            self.unload_auxiliary_under_pressure(available_ram_mib=0)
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
        if not self._active_turns:
            self.check_auxiliary_idle_unload()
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
            aux_status: dict[str, Any] = {}
            for slot, model in self._auxiliary_models.items():
                if hasattr(model, "status") and callable(model.status):
                    try:
                        aux_status[slot] = model.status()
                    except Exception:
                        aux_status[slot] = {"status": "unavailable"}
                else:
                    aux_status[slot] = {"status": "registered"}
            system_one_status = aux_status.get("system_one", {"status": "unavailable", "available": False, "loaded": False})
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
                "system_one": system_one_status,
                "auxiliary_models": aux_status,
            }
