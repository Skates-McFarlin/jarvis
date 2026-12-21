"""Validated runtime hardware profiles and shared governor helpers.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import threading
from typing import Any

from .config import Config
from .hardware_probe import HardwareProfile


def is_governor_preempted(governor: Any, cancel: threading.Event | None) -> bool:
    """Return True when a background task should yield to cancellation or an active user turn."""
    if cancel is not None and cancel.is_set():
        return True
    if governor is not None and governor.is_turn_active:
        return True
    return False


def governor_llm_scope(governor: Any, step_id: str) -> Any:
    """Enter the governor turn scope for a background LLM step, or a no-op context if absent."""
    if governor is None:
        return nullcontext(None)
    return governor.turn_scope(turn_id=step_id)


def sync_governor_between_turns(governor: Any, config: Config, runtime: Any) -> Config:
    """Apply any deferred profile switch while idle and sync config + runtime."""
    if governor is None or governor.is_turn_active:
        return config
    governor.apply_pending_if_idle()
    updated = governor.config_for(config)
    governor.apply_to_runtime(runtime)
    return updated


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
            "--no-slots",  # On by default. It reports on prompts being processed.
            "--no-webui",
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
        The hardware settings then belong to the model the switcher loaded, so they are left alone.
        """
        hw = dict(config.hardware)
        if server_context is None:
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
        id="gpu_8gb_ram32gb_32k",
        label="32 GB RAM + 8 GB VRAM · Q4_K_M · 32K · Q8_0 KV + FA On",
        backend="cuda",
        quant="Q4_K_M",
        context_size=32768,
        max_prompt_bytes=dynamic_prompt_bytes(32768),
        kv_cache_k="q8_0",
        kv_cache_v="q8_0",
        flash_attn="on",
        gpu_layers=99,
        model_residency="resident",
        vision_projector_placement="disabled",
        voice_cpu_threads=4,
        voice_residency="resident",
        min_vram_mib=7_500,
        min_free_vram_mib=5_800,
        min_ram_mib=28_672,
        min_available_ram_mib=12_288,
        supported_backends=("cuda", "rocm", "metal", "vulkan"),
        supports_vision=False,
        supports_long_context=True,
        priority=86,
        validated=True,
        validation_source="ram32gb_32k_moe_profile",
        quality_delta_pp=0.0,
        quality_delta_documented=True,
        notes="32 GB RAM + 8+ GB VRAM profile supporting 32K context and hybrid CPU-offloaded MoE models without 16K capping.",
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


