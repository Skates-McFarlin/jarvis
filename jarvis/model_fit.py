"""Deterministic pre-load GPU VRAM and system RAM memory-fit estimator.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

from .hardware_probe import HardwareProfile
from .model_profiles import ModelProfile, ModelTuningConfig

_KV_TYPE_MULTIPLIER: dict[str, float] = {
    "f16": 1.0,
    "q8_0": 0.53,
    "q4_0": 0.28,
}

# GPU compute buffer plus driver overhead. llama.cpp reported compute buffers of 112 MiB (Ornith 1.0
# 9B, 8K context, ubatch 512) and 193 MiB (MiniCPM5, 24K, ubatch 256) on CUDA with flash attention,
# and nvidia-smi showed 27-50 MiB more in use than llama.cpp's own total. Above ubatch 512 it grows by
# about 0.6 MiB per token of ubatch: Qwen 4 35B-A3B at 64K used 507 MiB more VRAM at ubatch 1024 than at
# 256, and 1102 MiB more at 2048. The factor without flash attention is an assumption, not measured.
_GPU_COMPUTE_MIB = 256
_GPU_COMPUTE_MIB_PER_UBATCH = 0.6
# What the model's built-in speculative decoding (MTP) adds: a second context with its own cache and buffers. Fitted to
# six loads of Qwen 4 35B-A3B at 32K and 64K, which took 0.2 to 0.95 GiB more than the estimate without it.
_MTP_MIB, _MTP_KV_SHARE = 450, 0.5
_NO_FLASH_ATTN_COMPUTE_FACTOR = 2.0

# A load estimated above this share of the GPU's total VRAM cannot fit even with nothing else on the card.
_VRAM_TOTAL_LIMIT = 0.96


@dataclass(frozen=True)
class MemoryFitEstimate:
    """Pre-load VRAM and System RAM footprint estimate against live probed headroom."""

    model_id: str
    estimated_vram_mib: int
    estimated_ram_mib: int
    weights_vram_mib: int
    weights_ram_mib: int
    kv_vram_mib: int
    kv_ram_mib: int
    mmproj_vram_mib: int
    mmproj_ram_mib: int
    compute_vram_mib: int
    compute_ram_mib: int
    probed_vram_free_mib: int
    probed_vram_total_mib: int
    probed_ram_available_mib: int
    probed_ram_total_mib: int
    vram_headroom_mib: int
    ram_headroom_mib: int
    vram_status: str  # "ok" | "tight" | "oom_risk" | "cpu_only"
    ram_status: str  # "ok" | "tight" | "swap_risk" | "oom_risk"
    overall_status: str  # "ok" | "warning" | "oom_risk"
    warnings: tuple[str, ...] = ()

    @property
    def exceeds_capacity(self) -> bool:
        """True when the load is over the hardware's total size, so freeing memory first cannot help."""
        if self.ram_status == "oom_risk":
            return True
        return (
            self.vram_status == "oom_risk"
            and self.probed_vram_total_mib > 0
            and self.estimated_vram_mib > int(self.probed_vram_total_mib * _VRAM_TOTAL_LIMIT)
        )

    def over_limit_message(self, model_name: str) -> str:
        """One sentence for the user on why a load of model_name was not started."""
        if self.vram_status == "oom_risk":
            what, need = "VRAM", self.estimated_vram_mib
            over_total = self.probed_vram_total_mib > 0 and need > int(
                self.probed_vram_total_mib * _VRAM_TOTAL_LIMIT
            )
            if over_total:
                have = f"the GPU has {self.probed_vram_total_mib / 1024.0:.1f} GiB"
            else:
                have = f"only {self.probed_vram_free_mib / 1024.0:.1f} GiB is free"
        else:
            what, need = "RAM", self.estimated_ram_mib
            have = f"the machine has {self.probed_ram_total_mib / 1024.0:.1f} GiB"
        return (
            f"{model_name} needs about {need / 1024.0:.1f} GiB of {what} with these settings, "
            f"but {have}. "
            "Lower the context size or GPU layers, or offload MoE experts to the CPU."
        )

    def summary_text(self) -> str:
        vram_est = f"{self.estimated_vram_mib / 1024.0:.2f} GiB"
        vram_avail = f"{self.probed_vram_free_mib / 1024.0:.2f} GiB"
        ram_est = f"{self.estimated_ram_mib / 1024.0:.2f} GiB"
        ram_avail = f"{self.probed_ram_available_mib / 1024.0:.2f} GiB"
        return (
            f"Est. VRAM: {vram_est} / {vram_avail} free · "
            f"Est. RAM: {ram_est} / {ram_avail} avail"
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def _resolve_file_size_mib(path_str: str | None, fallback_mib: int) -> int:
    if path_str:
        try:
            p = Path(path_str)
            if p.is_file():
                size = p.stat().st_size
                if size > 0:
                    return max(1, int(math.ceil(size / (1024 * 1024))))
        except OSError:
            pass
    return max(0, int(fallback_mib))


def estimate_memory_fit(
    profile: ModelProfile,
    hardware: HardwareProfile,
    *,
    tuning: ModelTuningConfig | None = None,
    vision_active: bool = False,
) -> MemoryFitEstimate:
    """Deterministically estimate GPU VRAM and System RAM usage against probed hardware headroom."""
    t = tuning or profile.tuning
    weights_mib = _resolve_file_size_mib(profile.gguf_path, profile.estimated_weights_mib)
    mmproj_mib = (
        _resolve_file_size_mib(profile.mmproj_path, profile.estimated_mmproj_mib)
        if profile.mmproj_path and profile.capabilities.vision
        else 0
    )

    use_gpu = bool(hardware.has_gpu and t.gpu_layers > 0)
    total_layers = max(1, profile.total_layers)
    gpu_layer_frac = min(1.0, max(0, t.gpu_layers) / total_layers) if use_gpu else 0.0

    # 1. Model weight placement (Dense vs. MoE). The token embedding table stays in RAM whatever -ngl says.
    resident_mib = min(weights_mib, max(0, profile.cpu_resident_weights_mib))
    if profile.is_moe:
        shared_frac = max(0.05, min(0.95, profile.shared_weight_fraction))
        shared_mib = max(0.0, weights_mib * shared_frac - resident_mib)
        experts_mib = weights_mib * (1.0 - shared_frac)

        shared_vram = shared_mib * gpu_layer_frac
        shared_ram = shared_mib * (1.0 - gpu_layer_frac)

        if not use_gpu:
            experts_vram = 0.0
            experts_ram = experts_mib
        elif t.moe_cpu_offload_all:
            experts_vram = 0.0
            experts_ram = experts_mib
        elif t.moe_cpu_offload_layers > 0:
            moe_total = max(1, profile.moe_layers or total_layers)
            # --n-cpu-moe N counts blocks from the first, and leading dense blocks have no experts to move.
            leading_dense = max(0, total_layers - moe_total)
            cpu_moe_layers = max(0, t.moe_cpu_offload_layers - leading_dense)
            cpu_expert_frac = min(1.0, cpu_moe_layers / moe_total)
            gpu_expert_frac = max(0.0, (1.0 - cpu_expert_frac) * gpu_layer_frac)
            experts_vram = experts_mib * gpu_expert_frac
            experts_ram = experts_mib * (1.0 - gpu_expert_frac)
        else:
            experts_vram = experts_mib * gpu_layer_frac
            experts_ram = experts_mib * (1.0 - gpu_layer_frac)

        weights_vram_mib = int(round(shared_vram + experts_vram))
        weights_ram_mib = int(round(shared_ram + experts_ram + resident_mib))
    else:
        layer_weights_mib = weights_mib - resident_mib
        weights_vram_mib = int(round(layer_weights_mib * gpu_layer_frac))
        weights_ram_mib = int(round(layer_weights_mib * (1.0 - gpu_layer_frac) + resident_mib))

    # When mmap is disabled, llama.cpp buffers weights in RAM before/during transfer.
    if not t.use_mmap and weights_vram_mib > 0:
        weights_ram_mib += int(round(weights_vram_mib * 0.25))

    # 2. KV cache footprint
    k_mult = _KV_TYPE_MULTIPLIER.get(t.kv_cache_k, 1.0)
    v_mult = _KV_TYPE_MULTIPLIER.get(t.kv_cache_v, 1.0)
    avg_kv_mult = (k_mult + v_mult) / 2.0
    kv_total_mib = int(
        math.ceil((profile.kv_bytes_per_token_f16 * t.context_length * avg_kv_mult) / (1024 * 1024))
    )
    kv_total_mib += max(0, profile.recurrent_state_mib)
    if use_gpu:
        kv_vram_mib = int(round(kv_total_mib * gpu_layer_frac))
        kv_ram_mib = kv_total_mib - kv_vram_mib
    else:
        kv_vram_mib = 0
        kv_ram_mib = kv_total_mib

    # 3. Multimodal projector (mmproj) placement
    mmproj_loaded = (
        mmproj_mib > 0
        and (
            t.mmproj_placement in {"gpu", "cpu"}
            or (t.mmproj_placement == "ondemand" and vision_active)
        )
    )
    if not mmproj_loaded:
        mmproj_vram_mib = 0
        mmproj_ram_mib = 0
    elif t.mmproj_placement == "gpu" and use_gpu:
        mmproj_vram_mib = mmproj_mib
        mmproj_ram_mib = 0
    else:
        mmproj_vram_mib = 0
        mmproj_ram_mib = mmproj_mib

    # 4. Compute / scratch / CUDA context overhead
    fa_factor = 0.75 if t.flash_attn == "on" else (0.90 if t.flash_attn == "auto" else 1.15)
    batch_factor = max(0.5, (t.batch_size / 512.0) * 0.65 + (t.ubatch_size / 512.0) * 0.35)
    base_compute_mib = int(round((180 + profile.active_params_b * 28.0) * fa_factor * batch_factor))
    if use_gpu:
        compute_vram_mib = int(round(
            (_GPU_COMPUTE_MIB + _GPU_COMPUTE_MIB_PER_UBATCH * max(0, t.ubatch_size - 512))
            * (_NO_FLASH_ATTN_COMPUTE_FACTOR if t.flash_attn == "off" else 1.0)
        ))
        if t.spec_type == "draft-mtp":
            compute_vram_mib += int(_MTP_MIB + _MTP_KV_SHARE * kv_vram_mib)
        compute_ram_mib = 280 + (120 if weights_ram_mib > 0 else 0)
    else:
        compute_vram_mib = 0
        compute_ram_mib = base_compute_mib + 320

    est_vram = weights_vram_mib + kv_vram_mib + mmproj_vram_mib + compute_vram_mib
    est_ram = weights_ram_mib + kv_ram_mib + mmproj_ram_mib + compute_ram_mib

    probed_vram_free = max(0, int(hardware.free_vram_mib))
    probed_vram_total = max(0, int(hardware.total_vram_mib))
    probed_ram_avail = max(0, int(hardware.ram_available_mib))
    probed_ram_total = max(0, int(hardware.ram_total_mib))

    vram_headroom = probed_vram_free - est_vram
    ram_headroom = probed_ram_avail - est_ram

    warnings: list[str] = []

    # Dynamic VRAM status (relative to live probed VRAM — zero hardcoded ceilings).
    if not use_gpu:
        vram_status = "cpu_only"
    elif probed_vram_total > 0 and est_vram > int(probed_vram_total * _VRAM_TOTAL_LIMIT):
        vram_status = "oom_risk"
        warnings.append(
            f"Estimated VRAM ({est_vram} MiB) exceeds total GPU VRAM ({probed_vram_total} MiB). "
            "Reduce GPU layers, offload MoE experts to CPU, or move mmproj to CPU."
        )
    elif probed_vram_free > 0 and est_vram > probed_vram_free:
        vram_status = "oom_risk"
        warnings.append(
            f"Estimated VRAM ({est_vram} MiB) exceeds live free VRAM ({probed_vram_free} MiB). "
            "Risk of CUDA/GPU OOM during load."
        )
    elif probed_vram_free > 0 and vram_headroom < max(256, int(probed_vram_free * 0.08)):
        vram_status = "tight"
        warnings.append(
            f"VRAM headroom is tight ({vram_headroom} MiB remaining of {probed_vram_free} MiB free)."
        )
    else:
        vram_status = "ok"

    # Dynamic System RAM status (relative to live probed RAM — zero hardcoded ceilings).
    if probed_ram_total > 0 and est_ram > int(probed_ram_total * 0.92):
        ram_status = "oom_risk"
        warnings.append(
            f"Estimated RAM ({est_ram} MiB) exceeds safe system RAM capacity ({probed_ram_total} MiB total). "
            "High risk of severe swapping or OS OOM killer."
        )
    elif probed_ram_avail > 0 and est_ram > probed_ram_avail:
        ram_status = "swap_risk"
        warnings.append(
            f"Estimated RAM ({est_ram} MiB) exceeds currently available RAM ({probed_ram_avail} MiB). "
            "May trigger OS paging/swapping and slow token generation."
        )
    elif probed_ram_avail > 0 and ram_headroom < max(512, int(probed_ram_avail * 0.10)):
        ram_status = "tight"
        warnings.append(
            f"System RAM headroom is tight ({ram_headroom} MiB remaining of {probed_ram_avail} MiB available)."
        )
    else:
        ram_status = "ok"

    if vram_status == "oom_risk" or ram_status == "oom_risk":
        overall = "oom_risk"
    elif vram_status == "tight" or ram_status in {"tight", "swap_risk"}:
        overall = "warning"
    else:
        overall = "ok"

    return MemoryFitEstimate(
        model_id=profile.id,
        estimated_vram_mib=est_vram,
        estimated_ram_mib=est_ram,
        weights_vram_mib=weights_vram_mib,
        weights_ram_mib=weights_ram_mib,
        kv_vram_mib=kv_vram_mib,
        kv_ram_mib=kv_ram_mib,
        mmproj_vram_mib=mmproj_vram_mib,
        mmproj_ram_mib=mmproj_ram_mib,
        compute_vram_mib=compute_vram_mib,
        compute_ram_mib=compute_ram_mib,
        probed_vram_free_mib=probed_vram_free,
        probed_vram_total_mib=probed_vram_total,
        probed_ram_available_mib=probed_ram_avail,
        probed_ram_total_mib=probed_ram_total,
        vram_headroom_mib=vram_headroom,
        ram_headroom_mib=ram_headroom,
        vram_status=vram_status,
        ram_status=ram_status,
        overall_status=overall,
        warnings=tuple(warnings),
    )

