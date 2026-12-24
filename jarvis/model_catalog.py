"""Built-in model catalog defaults and local GGUF / llama-server discovery.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
from typing import Sequence

from .hardware_probe import HardwareProfile
from .model_profiles import (
    MODEL_ID_GEMMA_26B_MOE,
    MODEL_ID_MINICPM_15B_MOE,
    MODEL_ID_QWEN4_35B_MOE,
    MODEL_ID_QWEN_35B_MOE,
    MODEL_ID_QWEN_9B,
    ModelCapabilities,
    ModelProfile,
    ModelTuningConfig,
    SamplingDefaults,
    _QWEN35_35B_KV_BYTES_PER_TOKEN_F16,
    _QWEN35_9B_KV_BYTES_PER_TOKEN_F16,
    _QWEN4_35B_KV_BYTES_PER_TOKEN_F16,
)


def _recommended_cpu_threads(hardware: HardwareProfile) -> int:
    """Choose sensible CPU thread count from probed logical cores without oversubscribing."""
    cores = max(1, int(hardware.cpu_count))
    if cores <= 4:
        return max(1, cores - 1) if cores > 1 else 1
    return max(2, min(cores - 2, cores // 2 + 2))


def _vram_budget_mib(hardware: HardwareProfile) -> int:
    """Compute usable GPU VRAM budget for resting profile defaults.

    Uses total GPU VRAM (with 12% desktop headroom) rather than live free VRAM so
    seeding a profile while another model is already loaded does not lock in tiny
    GPU layer counts. Pre-load live-VRAM safety is checked by estimate_memory_fit().
    """
    if not hardware.has_gpu or hardware.preferred_backend == "cpu":
        return 0
    return int(hardware.total_vram_mib * 0.88)


# Facts about a built-in model's file that the memory estimate uses. Unlike tuning, they are not
# the user's to change, so saved profiles take them from the current build.
_MODEL_SHAPE_FIELDS = (
    "total_params_b",
    "active_params_b",
    "total_layers",
    "moe_layers",
    "estimated_weights_mib",
    "estimated_mmproj_mib",
    "kv_bytes_per_token_f16",
    "shared_weight_fraction",
    "cpu_resident_weights_mib",
    "recurrent_state_mib",
    "harness_tier",
)


def superseded_tuning(saved: ModelProfile, default: ModelProfile) -> bool:
    """Whether a saved profile still has the untouched defaults of an earlier build."""
    if saved.id != MODEL_ID_QWEN4_35B_MOE or saved.tuning == default.tuning:
        return False
    context = min(default.tuning.context_length, 32768)
    return saved.tuning == replace(default.tuning, context_length=context, moe_cpu_offload_layers=36,
                                   batch_size=512, ubatch_size=256)


def build_default_model_profiles(hardware: HardwareProfile) -> tuple[ModelProfile, ...]:
    """Generate the built-in model profile templates dynamically tuned to probed hardware."""
    vram_budget = _vram_budget_mib(hardware)
    has_gpu = vram_budget > 0
    threads = _recommended_cpu_threads(hardware)
    fa_default = "auto" if has_gpu else "off"

    # 1. Qwen 3.5 9B (dense daily driver, 100% VRAM when GPU budget allows)
    qwen_weights = 5500
    # The layer count, cache size, embedding and recurrent-state figures were not read from the Qwen
    # file: they are assumed equal to Ornith 1.0 9B, which has the same qwen35 architecture.
    qwen_layers = 32
    if not has_gpu:
        qwen_ngl = 0
        qwen_ctx = 8192 if hardware.ram_available_mib >= 8192 else 4096
        qwen_kv, qwen_mmproj = "q8_0", "cpu"
    elif vram_budget >= qwen_weights + 3200:
        qwen_ngl, qwen_ctx, qwen_kv, qwen_mmproj = 99, 16384, "q8_0", "gpu"
    elif vram_budget >= qwen_weights + 700:
        qwen_ngl, qwen_ctx, qwen_kv, qwen_mmproj = 99, 8192, "q8_0", "disabled"
    else:
        frac = max(0.0, (vram_budget - 600) / max(1, qwen_weights))
        qwen_ngl = max(0, min(qwen_layers, int(qwen_layers * frac)))
        qwen_ctx, qwen_kv, qwen_mmproj = 8192, "q8_0", "cpu"

    qwen = ModelProfile(
        id=MODEL_ID_QWEN_9B,
        name="Qwen 3.5 9B",
        gguf_path="Qwen3.5-9B-Q4_K_M.gguf",
        mmproj_path="mmproj-F16.gguf",
        architecture="dense",
        capabilities=ModelCapabilities(vision=True, audio=False, tool_calling=True, thinking_mode=True),
        max_context_limit=32768,
        sampling=SamplingDefaults(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_tokens=512,
            thinking_temperature=1.0,
            thinking_top_p=0.95,
            thinking_top_k=20,
            thinking_max_tokens=4096,
            chat_template=None,
            reasoning_format="deepseek",
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=qwen_ngl,
            moe_cpu_offload_all=False,
            moe_cpu_offload_layers=0,
            mmproj_placement=qwen_mmproj,
            context_length=qwen_ctx,
            kv_cache_k=qwen_kv,
            kv_cache_v=qwen_kv,
            flash_attn=fa_default,
            batch_size=512,
            ubatch_size=512,
            cpu_threads=threads,
            use_mmap=True,
            thinking_enabled=False,
        ),
        total_params_b=9.0,
        active_params_b=9.0,
        total_layers=qwen_layers,
        moe_layers=0,
        estimated_weights_mib=qwen_weights,
        estimated_mmproj_mib=880,
        kv_bytes_per_token_f16=_QWEN35_9B_KV_BYTES_PER_TOKEN_F16,
        shared_weight_fraction=1.0,
        cpu_resident_weights_mib=546,
        recurrent_state_mib=50,
        description="Dense daily driver (100% VRAM when headroom allows) with tool calling and optional thinking mode.",
        download_repo="unsloth/Qwen3.5-9B-GGUF",
        download_gguf_file="Qwen3.5-9B-Q4_K_M.gguf",
        download_mmproj_file="mmproj-F16.gguf",
    )

    # 0. MiniCPM5-15B-A2.5B MoE (default: 15B total / 2.5B active, hybrid GPU/CPU MoE)
    # Requires llama.cpp b12847 or later.
    minicpm_weights = 8694
    minicpm_layers = 28
    minicpm_moe_layers = 27  # The first layer is dense.
    minicpm_ngl, minicpm_ncmoe, minicpm_cpu_all, minicpm_ctx = 99, 0, False, 24576
    if not has_gpu:
        minicpm_ngl, minicpm_ctx = 0, 8192
    elif vram_budget >= minicpm_weights + 1500:
        minicpm_ctx = 32768
    elif hardware.total_vram_mib >= 8000:
        # Measured on 8 GB VRAM + 16 GB RAM with 24K F16 KV and mmap off:
        # about 5.8 GB VRAM, 4.6 GB RAM and 37 tok/s.
        minicpm_ncmoe = 14
    else:
        minicpm_cpu_all = True

    minicpm_15b_moe = ModelProfile(
        id=MODEL_ID_MINICPM_15B_MOE,
        name="MiniCPM5 15B-A2.5B (MoE)",
        gguf_path="MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        mmproj_path=None,
        architecture="moe",
        capabilities=ModelCapabilities(vision=False, audio=False, tool_calling=True, thinking_mode=True),
        max_context_limit=32768,
        sampling=SamplingDefaults(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_tokens=512,
            thinking_temperature=1.0,
            thinking_top_p=0.95,
            thinking_top_k=40,
            thinking_max_tokens=4096,
            min_p=0.0,
            chat_template=None,
            reasoning_format="deepseek",
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=minicpm_ngl,
            moe_cpu_offload_all=minicpm_cpu_all,
            moe_cpu_offload_layers=minicpm_ncmoe,
            moe_override_mode="flag",
            mmproj_placement="disabled",
            context_length=minicpm_ctx,
            kv_cache_k="f16",
            kv_cache_v="f16",
            flash_attn=fa_default,
            batch_size=512,
            ubatch_size=256,
            cpu_threads=threads,
            # Mapping the file kept GPU-resident weights in RAM too.
            use_mmap=False,
            thinking_enabled=False,
        ),
        total_params_b=15.0,
        active_params_b=2.5,
        total_layers=minicpm_layers,
        moe_layers=minicpm_moe_layers,
        estimated_weights_mib=minicpm_weights,
        estimated_mmproj_mib=0,
        kv_bytes_per_token_f16=28672,
        shared_weight_fraction=0.10,
        cpu_resident_weights_mib=143,  # token_embd.weight in the Q4_K_M GGUF
        description="Default text-only 15B MoE (2.5B active) that shares the work between an 8 GB graphics card and system RAM.",
        download_repo="openbmb/MiniCPM5-15B-A2.5B-GGUF",
        download_gguf_file="MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        download_mmproj_file=None,
        harness_tier="compact",
    )

    # 2b. Qwen 4 35B-A3B MoE (32 GB RAM multimodal flagship: 35B total / 3B active + lazy SSD Engram + built-in MTP)
    # Shard 1 (UD-IQ4_XS) is ~19,567 MiB active weights; Shard 2 (~10,987 MiB IQ4_NL Engram table) streams via
    # --load-mode mmap --lazy-mode on so it stays on SSD rather than consuming resident RAM/VRAM.
    # Measured on RTX 4060 8 GB VRAM + 32 GB RAM (32K Q8_0 KV, lazy mmap, built-in MTP draft-mtp n=2):
    #   --cpu-moe:    ~3.3 GiB VRAM delta, 21.4-27.0 tok/s
    #   --n-cpu-moe 36 (4 GPU expert layers): ~5.2 GiB VRAM delta (1.9 GiB free), 29.35 tok/s, 6/6 Jarvis suite pass
    #   --n-cpu-moe 35 (5 GPU expert layers): ~5.2-6.7 GiB total VRAM (1.2 GiB free), 31.38 tok/s
    #   --n-cpu-moe 32 (8 GPU expert layers): VRAM spillover cliff (12.0 tok/s)
    qwen4_weights = 19567
    qwen4_mmproj = 858
    qwen4_layers = 40
    qwen4_moe_layers = 40
    qwen4_shared_frac = 0.16
    qwen4_cpu_resident = 540
    qwen4_shared_gpu = max(0, int(qwen4_weights * qwen4_shared_frac) - qwen4_cpu_resident)
    qwen4_experts_mib = int(qwen4_weights * (1.0 - qwen4_shared_frac))
    ram_32g_plus = hardware.ram_total_mib >= 28_672
    qwen4_ctx = 32768 if ram_32g_plus else 16384
    qwen4_kv = "q8_0"
    qwen4_batch, qwen4_ubatch = 512, 256
    if not has_gpu:
        qwen4_ngl, qwen4_ncmoe, qwen4_cpu_all = 0, 0, False
        qwen4_mmproj_place = "cpu"
        qwen4_ctx = 16384 if ram_32g_plus else 8192
    elif vram_budget >= qwen4_weights + qwen4_mmproj + 2200:
        qwen4_ngl, qwen4_ncmoe, qwen4_cpu_all = 99, 0, False
        qwen4_mmproj_place = "gpu"
        qwen4_ctx = 65536 if ram_32g_plus else 32768
    elif hardware.total_vram_mib >= 8000 and vram_budget >= 5800:
        if vram_budget >= 9000:
            avail_for_experts = max(0, vram_budget - qwen4_shared_gpu - 2400)
            per_layer_mib = max(1.0, qwen4_experts_mib / qwen4_moe_layers)
            gpu_expert_layers = min(qwen4_moe_layers, int(avail_for_experts // per_layer_mib))
            qwen4_ngl, qwen4_ncmoe, qwen4_cpu_all = 99, max(0, qwen4_moe_layers - gpu_expert_layers), False
        else:
            # Measured on an 8 GB RTX 4060 laptop with 32 GB RAM: ubatch 1024 reads a prompt at about 300 tokens
            # a second against 135 at 256, and writes as fast. 2 expert layers on the GPU instead of 4 pay for its
            # buffer and the 64K cache, for 5.6 GiB of VRAM. 2048 reads faster still but leaves too little VRAM,
            # and makes short follow-ups wait longer because more of the prompt is read again.
            qwen4_ngl, qwen4_ncmoe, qwen4_cpu_all = 99, 38, False
            qwen4_batch, qwen4_ubatch = 1024, 1024
            if ram_32g_plus:
                qwen4_ctx = 65536
        qwen4_mmproj_place = "cpu"
    elif vram_budget >= qwen4_shared_gpu + 1400:
        qwen4_ngl, qwen4_ncmoe, qwen4_cpu_all = 99, 0, True
        qwen4_mmproj_place = "cpu"
    else:
        frac = max(0.0, (vram_budget - 600) / max(1, qwen4_shared_gpu))
        qwen4_ngl = max(0, min(qwen4_layers, int(qwen4_layers * frac)))
        qwen4_ncmoe, qwen4_cpu_all = 0, True
        qwen4_mmproj_place = "cpu"

    qwen4_35b_moe = ModelProfile(
        id=MODEL_ID_QWEN4_35B_MOE,
        name="Qwen 4 35B-A3B (MoE)",
        gguf_path="Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        mmproj_path="Qwen4-35B-A3B/mmproj-F16.gguf",
        architecture="moe",
        capabilities=ModelCapabilities(vision=True, audio=False, tool_calling=True, thinking_mode=True),
        max_context_limit=131072,
        sampling=SamplingDefaults(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_tokens=1024,
            thinking_temperature=1.0,
            thinking_top_p=0.95,
            thinking_top_k=20,
            thinking_max_tokens=4096,
            min_p=0.0,
            chat_template=None,
            reasoning_format="deepseek",
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=qwen4_ngl,
            moe_cpu_offload_all=qwen4_cpu_all,
            moe_cpu_offload_layers=qwen4_ncmoe,
            moe_override_mode="flag",
            mmproj_placement=qwen4_mmproj_place,
            context_length=qwen4_ctx,
            kv_cache_k=qwen4_kv,
            kv_cache_v=qwen4_kv,
            flash_attn="on" if has_gpu else "off",
            batch_size=qwen4_batch,
            ubatch_size=qwen4_ubatch,
            cpu_threads=threads,
            use_mmap=True,
            thinking_enabled=True,
            lazy_mode="on",
            spec_type="draft-mtp",
            spec_draft_n_max=2,
        ),
        total_params_b=35.0,
        active_params_b=3.0,
        total_layers=qwen4_layers,
        moe_layers=qwen4_moe_layers,
        estimated_weights_mib=qwen4_weights,
        estimated_mmproj_mib=qwen4_mmproj,
        kv_bytes_per_token_f16=_QWEN4_35B_KV_BYTES_PER_TOKEN_F16,
        shared_weight_fraction=qwen4_shared_frac,
        cpu_resident_weights_mib=qwen4_cpu_resident,
        recurrent_state_mib=96,
        description=(
            "32 GB RAM multimodal MoE flagship (35B total / 3B active) with lazy SSD Engram streaming, "
            f"built-in MTP speculative decoding, {qwen4_ctx // 1024}K context, and Expanded harness."
        ),
        download_repo="unsloth/Qwen4-35B-A3B-GGUF",
        download_gguf_file="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        download_extra_files=("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",),
        download_mmproj_file="mmproj-F16.gguf",
        harness_tier="expanded",
    )

    # 3. Qwen 3.5 35B-A3B MoE (32 GB RAM bigger-model profile: 35B total / 3B active, hybrid GPU/CPU MoE)
    qwen35_weights = 21500
    qwen35_layers = 40
    qwen35_moe_layers = 40
    qwen35_shared_frac = 0.11
    qwen35_cpu_resident = 540
    qwen35_shared_gpu = max(0, int(qwen35_weights * qwen35_shared_frac) - qwen35_cpu_resident)
    qwen35_experts_mib = int(qwen35_weights * (1.0 - qwen35_shared_frac))
    qwen35_ctx = 32768 if ram_32g_plus else 16384
    qwen35_kv = "q8_0"
    if not has_gpu:
        qwen35_ngl, qwen35_ncmoe, qwen35_cpu_all = 0, 0, False
        qwen35_ctx = 16384 if ram_32g_plus else 8192
    elif vram_budget >= qwen35_weights + 2200:
        qwen35_ngl, qwen35_ncmoe, qwen35_cpu_all = 99, 0, False
        qwen35_ctx = 65536 if ram_32g_plus else 32768
    elif vram_budget >= qwen35_shared_gpu + 1400:
        avail_for_experts = max(0, vram_budget - qwen35_shared_gpu - 1400)
        per_layer_mib = max(1.0, qwen35_experts_mib / qwen35_moe_layers)
        gpu_expert_layers = min(qwen35_moe_layers, int(avail_for_experts // per_layer_mib))
        if gpu_expert_layers <= 0:
            qwen35_ngl, qwen35_ncmoe, qwen35_cpu_all = 99, 0, True
        else:
            qwen35_ngl = 99
            qwen35_ncmoe = max(0, qwen35_moe_layers - gpu_expert_layers)
            qwen35_cpu_all = False
    else:
        frac = max(0.0, (vram_budget - 600) / max(1, qwen35_shared_gpu))
        qwen35_ngl = max(0, min(qwen35_layers, int(qwen35_layers * frac)))
        qwen35_ncmoe, qwen35_cpu_all = 0, True

    qwen_35b_moe = ModelProfile(
        id=MODEL_ID_QWEN_35B_MOE,
        name="Qwen 3.5 35B-A3B (MoE)",
        gguf_path="Qwen3.5-35B-A3B/Qwen3.5-35B-A3B-Q4_K_M.gguf",
        mmproj_path=None,
        architecture="moe",
        capabilities=ModelCapabilities(vision=False, audio=False, tool_calling=True, thinking_mode=True),
        max_context_limit=65536,
        sampling=SamplingDefaults(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_tokens=1024,
            thinking_temperature=1.0,
            thinking_top_p=0.95,
            thinking_top_k=20,
            thinking_max_tokens=4096,
            chat_template=None,
            reasoning_format="deepseek",
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=qwen35_ngl,
            moe_cpu_offload_all=qwen35_cpu_all,
            moe_cpu_offload_layers=qwen35_ncmoe,
            moe_override_mode="flag",
            mmproj_placement="disabled",
            context_length=qwen35_ctx,
            kv_cache_k=qwen35_kv,
            kv_cache_v=qwen35_kv,
            flash_attn="on" if has_gpu else "off",
            batch_size=512,
            ubatch_size=256,
            cpu_threads=threads,
            use_mmap=True,
            thinking_enabled=False,
        ),
        total_params_b=35.0,
        active_params_b=3.0,
        total_layers=qwen35_layers,
        moe_layers=qwen35_moe_layers,
        estimated_weights_mib=qwen35_weights,
        estimated_mmproj_mib=0,
        kv_bytes_per_token_f16=_QWEN35_35B_KV_BYTES_PER_TOKEN_F16,
        shared_weight_fraction=qwen35_shared_frac,
        cpu_resident_weights_mib=qwen35_cpu_resident,
        recurrent_state_mib=72,
        description="32 GB RAM MoE flagship (35B total / 3B active) with 32K context, dynamic CPU expert offload, and Expanded harness.",
        harness_tier="expanded",
    )

    # 4. Gemma 4 26B-A4B MoE (32 GB RAM multimodal MoE: 26B total / 4B active, dynamic GPU/CPU expert split)
    gemma26_weights = 15400
    gemma26_mmproj = 900
    gemma26_layers = 30
    gemma26_moe_layers = 30
    gemma26_shared_frac = 0.20
    gemma26_cpu_resident = 380
    gemma26_shared_gpu = max(0, int(gemma26_weights * gemma26_shared_frac) - gemma26_cpu_resident)
    gemma26_experts_mib = int(gemma26_weights * (1.0 - gemma26_shared_frac))
    g26_ctx = 32768 if ram_32g_plus else 16384
    g26_kv = "q8_0"

    if not has_gpu:
        g26_ngl, g26_cpu_all, g26_cpu_layers = 0, True, 0
        g26_mmproj = "cpu"
        g26_ctx = 16384 if ram_32g_plus else 8192
    elif vram_budget >= gemma26_weights + gemma26_mmproj + 2200:
        g26_ngl, g26_cpu_all, g26_cpu_layers = 99, False, 0
        g26_mmproj = "gpu"
        g26_ctx = 32768
    elif vram_budget >= gemma26_shared_gpu + 1800:
        # Reserve space for 32K Q8_0 KV (~1085 MiB) + compute (~256 MiB) + headroom (~460 MiB).
        avail_for_experts = max(0, vram_budget - gemma26_shared_gpu - 1800)
        per_layer_mib = max(1.0, gemma26_experts_mib / gemma26_moe_layers)
        gpu_expert_layers = min(gemma26_moe_layers, int(avail_for_experts // per_layer_mib))
        if gpu_expert_layers <= 0:
            g26_ngl, g26_cpu_all, g26_cpu_layers = 99, True, 0
        else:
            g26_ngl, g26_cpu_all = 99, False
            g26_cpu_layers = max(0, gemma26_moe_layers - gpu_expert_layers)
        g26_mmproj = "ondemand"
    else:
        frac = max(0.0, (vram_budget - 600) / max(1, gemma26_shared_gpu))
        g26_ngl = max(0, min(gemma26_layers, int(gemma26_layers * frac)))
        g26_cpu_all, g26_cpu_layers = True, 0
        g26_mmproj = "ondemand"

    gemma_26b_moe = ModelProfile(
        id=MODEL_ID_GEMMA_26B_MOE,
        name="Gemma 4 26B-A4B (MoE)",
        gguf_path="Gemma-4-26B-A4B/gemma-4-26B-A4B-it-Q4_K_M.gguf",
        mmproj_path="mmproj-gemma-4-26B-f16.gguf",
        architecture="moe",
        capabilities=ModelCapabilities(vision=True, audio=False, tool_calling=True, thinking_mode=True),
        max_context_limit=65536,
        sampling=SamplingDefaults(
            temperature=0.8,
            top_p=0.95,
            top_k=64,
            max_tokens=1024,
            thinking_temperature=1.0,
            thinking_top_p=0.95,
            thinking_top_k=64,
            thinking_max_tokens=4096,
            chat_template=None,
            reasoning_format="auto",
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=g26_ngl,
            moe_cpu_offload_all=g26_cpu_all,
            moe_cpu_offload_layers=g26_cpu_layers,
            moe_override_mode="flag",
            mmproj_placement=g26_mmproj,
            context_length=g26_ctx,
            kv_cache_k=g26_kv,
            kv_cache_v=g26_kv,
            flash_attn="on" if has_gpu else "off",
            batch_size=512,
            ubatch_size=256,
            cpu_threads=threads,
            use_mmap=True,
            thinking_enabled=False,
        ),
        total_params_b=26.0,
        active_params_b=4.0,
        total_layers=gemma26_layers,
        moe_layers=gemma26_moe_layers,
        estimated_weights_mib=gemma26_weights,
        estimated_mmproj_mib=gemma26_mmproj,
        kv_bytes_per_token_f16=65536,
        shared_weight_fraction=gemma26_shared_frac,
        cpu_resident_weights_mib=gemma26_cpu_resident,
        description="32 GB RAM multimodal MoE (26B total / 4B active) with 32K context, dynamic CPU expert offload, and Expanded harness.",
        harness_tier="expanded",
    )

    return (minicpm_15b_moe, qwen, qwen4_35b_moe, qwen_35b_moe, gemma_26b_moe)


# ----------------------------------------------------------------------
# Local GGUF model & llama-server discovery (JarvisModels + Jan)
# ----------------------------------------------------------------------
_DISCOVERY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (MODEL_ID_MINICPM_15B_MOE, ("minicpm5-15b-a2.5b", "minicpm5-15b-a2_5b")),
    (MODEL_ID_QWEN4_35B_MOE, ("qwen4-35b-a3b", "qwen-4-35b-a3b", "qwen4-35b", "qwen4_35b")),
    (MODEL_ID_QWEN_35B_MOE, ("qwen3.5-35b-a3b", "qwen3_5-35b-a3b", "qwen-3.5-35b-a3b", "qwen3.5-35b", "qwen35-35b")),
    (MODEL_ID_GEMMA_26B_MOE, ("gemma-4-26b-a4b", "gemma4-26b-a4b", "gemma-4-26b", "gemma4-26b")),
    (MODEL_ID_QWEN_9B, ("qwen3.5-9b", "qwen3_5-9b", "qwen3.5_9b", "qwen-3.5-9b")),
)


def default_model_dir() -> Path:
    """Return the default directory where Jarvis stores downloaded GGUF models."""
    return Path.home() / "JarvisModels"


def default_model_search_roots() -> tuple[Path, ...]:
    """Return ordered local directories searched for already-downloaded GGUF models."""
    roots: list[Path] = [default_model_dir()]
    appdata = os.environ.get("APPDATA")
    if appdata:
        roots.append(Path(appdata) / "Jan" / "data" / "llamacpp" / "models")
    home_jan = Path.home() / "jan" / "data" / "llamacpp" / "models"
    if home_jan not in roots:
        roots.append(home_jan)
    return tuple(roots)


def _match_profile_id_from_text(text: str) -> str | None:
    lowered = text.lower()
    if "embedding" in lowered or "sentence-transformer" in lowered or "minilm" in lowered:
        return None
    for model_id, tokens in _DISCOVERY_PATTERNS:
        if any(tok in lowered for tok in tokens):
            return model_id
    return None


def _pick_companion_mmproj(folder: Path, model_id: str) -> Path | None:
    """Find a matching mmproj GGUF in the same folder."""
    if not folder.is_dir():
        return None
    direct = folder / "mmproj.gguf"
    if direct.is_file():
        return direct
    preferred_names = {
        MODEL_ID_QWEN_9B: ("mmproj-f16.gguf", "mmproj-qwen"),
        MODEL_ID_QWEN4_35B_MOE: ("mmproj-f16.gguf", "mmproj-bf16.gguf", "mmproj-qwen4"),
        MODEL_ID_GEMMA_26B_MOE: ("mmproj-gemma-4-26b", "mmproj-f16.gguf"),
    }
    candidates = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" in p.name.lower()]
    if not candidates:
        return None
    hints = preferred_names.get(model_id, ())
    for hint in hints:
        for cand in candidates:
            if hint in cand.name.lower():
                return cand
    # Only fall back to a generic mmproj if this folder is a dedicated per-model subfolder (e.g. Jan).
    if len([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" not in p.name.lower()]) == 1:
        return candidates[0]
    return None


def discover_local_model_files(
    search_roots: Sequence[Path] | None = None,
) -> dict[str, tuple[Path, Path | None]]:
    """Scan JarvisModels and Jan model directories for already-downloaded GGUF files."""
    roots = tuple(search_roots) if search_roots is not None else default_model_search_roots()
    found: dict[str, tuple[Path, Path | None]] = {}

    for root in roots:
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue

        # 1. Direct .gguf files inside root (e.g. ~/JarvisModels/Qwen3.5-9B-Q4_K_M.gguf)
        for item in sorted(entries, key=lambda p: p.name.lower()):
            if not item.is_file() or item.suffix.lower() != ".gguf":
                continue
            lower_name = item.name.lower()
            if "mmproj" in lower_name:
                continue
            # Skip secondary shards of split GGUFs (e.g. -00002-of-00002.gguf).
            split_m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", lower_name)
            if split_m and int(split_m.group(1)) > 1:
                continue
            mid = _match_profile_id_from_text(item.name)
            if mid and mid not in found:
                found[mid] = (item, _pick_companion_mmproj(root, mid))

        # 2. Subfolder-per-model layout (e.g. Jan's llamacpp/models/<model>/model.gguf + model.yml)
        for sub in sorted(entries, key=lambda p: p.name.lower()):
            if not sub.is_dir():
                continue
            hint_parts = [sub.name]
            yml_path = sub / "model.yml"
            if yml_path.is_file():
                try:
                    yml_text = yml_path.read_text(encoding="utf-8", errors="ignore")
                    if re.search(r"^\s*embedding\s*:\s*true\s*$", yml_text, re.IGNORECASE | re.MULTILINE):
                        continue
                    m_name = re.search(r"^\s*name\s*:\s*(.+?)\s*$", yml_text, re.MULTILINE)
                    if m_name:
                        hint_parts.append(m_name.group(1))
                except OSError:
                    pass
            mid = _match_profile_id_from_text(" ".join(hint_parts))
            if not mid or mid in found:
                continue
            gguf_file = sub / "model.gguf"
            if not gguf_file.is_file():
                try:
                    ggufs = sorted(
                        (
                            p for p in sub.iterdir()
                            if p.is_file()
                            and p.suffix.lower() == ".gguf"
                            and "mmproj" not in p.name.lower()
                            and not (
                                (sm := re.search(r"-(\d{5})-of-\d{5}\.gguf$", p.name.lower()))
                                and int(sm.group(1)) > 1
                            )
                        ),
                        key=lambda p: p.name.lower(),
                    )
                    gguf_file = ggufs[0] if ggufs else None
                except OSError:
                    gguf_file = None
            if gguf_file is not None and gguf_file.is_file():
                found[mid] = (gguf_file, _pick_companion_mmproj(sub, mid))

    return found


def resolve_model_paths(
    profile: ModelProfile,
    *,
    model_dir: Path | None = None,
    search_roots: Sequence[Path] | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve existing on-disk (gguf_path, mmproj_path) for a profile, or (None, None) if not downloaded."""
    base_dir = model_dir if model_dir is not None else default_model_dir()

    gguf_candidate = Path(profile.gguf_path) if profile.gguf_path else None
    resolved_gguf: Path | None = None
    if gguf_candidate is not None:
        if gguf_candidate.is_absolute() and gguf_candidate.is_file():
            resolved_gguf = gguf_candidate
        elif not gguf_candidate.is_absolute():
            in_base = base_dir / gguf_candidate
            if in_base.is_file():
                resolved_gguf = in_base

    resolved_mmproj: Path | None = None
    if profile.mmproj_path:
        mm_candidate = Path(profile.mmproj_path)
        if mm_candidate.is_absolute() and mm_candidate.is_file():
            resolved_mmproj = mm_candidate
        elif not mm_candidate.is_absolute():
            in_base = base_dir / mm_candidate
            if in_base.is_file():
                resolved_mmproj = in_base
            elif resolved_gguf is not None and (resolved_gguf.parent / mm_candidate.name).is_file():
                resolved_mmproj = resolved_gguf.parent / mm_candidate.name

    if resolved_gguf is None:
        discovered = discover_local_model_files(search_roots=search_roots)
        if profile.id in discovered:
            resolved_gguf, disc_mmproj = discovered[profile.id]
            if resolved_mmproj is None:
                resolved_mmproj = disc_mmproj

    return resolved_gguf, resolved_mmproj


def infer_model_source(gguf_path: Path | None) -> str:
    """Return a concise human-readable source label for a resolved local GGUF file."""
    if gguf_path is None:
        return "Not downloaded"
    norm = str(gguf_path).lower()
    if "\\jan\\" in norm or "/jan/" in norm:
        return "Jan (Offline)"
    if "jarvismodels" in norm:
        return "Jarvis (Offline)"
    return "Local (Offline)"


def discover_llama_server() -> Path | None:
    """Locate an installed llama-server executable (JarvisRuntime, Jan backends, or PATH)."""
    candidates: list[tuple[int, Path]] = []

    def _build_num(p: Path) -> int:
        m = re.search(r"b(\d+)", str(p), re.IGNORECASE)
        return int(m.group(1)) if m else 0

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        try:
            rt_root = Path(local_appdata) / "JarvisRuntime"
            if rt_root.is_dir():
                for exe in rt_root.rglob("llama-server.exe"):
                    if exe.is_file():
                        candidates.append((_build_num(exe) + 1_000_000, exe))
        except OSError:
            pass

    appdata = os.environ.get("APPDATA")
    if appdata:
        try:
            jan_backends = Path(appdata) / "Jan" / "data" / "llamacpp" / "backends"
            if jan_backends.is_dir():
                for exe in jan_backends.rglob("llama-server.exe"):
                    if exe.is_file():
                        candidates.append((_build_num(exe), exe))
        except OSError:
            pass

    if candidates:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]

    on_path = shutil.which("llama-server") or shutil.which("llama-server.exe")
    return Path(on_path) if on_path else None

