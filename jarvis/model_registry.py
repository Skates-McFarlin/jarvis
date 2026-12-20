"""Persisted Multi-Model Registry, Per-Model MoE/mmproj Profiles, and Memory-Fit Estimator.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
All default tuning profiles and memory-fit warnings are derived dynamically from
the Phase 11A HardwareProfile probe (no hardcoded 8 GB VRAM / 16 GB RAM ceilings).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any, Literal, Mapping, Sequence

from .config import (
    COMPACT_HARNESS,
    EXPANDED_HARNESS,
    VALID_HARNESS_OVERRIDES,
    VALID_HARNESS_TIERS,
    Config,
    HarnessOverride,
    HarnessSettings,
    HarnessTier,
    JarvisError,
    Mode,
    harness_settings_for,
)
from .hardware_probe import HardwareProfile, probe_hardware
from .persistence import atomic_write_json


VALID_ARCHITECTURES = frozenset({"dense", "moe"})
VALID_KV_TYPES = frozenset({"f16", "q8_0", "q4_0"})
VALID_FLASH_ATTN = frozenset({"auto", "on", "off"})
VALID_MMPROJ_PLACEMENTS = frozenset({"gpu", "cpu", "ondemand", "disabled"})
VALID_MOE_OVERRIDE_MODES = frozenset({"flag", "ot"})

_KV_TYPE_MULTIPLIER: dict[str, float] = {
    "f16": 1.0,
    "q8_0": 0.53,
    "q4_0": 0.28,
}

# Qwen 3.5 9B layers alternate three linear-attention layers with one full-attention layer, and
# only the 8 full-attention layers keep a per-token cache: 8 layers x 4 KV heads x (256 + 256) x 2 bytes.
_QWEN35_9B_KV_BYTES_PER_TOKEN_F16 = 8 * 4 * (256 + 256) * 2
# Qwen 3.5 35B-A3B alternates 3 linear-attention layers with 1 full-attention layer across 40 layers:
# 10 full-attention layers x 2 KV heads x (256 + 256) x 2 bytes.
_QWEN35_35B_KV_BYTES_PER_TOKEN_F16 = 10 * 2 * (256 + 256) * 2

# GPU compute buffer plus driver overhead. llama.cpp reported compute buffers of 112 MiB (Ornith 1.0
# 9B, 8K context, ubatch 512) and 193 MiB (MiniCPM5, 24K, ubatch 256) on CUDA with flash attention,
# and nvidia-smi showed 27-50 MiB more in use than llama.cpp's own total. Scaling above ubatch 512
# and the factor without flash attention are assumptions, not measured.
_GPU_COMPUTE_MIB = 256
_NO_FLASH_ATTN_COMPUTE_FACTOR = 2.0

# A load estimated above this share of the GPU's total VRAM cannot fit even with nothing else on the card.
_VRAM_TOTAL_LIMIT = 0.96

# Built-in model IDs in preferred display order.
MODEL_ID_MINICPM_15B_MOE = "minicpm5-15b-a2.5b"
MODEL_ID_QWEN_9B = "qwen-3.5-9b"
MODEL_ID_ORNITH_9B = "ornith-1.0-9b"
MODEL_ID_QWEN_35B_MOE = "qwen-3.5-35b-a3b"
MODEL_ID_GEMMA_26B_MOE = "gemma-4-26b-a4b"

DEFAULT_MODEL_ID = MODEL_ID_MINICPM_15B_MOE

# Former built-in models, removed from saved registries on load.
RETIRED_MODEL_IDS = ("gemma-4-e4b", "lfm2.5-8b-a1b")


@dataclass(frozen=True)
class ModelFilePin:
    """The exact published file a catalog download must match."""

    revision: str  # Hugging Face commit
    size: int
    sha256: str


_QWEN_REVISION = "3885219b6810b007914f3a7950a8d1b469d598a5"

# Keyed by (repository, file). Kept out of ModelProfile so saved profiles cannot carry an old or edited hash.
# Every downloadable catalog file needs an entry; the downloader refuses files without one.
MODEL_FILE_PINS: dict[tuple[str, str], ModelFilePin] = {
    ("openbmb/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf"): ModelFilePin(
        "9f0e57b2c67d789c4d746ea10090653fa37886c9", 9115883936,
        "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523"),
    ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"): ModelFilePin(
        _QWEN_REVISION, 5680522464, "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"),
    ("unsloth/Qwen3.5-9B-GGUF", "mmproj-F16.gguf"): ModelFilePin(
        _QWEN_REVISION, 918166080, "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f"),
}


@dataclass(frozen=True)
class ModelCapabilities:
    """Feature capability flags for a registered model profile."""

    vision: bool = False
    audio: bool = False
    tool_calling: bool = True
    thinking_mode: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ModelCapabilities:
        raw = data or {}
        return cls(
            vision=bool(raw.get("vision", False)),
            audio=bool(raw.get("audio", False)),
            tool_calling=bool(raw.get("tool_calling", True)),
            thinking_mode=bool(raw.get("thinking_mode", False)),
        )


@dataclass(frozen=True)
class SamplingDefaults:
    """Per-model sampling and chat-template defaults."""

    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_tokens: int = 512
    thinking_temperature: float = 1.0
    thinking_top_p: float = 0.95
    thinking_top_k: int = 20
    thinking_max_tokens: int = 4096
    min_p: float | None = None  # None keeps the llama-server default.
    chat_template: str | None = None
    reasoning_format: str | None = "deepseek"
    enable_thinking_kwarg: str | None = "enable_thinking"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SamplingDefaults:
        raw = data or {}
        return cls(
            temperature=float(raw.get("temperature", 0.7)),
            top_p=float(raw.get("top_p", 0.8)),
            top_k=int(raw.get("top_k", 20)),
            max_tokens=int(raw.get("max_tokens", 512)),
            thinking_temperature=float(raw.get("thinking_temperature", 1.0)),
            thinking_top_p=float(raw.get("thinking_top_p", 0.95)),
            thinking_top_k=int(raw.get("thinking_top_k", 20)),
            thinking_max_tokens=int(raw.get("thinking_max_tokens", 4096)),
            min_p=float(raw["min_p"]) if raw.get("min_p") is not None else None,
            chat_template=str(raw["chat_template"]) if raw.get("chat_template") else None,
            reasoning_format=str(raw["reasoning_format"]) if raw.get("reasoning_format") else None,
            enable_thinking_kwarg=(
                str(raw["enable_thinking_kwarg"]) if raw.get("enable_thinking_kwarg") else None
            ),
        )


@dataclass(frozen=True)
class ModelTuningConfig:
    """Fine-grained per-model llama.cpp / MoE performance tuning parameters."""

    gpu_layers: int = 99
    moe_cpu_offload_all: bool = False
    moe_cpu_offload_layers: int = 0
    moe_override_mode: str = "flag"  # "flag" (--cpu-moe / --n-cpu-moe) | "ot" (-ot regex)
    mmproj_placement: str = "disabled"  # "gpu" | "cpu" | "ondemand" | "disabled"
    context_length: int = 8192
    kv_cache_k: str = "q8_0"
    kv_cache_v: str = "q8_0"
    flash_attn: str = "auto"
    batch_size: int = 512
    ubatch_size: int = 512
    cpu_threads: int = 4
    use_mmap: bool = True
    thinking_enabled: bool = False
    harness_override: HarnessOverride = "auto"

    def validate(
        self,
        *,
        max_context_limit: int = 131072,
        max_moe_layers: int = 128,
        max_cpu_threads: int | None = None,
    ) -> None:
        if not (0 <= int(self.gpu_layers) <= 256):
            raise JarvisError("GPU layers (-ngl) must be between 0 and 256.")
        if int(self.moe_cpu_offload_layers) < 0 or int(self.moe_cpu_offload_layers) > max(0, max_moe_layers):
            raise JarvisError(
                f"CPU MoE offload layer count must be between 0 and {max(0, max_moe_layers)}."
            )
        if self.moe_override_mode not in VALID_MOE_OVERRIDE_MODES:
            raise JarvisError("MoE override mode must be 'flag' or 'ot'.")
        if self.mmproj_placement not in VALID_MMPROJ_PLACEMENTS:
            raise JarvisError("mmproj placement must be one of gpu, cpu, ondemand, or disabled.")
        if not (512 <= int(self.context_length) <= max(1024, int(max_context_limit))):
            raise JarvisError(
                f"Context length must be between 512 and {max(1024, int(max_context_limit))} tokens."
            )
        if self.kv_cache_k not in VALID_KV_TYPES or self.kv_cache_v not in VALID_KV_TYPES:
            raise JarvisError("KV cache quantization must be one of f16, q8_0, or q4_0.")
        if self.flash_attn not in VALID_FLASH_ATTN:
            raise JarvisError("Flash attention must be one of auto, on, or off.")
        if not (32 <= int(self.batch_size) <= 8192):
            raise JarvisError("Batch size must be between 32 and 8192.")
        if not (32 <= int(self.ubatch_size) <= int(self.batch_size)):
            raise JarvisError("Micro-batch (ubatch) size must be between 32 and batch_size.")
        thread_cap = max(1, int(max_cpu_threads)) if max_cpu_threads is not None else 256
        if not (1 <= int(self.cpu_threads) <= thread_cap):
            raise JarvisError(f"CPU threads must be between 1 and {thread_cap}.")
        if str(self.harness_override).strip().lower() not in VALID_HARNESS_OVERRIDES:
            raise JarvisError("Harness override must be one of auto, compact, or expanded.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ModelTuningConfig:
        raw = data or {}
        return cls(
            gpu_layers=int(raw.get("gpu_layers", 99)),
            moe_cpu_offload_all=bool(raw.get("moe_cpu_offload_all", False)),
            moe_cpu_offload_layers=int(raw.get("moe_cpu_offload_layers", 0)),
            moe_override_mode=str(raw.get("moe_override_mode", "flag")),
            mmproj_placement=str(raw.get("mmproj_placement", "disabled")),
            context_length=int(raw.get("context_length", 4096)),
            kv_cache_k=str(raw.get("kv_cache_k", "f16")),
            kv_cache_v=str(raw.get("kv_cache_v", "f16")),
            flash_attn=str(raw.get("flash_attn", "auto")),
            batch_size=int(raw.get("batch_size", 512)),
            ubatch_size=int(raw.get("ubatch_size", 512)),
            cpu_threads=int(raw.get("cpu_threads", 4)),
            use_mmap=bool(raw.get("use_mmap", True)),
            thinking_enabled=bool(raw.get("thinking_enabled", False)),
            harness_override=str(raw.get("harness_override", "auto")).strip().lower() or "auto",
        )


@dataclass(frozen=True)
class ModelProfile:
    """Complete persisted profile for a single local GGUF model."""

    id: str
    name: str
    gguf_path: str
    mmproj_path: str | None = None
    architecture: str = "dense"  # "dense" | "moe"
    capabilities: ModelCapabilities = field(default_factory=ModelCapabilities)
    max_context_limit: int = 32768
    sampling: SamplingDefaults = field(default_factory=SamplingDefaults)
    tuning: ModelTuningConfig = field(default_factory=ModelTuningConfig)
    total_params_b: float = 9.0
    active_params_b: float = 9.0
    total_layers: int = 36
    moe_layers: int = 0
    estimated_weights_mib: int = 5600
    estimated_mmproj_mib: int = 0
    kv_bytes_per_token_f16: int = 131072
    shared_weight_fraction: float = 1.0
    # Weights llama.cpp keeps in RAM whatever -ngl says: the token embedding table.
    cpu_resident_weights_mib: int = 0
    # Fixed per-sequence state of recurrent (linear-attention) layers, independent of context size.
    recurrent_state_mib: int = 0
    description: str = ""
    download_repo: str | None = None
    download_gguf_file: str | None = None
    download_mmproj_file: str | None = None
    harness_tier: HarnessTier = "compact"

    def __post_init__(self) -> None:
        if self.architecture not in VALID_ARCHITECTURES:
            raise JarvisError(f"Unsupported model architecture: {self.architecture!r}.")
        if self.harness_tier not in VALID_HARNESS_TIERS:
            raise JarvisError(f"Unsupported harness tier: {self.harness_tier!r}.")

    def effective_harness(self, override: str | None = None) -> HarnessTier:
        """Resolve the active harness tier ('compact' | 'expanded') honoring manual overrides."""
        if override is not None:
            norm_override = str(override).strip().lower()
            if norm_override in VALID_HARNESS_TIERS:
                return norm_override  # type: ignore[return-value]
            if norm_override != "auto":
                raise JarvisError(f"Unsupported harness override: {override!r}.")
        tuning_override = str(self.tuning.harness_override or "auto").strip().lower()
        if tuning_override in VALID_HARNESS_TIERS:
            return tuning_override  # type: ignore[return-value]
        return self.harness_tier

    @property
    def quant(self) -> str:
        """The weight quantization its file name gives, such as Q4_K_M, or an empty string."""
        name = Path(self.gguf_path or self.download_gguf_file or "").stem
        found = re.search(r"(?i)(?:^|[-._])((?:I?Q\d\w*|BF16|F16|F32))$", name)
        return found.group(1).upper() if found else ""

    @property
    def is_moe(self) -> bool:
        return self.architecture == "moe"

    def effective_capabilities(self) -> ModelCapabilities:
        """Return effective runtime capabilities taking current tuning and projector state into account."""
        has_projector = bool(self.mmproj_path) and self.tuning.mmproj_placement != "disabled"
        vision_ok = bool(self.capabilities.vision and has_projector)
        audio_ok = bool(self.capabilities.audio and (has_projector or self.mmproj_path is None))
        thinking_ok = bool(self.capabilities.thinking_mode and self.tuning.thinking_enabled)
        return ModelCapabilities(
            vision=vision_ok,
            audio=audio_ok,
            tool_calling=self.capabilities.tool_calling,
            thinking_mode=thinking_ok,
        )

    def effective_max_prompt_bytes(self) -> int:
        """Derive conservative UTF-8 prompt byte ceiling from the model's tuned context length."""
        return max(4096, int(round(self.tuning.context_length * 2.65)))

    def llama_server_args(
        self,
        server: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        alias: str | None = None,
        backend: str = "cuda",
        vision_active: bool = False,
        model_dir: Path | None = None,
    ) -> list[str]:
        """Generate llama-server CLI arguments for dense, 100%-VRAM MoE, CPU-offloaded MoE, and mmproj."""
        tuning = self.tuning
        model_path = Path(self.gguf_path)
        if not model_path.is_absolute() and model_dir is not None:
            model_path = model_dir / model_path

        cmd: list[str] = [
            str(server),
            "--model", str(model_path),
            "--alias", alias or self.id,
            "--host", host,
            "--port", str(port),
            "--ctx-size", str(tuning.context_length),
            "--parallel", "1",
            "--n-gpu-layers", str(tuning.gpu_layers),
            "--batch-size", str(tuning.batch_size),
            "--ubatch-size", str(tuning.ubatch_size),
            "--threads", str(tuning.cpu_threads),
            "--jinja",
            "--no-context-shift",
            "--cache-type-k", tuning.kv_cache_k,
            "--cache-type-v", tuning.kv_cache_v,
            "--flash-attn", tuning.flash_attn,
            "--no-slots",  # On by default. It reports on prompts being processed.
            "--no-webui",
        ]

        if not tuning.use_mmap:
            # Replaces --no-mmap, which the pinned llama.cpp build no longer accepts.
            cmd.extend(("--load-mode", "none"))

        if tuning.gpu_layers > 0 and backend == "cuda":
            cmd.extend(("--device", "CUDA0"))

        if self.sampling.min_p is not None:
            cmd.extend(("--min-p", str(self.sampling.min_p)))

        if self.sampling.chat_template:
            cmd.extend(("--chat-template", self.sampling.chat_template))

        if self.capabilities.thinking_mode and self.sampling.reasoning_format:
            cmd.extend(("--reasoning-format", self.sampling.reasoning_format))

        # MoE expert placement controls (only emitted for MoE architectures).
        if self.is_moe and tuning.gpu_layers > 0:
            if tuning.moe_cpu_offload_all:
                if tuning.moe_override_mode == "ot":
                    cmd.extend(("-ot", r"\.ffn_.*_exps\.=CPU"))
                else:
                    cmd.append("--cpu-moe")
            elif tuning.moe_cpu_offload_layers > 0:
                n_cpu = min(int(tuning.moe_cpu_offload_layers), max(1, self.moe_layers or self.total_layers))
                if tuning.moe_override_mode == "ot":
                    # Offload experts on the highest-index layers first (keeping lower layers on GPU)
                    # or blocks 0..n_cpu-1 deterministically.
                    blocks = "|".join(str(i) for i in range(n_cpu))
                    cmd.extend(("-ot", rf"blk\.(?:{blocks})\.ffn_.*_exps\.=CPU"))
                else:
                    cmd.extend(("--n-cpu-moe", str(n_cpu)))

        # Multimodal projector (mmproj) placement.
        should_load_mmproj = (
            bool(self.mmproj_path)
            and self.capabilities.vision
            and (
                tuning.mmproj_placement in {"gpu", "cpu"}
                or (tuning.mmproj_placement == "ondemand" and vision_active)
            )
        )
        if not should_load_mmproj:
            cmd.append("--no-mmproj")
        else:
            proj_path = Path(str(self.mmproj_path))
            if not proj_path.is_absolute() and model_dir is not None:
                proj_path = model_dir / proj_path
            cmd.extend(("--mmproj", str(proj_path), "--image-max-tokens", "1024"))
            if tuning.mmproj_placement in {"cpu", "ondemand"} or tuning.gpu_layers == 0:
                cmd.append("--no-mmproj-offload")

        return cmd

    def apply_to_config(self, config: Config, *, harness_override: str | None = None) -> Config:
        """Apply this model's context, sampling, capability, harness, and endpoint settings onto a Config."""
        eff_caps = self.effective_capabilities()
        ctx = int(self.tuning.context_length)
        max_out_cap = max(128, ctx // 4)

        explicit_override = (
            str(harness_override).strip().lower()
            if harness_override is not None
            else str(getattr(config, "harness_override", "auto") or "auto").strip().lower()
        )
        if explicit_override not in VALID_HARNESS_OVERRIDES:
            explicit_override = "auto"
        tuning_override = str(self.tuning.harness_override or "auto").strip().lower()
        if tuning_override in VALID_HARNESS_TIERS and harness_override is None:
            resolved_override: HarnessOverride = tuning_override  # type: ignore[assignment]
            tier = self.effective_harness(override=None)
        else:
            resolved_override = explicit_override  # type: ignore[assignment]
            tier = self.effective_harness(override=explicit_override if explicit_override != "auto" else None)
        harness = harness_settings_for(tier)

        fast_mode = Mode(
            max_tokens=min(self.sampling.max_tokens, max_out_cap),
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=self.sampling.top_k,
        )
        thinking_mode = Mode(
            max_tokens=min(self.sampling.thinking_max_tokens, max_out_cap),
            temperature=self.sampling.thinking_temperature,
            top_p=self.sampling.thinking_top_p,
            top_k=self.sampling.thinking_top_k,
        )
        modes = dict(config.modes)
        modes["fast"] = fast_mode
        modes["thinking"] = thinking_mode

        endpoints = dict(config.endpoints)
        if "llama" in endpoints:
            endpoints["llama"] = replace(endpoints["llama"], model=self.id)

        hw = dict(config.hardware)
        base_timeout = float(hw.get("_base_timeout_seconds", config.timeout_seconds))
        hw["_base_timeout_seconds"] = base_timeout
        hw["active_model_id"] = self.id
        hw["active_model_name"] = self.name
        hw["architecture"] = self.architecture
        hw["gpu_layers"] = self.tuning.gpu_layers
        hw["moe_cpu_offload_all"] = self.tuning.moe_cpu_offload_all
        hw["moe_cpu_offload_layers"] = self.tuning.moe_cpu_offload_layers
        hw["n_cpu_moe"] = (
            (self.moe_layers or self.total_layers)
            if (self.is_moe and self.tuning.moe_cpu_offload_all)
            else (self.tuning.moe_cpu_offload_layers if self.is_moe else 0)
        )
        hw["kv_cache_k"] = self.tuning.kv_cache_k
        hw["kv_cache_v"] = self.tuning.kv_cache_v
        hw["flash_attn"] = self.tuning.flash_attn
        hw["batch_size"] = self.tuning.batch_size
        hw["ubatch_size"] = self.tuning.ubatch_size
        hw["cpu_threads"] = self.tuning.cpu_threads
        hw["use_mmap"] = self.tuning.use_mmap
        hw["thinking_enabled"] = eff_caps.thinking_mode
        hw["vision_projector_placement"] = self.tuning.mmproj_placement
        hw["harness_tier"] = harness.tier
        hw["harness_override"] = resolved_override

        tools_cfg = dict(config.tools)
        tools_cfg["proposal_mode"] = harness.proposal_mode
        tools_cfg["plan_mode"] = harness.plan_proposal_mode

        search_cfg = dict(config.search)
        search_cfg["passage_chars"] = harness.web_passage_chars
        search_cfg["max_queries"] = harness.web_max_queries
        search_cfg["max_fetches"] = harness.web_max_fetches

        timeout_seconds = (
            max(base_timeout, float(harness.turn_timeout_seconds))
            if harness.turn_timeout_seconds is not None
            else base_timeout
        )

        vision_cfg = dict(config.vision)
        vision_cfg["enabled"] = eff_caps.vision
        if self.mmproj_path:
            vision_cfg["projector_file"] = self.mmproj_path
        else:
            vision_cfg["projector_file"] = ""

        return replace(
            config,
            context=ctx,
            timeout_seconds=timeout_seconds,
            max_prompt_bytes=self.effective_max_prompt_bytes(),
            modes=modes,
            endpoints=endpoints,
            hardware=hw,
            tools=tools_cfg,
            search=search_cfg,
            vision=vision_cfg,
            harness=harness,
            harness_override=resolved_override,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "gguf_path": self.gguf_path,
            "mmproj_path": self.mmproj_path,
            "architecture": self.architecture,
            "capabilities": self.capabilities.to_dict(),
            "max_context_limit": self.max_context_limit,
            "sampling": self.sampling.to_dict(),
            "tuning": self.tuning.to_dict(),
            "total_params_b": self.total_params_b,
            "active_params_b": self.active_params_b,
            "total_layers": self.total_layers,
            "moe_layers": self.moe_layers,
            "estimated_weights_mib": self.estimated_weights_mib,
            "estimated_mmproj_mib": self.estimated_mmproj_mib,
            "kv_bytes_per_token_f16": self.kv_bytes_per_token_f16,
            "shared_weight_fraction": self.shared_weight_fraction,
            "cpu_resident_weights_mib": self.cpu_resident_weights_mib,
            "recurrent_state_mib": self.recurrent_state_mib,
            "description": self.description,
            "download_repo": self.download_repo,
            "download_gguf_file": self.download_gguf_file,
            "download_mmproj_file": self.download_mmproj_file,
            "harness_tier": self.harness_tier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelProfile:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            gguf_path=str(data["gguf_path"]),
            mmproj_path=str(data["mmproj_path"]) if data.get("mmproj_path") else None,
            architecture=str(data.get("architecture", "dense")),
            capabilities=ModelCapabilities.from_dict(data.get("capabilities")),
            max_context_limit=int(data.get("max_context_limit", 32768)),
            sampling=SamplingDefaults.from_dict(data.get("sampling")),
            tuning=ModelTuningConfig.from_dict(data.get("tuning")),
            total_params_b=float(data.get("total_params_b", 9.0)),
            active_params_b=float(data.get("active_params_b", 9.0)),
            total_layers=int(data.get("total_layers", 36)),
            moe_layers=int(data.get("moe_layers", 0)),
            estimated_weights_mib=int(data.get("estimated_weights_mib", 5600)),
            estimated_mmproj_mib=int(data.get("estimated_mmproj_mib", 0)),
            kv_bytes_per_token_f16=int(data.get("kv_bytes_per_token_f16", 131072)),
            shared_weight_fraction=float(data.get("shared_weight_fraction", 1.0)),
            cpu_resident_weights_mib=int(data.get("cpu_resident_weights_mib", 0)),
            recurrent_state_mib=int(data.get("recurrent_state_mib", 0)),
            description=str(data.get("description", "")),
            download_repo=str(data["download_repo"]) if data.get("download_repo") else None,
            download_gguf_file=str(data["download_gguf_file"]) if data.get("download_gguf_file") else None,
            download_mmproj_file=str(data["download_mmproj_file"]) if data.get("download_mmproj_file") else None,
            harness_tier=str(data.get("harness_tier", "compact")).strip().lower() or "compact",
        )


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
            _GPU_COMPUTE_MIB
            * max(1.0, t.ubatch_size / 512.0)
            * (_NO_FLASH_ATTN_COMPUTE_FACTOR if t.flash_attn == "off" else 1.0)
        ))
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


def _recommended_cpu_threads(hardware: HardwareProfile) -> int:
    """Choose sensible CPU thread count from probed logical cores without oversubscribing."""
    cores = max(1, int(hardware.cpu_count))
    if cores <= 4:
        return max(1, cores - 1) if cores > 1 else 1
    return max(2, min(cores - 2, cores // 2 + 2))


def _vram_budget_mib(hardware: HardwareProfile) -> int:
    """Compute usable GPU VRAM budget from live hardware probe."""
    if not hardware.has_gpu or hardware.preferred_backend == "cpu":
        return 0
    # Use free VRAM if probed, bounded by 88% of total VRAM to leave desktop headroom.
    total_cap = int(hardware.total_vram_mib * 0.88)
    if hardware.free_vram_mib > 0:
        return min(total_cap, hardware.free_vram_mib)
    return total_cap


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

    # 1b. Ornith 1.0 9B (dense general assistant, 100% VRAM when GPU budget allows)
    ornith_weights = 5368
    ornith_layers = 32  # qwen35.block_count in the GGUF
    if not has_gpu:
        ornith_ngl = 0
        ornith_ctx = 8192 if hardware.ram_available_mib >= 8192 else 4096
        ornith_kv = "q8_0"
    elif vram_budget >= ornith_weights + 3000:
        ornith_ngl, ornith_ctx, ornith_kv = 99, 16384, "q8_0"
    elif vram_budget >= ornith_weights + 700:
        ornith_ngl, ornith_ctx, ornith_kv = 99, 8192, "q8_0"
    else:
        frac = max(0.0, (vram_budget - 600) / max(1, ornith_weights))
        ornith_ngl = max(0, min(ornith_layers, int(ornith_layers * frac)))
        ornith_ctx, ornith_kv = 8192, "q8_0"

    ornith = ModelProfile(
        id=MODEL_ID_ORNITH_9B,
        name="Ornith 1.0 9B",
        gguf_path="ornith-9b-Q4_K_M.gguf",
        mmproj_path=None,
        architecture="dense",
        capabilities=ModelCapabilities(vision=False, audio=False, tool_calling=True, thinking_mode=False),
        max_context_limit=32768,
        sampling=SamplingDefaults(
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            max_tokens=512,
            thinking_temperature=0.7,
            thinking_top_p=0.9,
            thinking_top_k=40,
            thinking_max_tokens=1024,
            chat_template=None,
            reasoning_format=None,
            # The template opens every reply with <think> unless enable_thinking is false.
            enable_thinking_kwarg="enable_thinking",
        ),
        tuning=ModelTuningConfig(
            gpu_layers=ornith_ngl,
            moe_cpu_offload_all=False,
            moe_cpu_offload_layers=0,
            mmproj_placement="disabled",
            context_length=ornith_ctx,
            kv_cache_k=ornith_kv,
            kv_cache_v=ornith_kv,
            flash_attn=fa_default,
            batch_size=512,
            ubatch_size=512,
            cpu_threads=threads,
            use_mmap=True,
            thinking_enabled=False,
        ),
        total_params_b=9.0,
        active_params_b=9.0,
        total_layers=ornith_layers,
        moe_layers=0,
        estimated_weights_mib=ornith_weights,
        estimated_mmproj_mib=0,
        kv_bytes_per_token_f16=_QWEN35_9B_KV_BYTES_PER_TOKEN_F16,
        shared_weight_fraction=1.0,
        # token_embd.weight in the Q4_K_M GGUF; llama.cpp reported the same 545.6 MiB CPU buffer.
        cpu_resident_weights_mib=546,
        # llama.cpp's recurrent-state buffer for one sequence.
        recurrent_state_mib=50,
        description="Dense 9B local assistant (Atomic-Chat Ornith 1.0) ready for fast 100% offline text and tool turns.",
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

    # 3. Qwen 3.5 35B-A3B MoE (32 GB RAM bigger-model profile: 35B total / 3B active, hybrid GPU/CPU MoE)
    qwen35_weights = 21500
    qwen35_layers = 40
    qwen35_moe_layers = 40
    qwen35_shared_frac = 0.11
    qwen35_cpu_resident = 540
    qwen35_shared_gpu = max(0, int(qwen35_weights * qwen35_shared_frac) - qwen35_cpu_resident)
    qwen35_experts_mib = int(qwen35_weights * (1.0 - qwen35_shared_frac))
    ram_32g_plus = hardware.ram_total_mib >= 28_672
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

    return (minicpm_15b_moe, qwen, ornith, qwen_35b_moe, gemma_26b_moe)


# ----------------------------------------------------------------------
# Local GGUF model & llama-server discovery (JarvisModels + Jan)
# ----------------------------------------------------------------------
_DISCOVERY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (MODEL_ID_MINICPM_15B_MOE, ("minicpm5-15b-a2.5b", "minicpm5-15b-a2_5b")),
    (MODEL_ID_QWEN_35B_MOE, ("qwen3.5-35b-a3b", "qwen3_5-35b-a3b", "qwen-3.5-35b-a3b", "qwen3.5-35b", "qwen35-35b")),
    (MODEL_ID_GEMMA_26B_MOE, ("gemma-4-26b-a4b", "gemma4-26b-a4b", "gemma-4-26b", "gemma4-26b")),
    (MODEL_ID_QWEN_9B, ("qwen3.5-9b", "qwen3_5-9b", "qwen3.5_9b", "qwen-3.5-9b")),
    (MODEL_ID_ORNITH_9B, ("ornith-1.0-9b", "ornith-9b", "ornith_9b", "ornith")),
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
        for item in entries:
            if not item.is_file() or item.suffix.lower() != ".gguf":
                continue
            if "mmproj" in item.name.lower():
                continue
            mid = _match_profile_id_from_text(item.name)
            if mid and mid not in found:
                found[mid] = (item, _pick_companion_mmproj(root, mid))

        # 2. Subfolder-per-model layout (e.g. Jan's llamacpp/models/<model>/model.gguf + model.yml)
        for sub in entries:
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
                    ggufs = [
                        p for p in sub.iterdir()
                        if p.is_file() and p.suffix.lower() == ".gguf" and "mmproj" not in p.name.lower()
                    ]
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
        rt_root = Path(local_appdata) / "JarvisRuntime"
        if rt_root.is_dir():
            for exe in rt_root.rglob("llama-server.exe"):
                if exe.is_file():
                    candidates.append((_build_num(exe) + 1_000_000, exe))

    appdata = os.environ.get("APPDATA")
    if appdata:
        jan_backends = Path(appdata) / "Jan" / "data" / "llamacpp" / "backends"
        if jan_backends.is_dir():
            for exe in jan_backends.rglob("llama-server.exe"):
                if exe.is_file():
                    candidates.append((_build_num(exe), exe))

    if candidates:
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]

    on_path = shutil.which("llama-server") or shutil.which("llama-server.exe")
    return Path(on_path) if on_path else None


class ModelRegistry:
    """Persisted multi-model profile registry backed by State (SQLite) or JSON file."""

    def __init__(
        self,
        *,
        state: Any | None = None,
        storage_path: Path | None = None,
        hardware: HardwareProfile | None = None,
        probe_fn: Any = probe_hardware,
        seed_defaults: bool = True,
        auto_discover_local: bool = True,
        model_dir: Path | None = None,
        search_roots: Sequence[Path] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state = state
        self._storage_path = Path(storage_path) if storage_path is not None else None
        self._probe_fn = probe_fn
        self._hardware: HardwareProfile = hardware if hardware is not None else self._probe_fn()
        self._auto_discover_local = bool(auto_discover_local)
        self._model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self._search_roots = tuple(search_roots) if search_roots is not None else None
        self._profiles: dict[str, ModelProfile] = {}
        self._active_model_id: str = DEFAULT_MODEL_ID
        self._last_known_good_model_id: str = DEFAULT_MODEL_ID
        self._harness_override: HarnessOverride = "auto"

        self._load_or_seed(seed_defaults=seed_defaults)

    @property
    def hardware(self) -> HardwareProfile:
        with self._lock:
            return self._hardware

    def update_hardware(self, hardware: HardwareProfile) -> None:
        with self._lock:
            self._hardware = hardware

    @property
    def active_model_id(self) -> str:
        with self._lock:
            return self._active_model_id

    @property
    def last_known_good_model_id(self) -> str:
        with self._lock:
            return self._last_known_good_model_id

    @property
    def active_profile(self) -> ModelProfile:
        with self._lock:
            return self._profiles[self._active_model_id]

    @property
    def harness_override(self) -> HarnessOverride:
        with self._lock:
            return self._harness_override

    def set_harness_override(self, mode: str) -> HarnessOverride:
        normalized = str(mode or "auto").strip().lower()
        if normalized not in VALID_HARNESS_OVERRIDES:
            raise JarvisError("Harness override must be one of auto, compact, or expanded.")
        with self._lock:
            self._harness_override = normalized  # type: ignore[assignment]
            self._persist_meta_locked()
            return self._harness_override

    def active_harness_tier(self) -> HarnessTier:
        with self._lock:
            profile = self._profiles[self._active_model_id]
            return profile.effective_harness(
                override=self._harness_override if self._harness_override != "auto" else None
            )

    def list_profiles(self) -> tuple[ModelProfile, ...]:
        with self._lock:
            order = [
                MODEL_ID_MINICPM_15B_MOE,
                MODEL_ID_QWEN_9B,
                MODEL_ID_ORNITH_9B,
                MODEL_ID_QWEN_35B_MOE,
                MODEL_ID_GEMMA_26B_MOE,
            ]
            ordered = [self._profiles[mid] for mid in order if mid in self._profiles]
            extras = [p for mid, p in sorted(self._profiles.items()) if mid not in order]
            return tuple(ordered + extras)

    def resolve_local_files(self, model_id: str) -> tuple[Path | None, Path | None]:
        """Return (gguf_path, mmproj_path) on disk for model_id, or (None, None) if not downloaded."""
        with self._lock:
            profile = self.require(model_id)
        return resolve_model_paths(
            profile,
            model_dir=self._model_dir,
            search_roots=self._search_roots,
        )

    def is_model_downloaded(self, model_id: str) -> bool:
        gguf_path, _ = self.resolve_local_files(model_id)
        return gguf_path is not None and gguf_path.is_file()

    def attach_downloaded_files(
        self,
        model_id: str,
        gguf_path: Path,
        mmproj_path: Path | None = None,
    ) -> ModelProfile:
        """Bind a downloaded or locally located GGUF (and optional mmproj) to a model profile."""
        with self._lock:
            existing = self.require(model_id)
            updated = replace(
                existing,
                gguf_path=str(Path(gguf_path)),
                mmproj_path=str(Path(mmproj_path)) if mmproj_path is not None else existing.mmproj_path,
            )
            self._profiles[model_id] = updated
            self._persist_profile_locked(updated)
            return updated

    def sync_discovered_local_models(self) -> int:
        """Link locally discovered GGUF/mmproj files (JarvisModels, Jan) onto matching profiles."""
        discovered = discover_local_model_files(search_roots=self._search_roots)
        if not discovered:
            return 0
        updated_count = 0
        with self._lock:
            for mid, (gguf_file, mmproj_file) in discovered.items():
                existing = self._profiles.get(mid)
                if existing is None:
                    continue
                cur_gguf = Path(existing.gguf_path) if existing.gguf_path else None
                cur_gguf_exists = bool(
                    cur_gguf is not None
                    and (
                        (cur_gguf.is_absolute() and cur_gguf.is_file())
                        or (not cur_gguf.is_absolute() and (self._model_dir / cur_gguf).is_file())
                    )
                )
                cur_mm = Path(existing.mmproj_path) if existing.mmproj_path else None
                cur_mm_exists = bool(
                    cur_mm is not None
                    and (
                        (cur_mm.is_absolute() and cur_mm.is_file())
                        or (not cur_mm.is_absolute() and (self._model_dir / cur_mm).is_file())
                    )
                )
                new_gguf = existing.gguf_path if cur_gguf_exists else str(gguf_file)
                new_mm = existing.mmproj_path
                if not cur_mm_exists and mmproj_file is not None and existing.capabilities.vision:
                    new_mm = str(mmproj_file)
                if new_gguf != existing.gguf_path or new_mm != existing.mmproj_path:
                    updated = replace(existing, gguf_path=new_gguf, mmproj_path=new_mm)
                    self._profiles[mid] = updated
                    self._persist_profile_locked(updated)
                    updated_count += 1
        return updated_count

    def get(self, model_id: str) -> ModelProfile | None:
        with self._lock:
            return self._profiles.get(model_id)

    def require(self, model_id: str) -> ModelProfile:
        with self._lock:
            profile = self._profiles.get(model_id)
            if profile is None:
                raise JarvisError(f"Unknown model profile: {model_id!r}.")
            return profile

    def upsert_profile(self, profile: ModelProfile) -> ModelProfile:
        profile.tuning.validate(
            max_context_limit=profile.max_context_limit,
            max_moe_layers=max(profile.moe_layers, profile.total_layers),
            max_cpu_threads=max(1, self._hardware.cpu_count) if self._hardware else None,
        )
        with self._lock:
            self._profiles[profile.id] = profile
            self._persist_profile_locked(profile)
            return profile

    def update_tuning(self, model_id: str, tuning: ModelTuningConfig) -> ModelProfile:
        with self._lock:
            existing = self.require(model_id)
            tuning.validate(
                max_context_limit=existing.max_context_limit,
                max_moe_layers=max(existing.moe_layers, existing.total_layers),
                max_cpu_threads=max(1, self._hardware.cpu_count) if self._hardware else None,
            )
            updated = replace(existing, tuning=tuning)
            self._profiles[model_id] = updated
            self._persist_profile_locked(updated)
            return updated

    def reset_profile_to_defaults(
        self,
        model_id: str,
        *,
        hardware: HardwareProfile | None = None,
    ) -> ModelProfile:
        """Reset a single model's tuning and template defaults using the probed hardware."""
        with self._lock:
            hw = hardware if hardware is not None else self._hardware
            defaults = {p.id: p for p in build_default_model_profiles(hw)}
            if model_id not in defaults:
                raise JarvisError(f"No built-in default template exists for model {model_id!r}.")
            existing = self._profiles.get(model_id)
            default_profile = defaults[model_id]
            # Preserve custom local GGUF / mmproj paths if the user customized them.
            if existing is not None:
                default_profile = replace(
                    default_profile,
                    gguf_path=existing.gguf_path or default_profile.gguf_path,
                    mmproj_path=existing.mmproj_path if existing.mmproj_path is not None else default_profile.mmproj_path,
                )
            self._profiles[model_id] = default_profile
            self._persist_profile_locked(default_profile)
            return default_profile

    def set_active_model(self, model_id: str, *, mark_known_good: bool = True) -> ModelProfile:
        with self._lock:
            profile = self.require(model_id)
            self._active_model_id = model_id
            if mark_known_good:
                self._last_known_good_model_id = model_id
            self._persist_meta_locked()
            return profile

    def estimate_fit(
        self,
        model_id: str,
        *,
        hardware: HardwareProfile | None = None,
        tuning: ModelTuningConfig | None = None,
        vision_active: bool = False,
    ) -> MemoryFitEstimate:
        with self._lock:
            profile = self.require(model_id)
            hw = hardware if hardware is not None else self._hardware
        return estimate_memory_fit(profile, hw, tuning=tuning, vision_active=vision_active)

    def reload(self) -> None:
        """Reload all persisted profiles and active model selection from storage."""
        with self._lock:
            self._profiles.clear()
            self._load_or_seed(seed_defaults=True)

    # ------------------------------------------------------------------
    # Persistence helpers (State SQLite or atomic JSON fallback)
    # ------------------------------------------------------------------
    def _load_or_seed(self, *, seed_defaults: bool) -> None:
        loaded_profiles: dict[str, ModelProfile] = {}
        meta: dict[str, str] = {}

        if self._state is not None and hasattr(self._state, "load_model_profiles"):
            raw_profiles = self._state.load_model_profiles()
            for mid, payload in raw_profiles.items():
                try:
                    loaded_profiles[mid] = ModelProfile.from_dict(payload)
                except Exception:
                    continue
            meta = self._state.load_model_registry_meta()
        elif self._storage_path is not None and self._storage_path.is_file():
            try:
                raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for mid, payload in (raw.get("profiles") or {}).items():
                        try:
                            loaded_profiles[mid] = ModelProfile.from_dict(payload)
                        except Exception:
                            continue
                    if raw.get("active_model_id"):
                        meta["active_model_id"] = str(raw["active_model_id"])
                    if raw.get("last_known_good_model_id"):
                        meta["last_known_good_model_id"] = str(raw["last_known_good_model_id"])
                    if raw.get("harness_override"):
                        meta["harness_override"] = str(raw["harness_override"])
            except (OSError, ValueError):
                pass

        seeded_any = False
        for retired_id in RETIRED_MODEL_IDS:
            if loaded_profiles.pop(retired_id, None) is not None:
                seeded_any = True
                if self._state is not None and hasattr(self._state, "delete_model_profile"):
                    self._state.delete_model_profile(retired_id)

        self._profiles.update(loaded_profiles)

        if seed_defaults:
            for default_profile in build_default_model_profiles(self._hardware):
                if default_profile.id not in self._profiles:
                    self._profiles[default_profile.id] = default_profile
                    seeded_any = True
                else:
                    existing = self._profiles[default_profile.id]
                    # Saved copies keep the shape figures of the build that saved them; nothing edits them.
                    shape = {name: getattr(default_profile, name) for name in _MODEL_SHAPE_FIELDS}
                    if any(getattr(existing, name) != value for name, value in shape.items()):
                        existing = replace(existing, **shape)
                        self._profiles[default_profile.id] = existing
                        seeded_any = True
                    if (
                        existing.download_repo is None and default_profile.download_repo is not None
                    ) or (
                        existing.download_gguf_file is None and default_profile.download_gguf_file is not None
                    ):
                        self._profiles[default_profile.id] = replace(
                            existing,
                            download_repo=existing.download_repo or default_profile.download_repo,
                            download_gguf_file=existing.download_gguf_file or default_profile.download_gguf_file,
                            download_mmproj_file=existing.download_mmproj_file or default_profile.download_mmproj_file,
                        )
                        seeded_any = True

        if self._auto_discover_local:
            discovered_updates = self.sync_discovered_local_models()
            if discovered_updates > 0:
                seeded_any = True

        active_id = meta.get("active_model_id")
        if active_id and active_id in self._profiles:
            self._active_model_id = active_id
        elif DEFAULT_MODEL_ID in self._profiles:
            self._active_model_id = DEFAULT_MODEL_ID
        else:
            self._active_model_id = next(iter(self._profiles))

        lkg_id = meta.get("last_known_good_model_id")
        if lkg_id and lkg_id in self._profiles:
            self._last_known_good_model_id = lkg_id
        else:
            self._last_known_good_model_id = self._active_model_id

        saved_override = str(meta.get("harness_override", "auto")).strip().lower()
        self._harness_override = (
            saved_override if saved_override in VALID_HARNESS_OVERRIDES else "auto"  # type: ignore[assignment]
        )

        if seeded_any or not meta:
            self._persist_all_locked()

    def _persist_profile_locked(self, profile: ModelProfile) -> None:
        if self._state is not None and hasattr(self._state, "save_model_profile"):
            self._state.save_model_profile(profile.id, profile.to_dict())
        elif self._storage_path is not None:
            self._write_json_locked()

    def _persist_meta_locked(self) -> None:
        if self._state is not None and hasattr(self._state, "save_model_registry_meta"):
            self._state.save_model_registry_meta(
                {
                    "active_model_id": self._active_model_id,
                    "last_known_good_model_id": self._last_known_good_model_id,
                    "harness_override": self._harness_override,
                }
            )
        elif self._storage_path is not None:
            self._write_json_locked()

    def _persist_all_locked(self) -> None:
        if self._state is not None and hasattr(self._state, "save_model_profile"):
            for profile in self._profiles.values():
                self._state.save_model_profile(profile.id, profile.to_dict())
            self._persist_meta_locked()
        elif self._storage_path is not None:
            self._write_json_locked()

    def _write_json_locked(self) -> None:
        assert self._storage_path is not None
        payload = {
            "schema_version": 1,
            "active_model_id": self._active_model_id,
            "last_known_good_model_id": self._last_known_good_model_id,
            "harness_override": self._harness_override,
            "profiles": {mid: p.to_dict() for mid, p in self._profiles.items()},
        }
        atomic_write_json(self._storage_path, payload)
