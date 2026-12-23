"""Model profile schemas, tuning configuration, and pinned catalog file digests.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping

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

VALID_ARCHITECTURES = frozenset({"dense", "moe"})
VALID_KV_TYPES = frozenset({"f16", "q8_0", "q4_0"})
VALID_FLASH_ATTN = frozenset({"auto", "on", "off"})
VALID_MMPROJ_PLACEMENTS = frozenset({"gpu", "cpu", "ondemand", "disabled"})
VALID_MOE_OVERRIDE_MODES = frozenset({"flag", "ot"})
VALID_LAZY_MODES = frozenset({"off", "on"})
VALID_SPEC_TYPES = frozenset({"none", "draft-mtp"})

# Qwen 3.5 9B layers alternate three linear-attention layers with one full-attention layer, and
# only the 8 full-attention layers keep a per-token cache: 8 layers x 4 KV heads x (256 + 256) x 2 bytes.
_QWEN35_9B_KV_BYTES_PER_TOKEN_F16 = 8 * 4 * (256 + 256) * 2
# Qwen 3.5 35B-A3B alternates 3 linear-attention layers with 1 full-attention layer across 40 layers:
# 10 full-attention layers x 2 KV heads x (256 + 256) x 2 bytes.
_QWEN35_35B_KV_BYTES_PER_TOKEN_F16 = 10 * 2 * (256 + 256) * 2
# Qwen 4 35B-A3B uses 10 x (3 Gated DeltaNet -> 1 Qwen Sparse Attention) across 40 layers:
# 10 sparse-attention layers x 2 KV heads x (256 + 256) x 2 bytes.
_QWEN4_35B_KV_BYTES_PER_TOKEN_F16 = 10 * 2 * (256 + 256) * 2

# Built-in model IDs in preferred display order.
MODEL_ID_MINICPM_15B_MOE = "minicpm5-15b-a2.5b"
MODEL_ID_QWEN_9B = "qwen-3.5-9b"
MODEL_ID_QWEN4_35B_MOE = "qwen4-35b-a3b"
MODEL_ID_QWEN_35B_MOE = "qwen-3.5-35b-a3b"
MODEL_ID_GEMMA_26B_MOE = "gemma-4-26b-a4b"

DEFAULT_MODEL_ID = MODEL_ID_MINICPM_15B_MOE

# Former built-in models, removed from saved registries on load.
RETIRED_MODEL_IDS = ("gemma-4-e4b", "lfm2.5-8b-a1b", "ornith-1.0-9b")


@dataclass(frozen=True)
class ModelFilePin:
    """The exact published file a catalog download must match."""

    revision: str  # Hugging Face commit
    size: int
    sha256: str


_QWEN_REVISION = "3885219b6810b007914f3a7950a8d1b469d598a5"
_QWEN4_REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"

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
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"): ModelFilePin(
        _QWEN4_REVISION, 20516282464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
    ("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"): ModelFilePin(
        _QWEN4_REVISION, 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    ("unsloth/Qwen4-35B-A3B-GGUF", "mmproj-F16.gguf"): ModelFilePin(
        _QWEN4_REVISION, 899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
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
    lazy_mode: str = "off"  # "off" | "on" (--lazy-mode on for on-demand engram / PLE mmap streaming)
    spec_type: str | None = None  # None | "draft-mtp" (built-in MTP speculative decoding)
    spec_draft_n_max: int = 2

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
        if str(self.lazy_mode).strip().lower() not in VALID_LAZY_MODES:
            raise JarvisError("Lazy mode must be 'off' or 'on'.")
        if self.spec_type is not None and str(self.spec_type).strip().lower() not in VALID_SPEC_TYPES:
            raise JarvisError("Speculative decoding type must be 'none' or 'draft-mtp'.")
        if not (1 <= int(self.spec_draft_n_max) <= 16):
            raise JarvisError("Speculative draft token count must be between 1 and 16.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ModelTuningConfig:
        raw = data or {}
        raw_spec = raw.get("spec_type")
        spec_type = str(raw_spec).strip().lower() if raw_spec else None
        if spec_type == "none":
            spec_type = None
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
            lazy_mode=str(raw.get("lazy_mode", "off")).strip().lower() or "off",
            spec_type=spec_type,
            spec_draft_n_max=int(raw.get("spec_draft_n_max", 2)),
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
    download_extra_files: tuple[str, ...] = ()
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
        name = re.sub(r"-\d{5}-of-\d{5}$", "", name)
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
        lora_path: str | Path | None = None,
        lora_scale: float = 1.0,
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
        elif tuning.lazy_mode == "on":
            cmd.extend(("--load-mode", "mmap", "--lazy-mode", "on"))

        if tuning.gpu_layers > 0 and backend == "cuda":
            cmd.extend(("--device", "CUDA0"))

        if self.sampling.min_p is not None:
            cmd.extend(("--min-p", str(self.sampling.min_p)))

        if self.sampling.chat_template:
            cmd.extend(("--chat-template", self.sampling.chat_template))

        if self.capabilities.thinking_mode and self.sampling.reasoning_format:
            cmd.extend(("--reasoning-format", self.sampling.reasoning_format))

        if tuning.spec_type and tuning.spec_type != "none":
            cmd.extend(("--spec-type", tuning.spec_type, "--spec-draft-n-max", str(int(tuning.spec_draft_n_max))))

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

        if lora_path is not None and str(lora_path).strip():
            if (
                isinstance(lora_scale, bool)
                or not isinstance(lora_scale, (int, float))
                or not math.isfinite(lora_scale)
                or float(lora_scale) <= 0.0
                or float(lora_scale) > 2.0
            ):
                raise JarvisError("LoRA scale must be greater than 0 and at most 2.0.")
            resolved_lora = Path(lora_path)
            scale = float(lora_scale)
            if math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-9):
                cmd.extend(("--lora", str(resolved_lora)))
            else:
                cmd.extend(("--lora-scaled", str(resolved_lora), str(scale)))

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
        base_history_pairs = int(hw.get("_base_max_history_pairs", config.max_history_pairs))
        hw["_base_max_history_pairs"] = base_history_pairs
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
        hw["lazy_mode"] = self.tuning.lazy_mode
        hw["spec_type"] = self.tuning.spec_type or "none"
        hw["spec_draft_n_max"] = int(self.tuning.spec_draft_n_max)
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
        max_history_pairs = (
            max(base_history_pairs, int(harness.max_history_pairs))
            if harness.max_history_pairs is not None
            else base_history_pairs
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
            max_history_pairs=max_history_pairs,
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
            "download_extra_files": list(self.download_extra_files),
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
            download_extra_files=tuple(str(item) for item in (data.get("download_extra_files") or ()) if item),
            harness_tier=str(data.get("harness_tier", "compact")).strip().lower() or "compact",
        )

