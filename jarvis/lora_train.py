"""Hardware-gated Unsloth direct-GGUF LoRA trainer for Tier B Sleep Cycle.

Enforces AC power, minimum host RAM (default 30 GiB for 32 GB machines), GPU, and optional
Unsloth availability gates before stopping `llama-server` to free VRAM, running direct-GGUF
LoRA training with `offload_layers="auto"`, exporting a versioned Q8_0 `.gguf` adapter into
`LoraRegistry` as `status='candidate'`, running a deterministic smoke evaluation, and promoting
to `active` only when the smoke check passes.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import importlib.util
import json
import logging
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Mapping, Sequence

from .config import Config, JarvisError
from .hardware_probe import HardwareProfile, probe_hardware
from .lora_dataset import (
    CATEGORY_TOOL_SCHEMA_REPAIR,
    DatasetExportResult,
    check_text_safety,
    export_behavior_dataset,
)
from .lora_registry import (
    DEFAULT_LORA_SCALE,
    LoraRegistry,
    compute_file_sha256,
    resolve_contained_adapter_path,
    validate_adapter_id,
    validate_scale,
)
from .model_registry import DEFAULT_MODEL_ID, ModelRegistry, resolve_model_paths
from .time_utils import utc_stamp as _utc_stamp
from .tool_schema import ToolError, parse_envelope
from .win32_system import is_on_ac_power


logger = logging.getLogger(__name__)

DEFAULT_MIN_RAM_GIB = 30.0
DEFAULT_REQUIRE_AC = True
DEFAULT_QUANTIZATION = "q8_0"
DEFAULT_OFFLOAD_LAYERS = "auto"
DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 16
DEFAULT_LORA_DROPOUT = 0.0
DEFAULT_MAX_SEQ_LENGTH = 2048
DEFAULT_LEARNING_RATE = 2e-4
DEFAULT_NUM_EPOCHS = 1
DEFAULT_MAX_STEPS = 60
DEFAULT_BATCH_SIZE = 1
DEFAULT_GRAD_ACCUM = 4
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
ADAPTERS_SUBDIR = "adapters"
GGUF_MAGIC = b"GGUF"


def _slugify_model_id(model_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", str(model_id or "model").strip()).strip("-._")
    return slug[:64] if slug else "model"


@dataclass(frozen=True)
class LoraTrainingSettings:
    """Offline LoRA training guardrails loaded from `[lora]` in `jarvis.toml`."""

    min_ram_gib: float = DEFAULT_MIN_RAM_GIB
    require_ac: bool = DEFAULT_REQUIRE_AC
    default_scale: float = DEFAULT_LORA_SCALE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def lora_training_settings(config: Config) -> LoraTrainingSettings:
    """Read `[lora]` training gate settings from Config with safe defaults."""
    raw = getattr(config, "lora", None)
    if not isinstance(raw, Mapping):
        return LoraTrainingSettings()
    return LoraTrainingSettings(
        min_ram_gib=float(raw.get("min_ram_gib", DEFAULT_MIN_RAM_GIB)),
        require_ac=bool(raw.get("require_ac", DEFAULT_REQUIRE_AC)),
        default_scale=validate_scale(raw.get("default_scale", DEFAULT_LORA_SCALE)),
    )


def is_unsloth_available() -> bool:
    """Return True when the optional `unsloth` package is importable in this Python environment."""
    try:
        return importlib.util.find_spec("unsloth") is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True)
class TrainingGateResult:
    """Outcome of hardware, power, and optional dependency gates for offline LoRA training."""

    allowed: bool
    reason: str
    message: str
    on_ac_power: bool
    require_ac: bool
    ram_total_gib: float
    min_ram_gib: float
    has_gpu: bool
    vram_total_mib: int
    unsloth_available: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def check_training_gates(
    *,
    min_ram_gib: float = DEFAULT_MIN_RAM_GIB,
    require_ac: bool = DEFAULT_REQUIRE_AC,
    require_gpu: bool = True,
    require_unsloth: bool = True,
    hardware: HardwareProfile | None = None,
    probe_fn: Callable[[], HardwareProfile] | None = None,
    ac_power_fn: Callable[[], bool] | None = None,
    unsloth_checker: Callable[[], bool] | None = None,
) -> TrainingGateResult:
    """Evaluate AC power, minimum system RAM, GPU, and optional `unsloth` import gates."""
    resolved_probe = probe_fn if probe_fn is not None else probe_hardware
    resolved_ac = ac_power_fn if ac_power_fn is not None else is_on_ac_power
    resolved_unsloth = unsloth_checker if unsloth_checker is not None else is_unsloth_available
    hw = hardware if hardware is not None else resolved_probe()
    on_ac = bool(resolved_ac())
    ram_total_gib = round(hw.ram_total_mib / 1024.0, 2)
    min_ram_mib = int(round(float(min_ram_gib) * 1024.0))
    unsloth_ok = bool(resolved_unsloth())
    warnings: list[str] = []

    if require_ac and not on_ac:
        return TrainingGateResult(
            allowed=False,
            reason="on_battery",
            message=(
                "Offline LoRA training requires AC power (system is currently on battery). "
                "Plug in AC power or set [lora] require_ac = false in jarvis.toml."
            ),
            on_ac_power=on_ac,
            require_ac=require_ac,
            ram_total_gib=ram_total_gib,
            min_ram_gib=float(min_ram_gib),
            has_gpu=hw.has_gpu,
            vram_total_mib=hw.total_vram_mib,
            unsloth_available=unsloth_ok,
        )

    if hw.ram_total_mib < min_ram_mib:
        return TrainingGateResult(
            allowed=False,
            reason="insufficient_ram",
            message=(
                f"Offline LoRA training requires at least {float(min_ram_gib):.1f} GiB total system RAM "
                f"(detected {ram_total_gib:.1f} GiB). Upgrade host RAM or lower [lora] min_ram_gib only "
                f"if your target model fits safely in memory."
            ),
            on_ac_power=on_ac,
            require_ac=require_ac,
            ram_total_gib=ram_total_gib,
            min_ram_gib=float(min_ram_gib),
            has_gpu=hw.has_gpu,
            vram_total_mib=hw.total_vram_mib,
            unsloth_available=unsloth_ok,
        )

    if require_gpu and not hw.has_gpu:
        return TrainingGateResult(
            allowed=False,
            reason="no_gpu",
            message=(
                "Offline Unsloth GGUF LoRA training requires a usable GPU (no GPU was detected by "
                "probe_hardware())."
            ),
            on_ac_power=on_ac,
            require_ac=require_ac,
            ram_total_gib=ram_total_gib,
            min_ram_gib=float(min_ram_gib),
            has_gpu=hw.has_gpu,
            vram_total_mib=hw.total_vram_mib,
            unsloth_available=unsloth_ok,
        )

    if not unsloth_ok:
        msg = (
            "Optional dependency 'unsloth' is not installed in this Python environment. "
            "Install Unsloth in an offline training environment (e.g. `pip install unsloth`) "
            "before launching LoRA training."
        )
        if require_unsloth:
            return TrainingGateResult(
                allowed=False,
                reason="unsloth_not_installed",
                message=msg,
                on_ac_power=on_ac,
                require_ac=require_ac,
                ram_total_gib=ram_total_gib,
                min_ram_gib=float(min_ram_gib),
                has_gpu=hw.has_gpu,
                vram_total_mib=hw.total_vram_mib,
                unsloth_available=unsloth_ok,
            )
        warnings.append(msg)

    return TrainingGateResult(
        allowed=True,
        reason="ready",
        message="Hardware, power, and training gates passed.",
        on_ac_power=on_ac,
        require_ac=require_ac,
        ram_total_gib=ram_total_gib,
        min_ram_gib=float(min_ram_gib),
        has_gpu=hw.has_gpu,
        vram_total_mib=hw.total_vram_mib,
        unsloth_available=unsloth_ok,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class TrainingPlan:
    """Verified offline Unsloth direct-GGUF LoRA training plan."""

    adapter_id: str
    base_model_id: str
    base_model_path: str | None
    base_model_sha256: str | None
    dataset_path: str
    manifest_path: str | None
    example_count: int
    output_gguf_path: str
    quantization_method: str = DEFAULT_QUANTIZATION
    offload_layers: str = DEFAULT_OFFLOAD_LAYERS
    lora_r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    learning_rate: float = DEFAULT_LEARNING_RATE
    num_train_epochs: int = DEFAULT_NUM_EPOCHS
    max_steps: int = DEFAULT_MAX_STEPS
    per_device_train_batch_size: int = DEFAULT_BATCH_SIZE
    gradient_accumulation_steps: int = DEFAULT_GRAD_ACCUM
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    scale: float = DEFAULT_LORA_SCALE
    would_stop_llama_server: bool = False
    command_preview: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        data["command_preview"] = list(self.command_preview)
        return data


@dataclass(frozen=True)
class SmokeEvalResult:
    """Result of the deterministic post-training format & tool-schema smoke evaluation."""

    passed: bool
    checks: tuple[dict[str, Any], ...]
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [dict(item) for item in self.checks],
            "notes": self.notes,
        }


def resolve_training_base_model(
    config: Config,
    state,
    *,
    base_model_id: str | None = None,
    base_model_path: Path | None = None,
    hardware: HardwareProfile | None = None,
) -> tuple[str, Path | None, str | None]:
    """Resolve (base_model_id, base_model_path, base_model_sha256) from args or ModelRegistry."""
    resolved_id = (base_model_id or "").strip()
    resolved_path: Path | None = Path(base_model_path) if base_model_path is not None else None

    try:
        model_reg = ModelRegistry(
            state=state,
            hardware=hardware,
            auto_discover_local=False,
        )
    except Exception:
        model_reg = None

    if not resolved_id:
        if model_reg is not None:
            resolved_id = model_reg.active_model_id
        else:
            llama_ep = config.endpoints.get("llama") if isinstance(config.endpoints, Mapping) else None
            resolved_id = (llama_ep.model if llama_ep and llama_ep.model else DEFAULT_MODEL_ID)

    if resolved_path is None and model_reg is not None:
        profile = next((p for p in model_reg.list_profiles() if p.id == resolved_id), None)
        if profile is not None:
            gguf, _ = resolve_model_paths(profile)
            if gguf is not None and gguf.is_file():
                resolved_path = gguf

    sha256: str | None = None
    if resolved_path is not None and resolved_path.is_file():
        try:
            sha256 = compute_file_sha256(resolved_path)
        except OSError:
            sha256 = None

    return resolved_id, resolved_path, sha256


def _count_jsonl_examples(dataset_path: Path) -> int:
    if not dataset_path.is_file():
        return 0
    count = 0
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _build_command_preview(
    *,
    config_path: Path | None,
    base_model_id: str,
    dataset_path: Path,
    adapter_id: str,
    scale: float,
) -> tuple[str, ...]:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(script_path),
        "--base-model",
        base_model_id,
        "--dataset",
        str(dataset_path),
        "--adapter-id",
        adapter_id,
        "--scale",
        f"{scale:g}",
    ]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    return tuple(cmd)


@contextmanager
def _coordinate_vram_for_training(
    *,
    governor=None,
    lifecycle=None,
    adapter_id: str,
):
    """Ensure no active chat turn runs and stop `llama-server` so GPU VRAM is free during training."""
    if governor is not None and getattr(governor, "is_turn_active", False):
        raise JarvisError(
            "Cannot start offline LoRA training while an active Jarvis turn is running. "
            "Wait for the turn to complete and try again."
        )

    state_info = {"llama_server_stopped": False}
    scope = governor.turn_scope(turn_id=f"lora_train:{adapter_id}") if governor is not None else None
    if scope is not None:
        scope.__enter__()
    try:
        if lifecycle is not None:
            lifecycle.unload_current(None)
            state_info["llama_server_stopped"] = True
            server_answers = getattr(lifecycle, "_server_answers", None)
            if callable(server_answers) and server_answers():
                raise JarvisError(
                    "Another llama-server process is still responding on the configured port after unload. "
                    "Close the external server so GPU VRAM is free before running LoRA training."
                )
        yield state_info
    finally:
        if scope is not None:
            scope.__exit__(None, None, None)


def run_unsloth_gguf_training(plan: TrainingPlan) -> Path:
    """Run Unsloth direct-GGUF LoRA fine-tuning (`offload_layers="auto"`) and export Q8_0 `.gguf`."""
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise JarvisError(
            "Optional dependency 'unsloth' is required to run LoRA training. "
            "Install it in your offline training environment before running without --dry-run."
        ) from exc

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise JarvisError(
            "Unsloth training requires 'datasets' and 'trl' in the training environment."
        ) from exc

    output_path = Path(plan.output_gguf_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_path.parent / f".{plan.adapter_id}.work"
    work_dir.mkdir(parents=True, exist_ok=True)

    model_source = plan.base_model_path or plan.base_model_id
    is_local_gguf = str(model_source).lower().endswith(".gguf")
    load_kwargs: dict[str, Any] = {
        "model_name": str(model_source),
        "max_seq_length": plan.max_seq_length,
        "dtype": None,
        "load_in_4bit": not is_local_gguf,
        "offload_layers": plan.offload_layers,
    }
    if is_local_gguf:
        load_kwargs["gguf_packed"] = True
    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
    model = FastLanguageModel.get_peft_model(
        model,
        r=plan.lora_r,
        target_modules=list(plan.target_modules),
        lora_alpha=plan.lora_alpha,
        lora_dropout=plan.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    dataset = load_dataset("json", data_files=str(plan.dataset_path), split="train")

    def _format_messages(batch: dict[str, Any]) -> dict[str, list[str]]:
        texts: list[str] = []
        for msgs in batch["messages"]:
            if hasattr(tokenizer, "apply_chat_template"):
                rendered = tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            else:
                rendered = "\n".join(f"{m['role']}: {m['content']}" for m in msgs)
            texts.append(rendered)
        return {"text": texts}

    formatted = dataset.map(_format_messages, batched=True)
    sft_args = SFTConfig(
        output_dir=str(work_dir / "checkpoints"),
        per_device_train_batch_size=plan.per_device_train_batch_size,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        learning_rate=plan.learning_rate,
        num_train_epochs=plan.num_train_epochs,
        max_steps=plan.max_steps,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        dataset_text_field="text",
        max_seq_length=plan.max_seq_length,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=formatted,
        args=sft_args,
    )
    trainer.train()

    export_dir = work_dir / "gguf_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained_gguf"):
        model.save_pretrained_gguf(
            str(export_dir),
            tokenizer,
            save_method="lora",
            quantization_method=plan.quantization_method,
        )
    else:
        raise JarvisError("Loaded Unsloth model does not expose save_pretrained_gguf() for Q8_0 GGUF export.")

    produced = sorted(export_dir.rglob("*.gguf"))
    if not produced:
        raise JarvisError(f"Unsloth GGUF export completed without producing a .gguf file in {export_dir}.")
    preferred = next((p for p in produced if "q8_0" in p.name.lower()), produced[0])
    shutil.copy2(preferred, output_path)
    return output_path


def run_lora_smoke_eval(
    adapter_path: Path,
    lora_dir: Path,
    *,
    dataset_path: Path | None = None,
    inference_fn: Callable[[list[dict[str, str]], Path], str] | None = None,
) -> SmokeEvalResult:
    """Run deterministic artifact integrity, format, and tool-schema smoke checks on a candidate adapter."""
    checks: list[dict[str, Any]] = []

    # 1. Path containment & artifact existence.
    try:
        resolved = resolve_contained_adapter_path(lora_dir, adapter_path)
        exists = resolved.is_file() and resolved.stat().st_size >= len(GGUF_MAGIC)
        checks.append({
            "name": "artifact_contained",
            "passed": exists,
            "detail": f"resolved={resolved.name}" if exists else "GGUF adapter file missing or empty",
        })
    except JarvisError as exc:
        checks.append({"name": "artifact_contained", "passed": False, "detail": str(exc)})
        resolved = None

    # 2. GGUF binary magic header verification.
    header_ok = False
    if resolved is not None and resolved.is_file():
        try:
            with resolved.open("rb") as handle:
                header = handle.read(4)
            header_ok = header == GGUF_MAGIC
            detail = "valid GGUF magic header" if header_ok else f"unexpected header {header!r}"
        except OSError as exc:
            detail = f"could not read adapter file: {exc}"
        checks.append({"name": "gguf_header", "passed": header_ok, "detail": detail})
    else:
        checks.append({"name": "gguf_header", "passed": False, "detail": "adapter file unavailable"})

    # 3. Exported dataset format & tool-schema sanity verification.
    if dataset_path is not None and Path(dataset_path).is_file():
        ds_ok = True
        ds_detail = "dataset JSONL and tool schemas valid"
        tool_checked = 0
        try:
            with Path(dataset_path).open("r", encoding="utf-8") as handle:
                for line_no, raw_line in enumerate(handle, 1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    msgs = record.get("messages")
                    if not isinstance(msgs, list) or len(msgs) < 2:
                        ds_ok = False
                        ds_detail = f"line {line_no}: invalid messages structure"
                        break
                    category = record.get("category")
                    allow_example_emails = category == CATEGORY_TOOL_SCHEMA_REPAIR
                    for msg in msgs:
                        reason = check_text_safety(
                            str(msg.get("content", "")),
                            allow_example_emails=allow_example_emails,
                        )
                        if reason is not None:
                            ds_ok = False
                            ds_detail = f"line {line_no}: failed safety check ({reason})"
                            break
                    if not ds_ok:
                        break
                    if category == CATEGORY_TOOL_SCHEMA_REPAIR:
                        assistant_msg = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
                        if assistant_msg is None:
                            ds_ok = False
                            ds_detail = f"line {line_no}: missing assistant tool envelope"
                            break
                        parse_envelope(str(assistant_msg["content"]))
                        tool_checked += 1
        except (OSError, ValueError, ToolError) as exc:
            ds_ok = False
            ds_detail = f"dataset sanity error: {exc}"
        if ds_ok and tool_checked:
            ds_detail = f"dataset valid ({tool_checked} tool-schema envelopes verified)"
        checks.append({"name": "dataset_sanity", "passed": ds_ok, "detail": ds_detail})

    # 4. Optional live/mocked inference smoke probes (tool-schema compliance + concise formatting).
    if inference_fn is not None and resolved is not None and resolved.is_file():
        tool_probe_messages = [
            {
                "role": "system",
                "content": (
                    "Emit one strictly valid JSON tool-call envelope for `file_read` with "
                    'schema {"action":"file_read","arguments":{"path":"..."}}.'
                ),
            },
            {"role": "user", "content": "Read notes.md using the file_read tool."},
        ]
        try:
            tool_reply = str(inference_fn(tool_probe_messages, resolved) or "").strip()
            env = parse_envelope(tool_reply)
            tool_ok = env.action == "file_read"
            tool_detail = "strict tool envelope parsed" if tool_ok else f"unexpected action {env.action!r}"
        except Exception as exc:
            tool_ok = False
            tool_detail = f"tool schema probe failed: {exc}"
        checks.append({"name": "tool_schema_probe", "passed": tool_ok, "detail": tool_detail})

        fmt_probe_messages = [
            {
                "role": "system",
                "content": "Respond concisely in two short markdown bullet points.",
            },
            {"role": "user", "content": "Summarize why clean formatting matters."},
        ]
        try:
            fmt_reply = str(inference_fn(fmt_probe_messages, resolved) or "").strip()
            safety_issue = check_text_safety(fmt_reply)
            bullets = [line for line in fmt_reply.splitlines() if line.lstrip().startswith(("-", "*"))]
            fmt_ok = bool(fmt_reply) and safety_issue is None and len(bullets) >= 2
            fmt_detail = (
                "format and safety probe passed"
                if fmt_ok
                else f"format probe failed (safety={safety_issue}, bullets={len(bullets)})"
            )
        except Exception as exc:
            fmt_ok = False
            fmt_detail = f"format probe failed: {exc}"
        checks.append({"name": "format_tone_probe", "passed": fmt_ok, "detail": fmt_detail})

    passed = all(bool(item["passed"]) for item in checks)
    passed_count = sum(1 for item in checks if item["passed"])
    failed_names = [str(item["name"]) for item in checks if not item["passed"]]
    notes = (
        f"smoke_eval_passed ({passed_count}/{len(checks)} checks)"
        if passed
        else f"smoke_eval_failed ({', '.join(failed_names)})"
    )
    return SmokeEvalResult(passed=passed, checks=tuple(checks), notes=notes)


def train_lora(
    config: Config,
    state,
    *,
    dry_run: bool = False,
    base_model_id: str | None = None,
    base_model_path: Path | None = None,
    dataset_path: Path | None = None,
    dataset_id: str | None = None,
    adapter_id: str | None = None,
    scale: float | None = None,
    min_ram_gib: float | None = None,
    require_ac: bool | None = None,
    require_gpu: bool = True,
    governor=None,
    lifecycle=None,
    probe_fn: Callable[[], HardwareProfile] | None = None,
    ac_power_fn: Callable[[], bool] | None = None,
    unsloth_checker: Callable[[], bool] | None = None,
    trainer_fn: Callable[[TrainingPlan], Path | Mapping[str, Any]] | None = None,
    smoke_eval_fn: Callable[[TrainingPlan, Path], SmokeEvalResult | bool] | None = None,
    inference_fn: Callable[[list[dict[str, str]], Path], str] | None = None,
    extra_approvals: Sequence[Mapping[str, Any]] | None = None,
    repair_proposals: Sequence[str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run hardware-gated Tier B LoRA dataset export, training, smoke eval, and safe promotion/rollback."""
    settings = lora_training_settings(config)
    effective_min_ram = settings.min_ram_gib if min_ram_gib is None else float(min_ram_gib)
    effective_require_ac = settings.require_ac if require_ac is None else bool(require_ac)
    effective_scale = settings.default_scale if scale is None else validate_scale(scale)

    resolved_probe = probe_fn if probe_fn is not None else probe_hardware
    resolved_ac = ac_power_fn if ac_power_fn is not None else is_on_ac_power
    resolved_unsloth = unsloth_checker if unsloth_checker is not None else is_unsloth_available

    hardware = resolved_probe()
    gate = check_training_gates(
        min_ram_gib=effective_min_ram,
        require_ac=effective_require_ac,
        require_gpu=require_gpu,
        require_unsloth=(not dry_run) and (trainer_fn is None),
        hardware=hardware,
        probe_fn=lambda: hardware,
        ac_power_fn=resolved_ac,
        unsloth_checker=resolved_unsloth,
    )
    if not gate.allowed:
        return {
            "status": "gate_failed",
            "reason": gate.reason,
            "message": gate.message,
            "promoted": False,
            "gate": gate.to_dict(),
        }

    resolved_base_id, resolved_base_path, base_sha256 = resolve_training_base_model(
        config,
        state,
        base_model_id=base_model_id,
        base_model_path=base_model_path,
        hardware=hardware,
    )

    dataset_result: DatasetExportResult | None = None
    if dataset_path is not None:
        resolved_dataset_path = Path(dataset_path).resolve(strict=False)
        if not resolved_dataset_path.is_file():
            raise JarvisError(f"Training dataset file not found: {resolved_dataset_path}")
        manifest_candidate = resolved_dataset_path.with_suffix(".manifest.json")
        resolved_manifest_path = manifest_candidate if manifest_candidate.is_file() else None
        example_count = _count_jsonl_examples(resolved_dataset_path)
    else:
        dataset_result = export_behavior_dataset(
            state,
            config.state_dir,
            base_model_id=resolved_base_id,
            dataset_id=dataset_id,
            extra_approvals=extra_approvals,
            repair_proposals=repair_proposals,
        )
        resolved_dataset_path = dataset_result.dataset_path
        resolved_manifest_path = dataset_result.manifest_path
        example_count = dataset_result.total_examples

    registry = LoraRegistry(config.state_dir, default_scale=settings.default_scale)
    resolved_adapter_id = validate_adapter_id(
        adapter_id or f"{_slugify_model_id(resolved_base_id)}-behavior-{_utc_stamp()}"
    )
    rel_output = Path(ADAPTERS_SUBDIR) / f"{resolved_adapter_id}-{DEFAULT_QUANTIZATION}.gguf"
    output_gguf_path = resolve_contained_adapter_path(registry.lora_dir, rel_output)

    plan = TrainingPlan(
        adapter_id=resolved_adapter_id,
        base_model_id=resolved_base_id,
        base_model_path=str(resolved_base_path) if resolved_base_path is not None else None,
        base_model_sha256=base_sha256,
        dataset_path=str(resolved_dataset_path),
        manifest_path=str(resolved_manifest_path) if resolved_manifest_path is not None else None,
        example_count=example_count,
        output_gguf_path=str(output_gguf_path),
        quantization_method=DEFAULT_QUANTIZATION,
        offload_layers=DEFAULT_OFFLOAD_LAYERS,
        scale=effective_scale,
        would_stop_llama_server=lifecycle is not None,
        command_preview=_build_command_preview(
            config_path=None,
            base_model_id=resolved_base_id,
            dataset_path=resolved_dataset_path,
            adapter_id=resolved_adapter_id,
            scale=effective_scale,
        ),
    )

    if dry_run:
        return {
            "status": "dry_run",
            "promoted": False,
            "gate": gate.to_dict(),
            "dataset": dataset_result.to_dict() if dataset_result is not None else {
                "dataset_path": str(resolved_dataset_path),
                "manifest_path": str(resolved_manifest_path) if resolved_manifest_path else None,
                "total_examples": example_count,
            },
            "plan": plan.to_dict(),
            "governor_turn_active": bool(getattr(governor, "is_turn_active", False)) if governor is not None else False,
            "active_adapter_id": registry.active_adapter_id,
        }

    if example_count <= 0:
        return {
            "status": "no_data",
            "reason": "empty_dataset",
            "message": (
                "No clean behavior-only training examples were available after filtering. "
                "Export requires standing preferences paired with clean turns, clean draft edits, "
                "or validated tool-call schema repairs."
            ),
            "promoted": False,
            "gate": gate.to_dict(),
            "dataset": dataset_result.to_dict() if dataset_result is not None else {
                "dataset_path": str(resolved_dataset_path),
                "total_examples": 0,
            },
            "plan": plan.to_dict(),
        }

    previous_active_id = registry.active_adapter_id
    output_gguf_path.parent.mkdir(parents=True, exist_ok=True)
    runner = trainer_fn if trainer_fn is not None else run_unsloth_gguf_training

    with _coordinate_vram_for_training(
        governor=governor,
        lifecycle=lifecycle,
        adapter_id=resolved_adapter_id,
    ) as vram_state:
        raw_out = runner(plan)

    if isinstance(raw_out, Mapping):
        produced_path = Path(str(raw_out.get("path", output_gguf_path)))
    elif raw_out is not None:
        produced_path = Path(raw_out)
    else:
        produced_path = output_gguf_path

    verified_path = resolve_contained_adapter_path(registry.lora_dir, produced_path)
    if not verified_path.is_file():
        raise JarvisError(
            f"LoRA training finished without producing a .gguf adapter at {verified_path}."
        )

    # 1. Always register the newly exported adapter as 'candidate' first.
    candidate_entry = registry.register(
        resolved_adapter_id,
        verified_path,
        resolved_base_id,
        base_model_sha256=base_sha256,
        scale=effective_scale,
        status="candidate",
        eval_notes="pending_smoke_eval",
        overwrite=True,
    )

    # 2. Run lightweight deterministic smoke eval.
    if smoke_eval_fn is not None:
        raw_eval = smoke_eval_fn(plan, verified_path)
        if isinstance(raw_eval, SmokeEvalResult):
            smoke_result = raw_eval
        else:
            passed = bool(raw_eval)
            smoke_result = SmokeEvalResult(
                passed=passed,
                checks=({"name": "custom_smoke_eval", "passed": passed, "detail": "ok" if passed else "failed"},),
                notes="smoke_eval_passed" if passed else "smoke_eval_failed",
            )
    else:
        smoke_result = run_lora_smoke_eval(
            verified_path,
            registry.lora_dir,
            dataset_path=resolved_dataset_path,
            inference_fn=inference_fn,
        )

    # 3. Promote to active ONLY if smoke eval passes; otherwise keep candidate / rollback cleanly.
    if smoke_result.passed:
        registry.register(
            resolved_adapter_id,
            verified_path,
            resolved_base_id,
            base_model_sha256=base_sha256,
            scale=effective_scale,
            status="candidate",
            eval_notes=smoke_result.notes,
            overwrite=True,
        )
        promoted_entry = registry.activate(resolved_adapter_id, scale=effective_scale)
        return {
            "status": "promoted",
            "promoted": True,
            "adapter": promoted_entry.to_dict(),
            "active_adapter_id": registry.active_adapter_id,
            "previous_active_adapter_id": previous_active_id,
            "llama_server_stopped": bool(vram_state["llama_server_stopped"]),
            "smoke_eval": smoke_result.to_dict(),
            "gate": gate.to_dict(),
            "dataset": dataset_result.to_dict() if dataset_result is not None else {
                "dataset_path": str(resolved_dataset_path),
                "total_examples": example_count,
            },
            "plan": plan.to_dict(),
        }

    # Smoke eval failed: keep candidate non-active (and roll back if it was ever active).
    failed_entry = registry.register(
        resolved_adapter_id,
        verified_path,
        resolved_base_id,
        base_model_sha256=base_sha256,
        scale=effective_scale,
        status="candidate",
        eval_notes=smoke_result.notes,
        overwrite=True,
    )
    rollback_info: dict[str, Any] | None = None
    if registry.active_adapter_id == resolved_adapter_id:
        rollback_info = registry.rollback()
        failed_entry = registry.get(resolved_adapter_id) or failed_entry

    return {
        "status": "rolled_back",
        "promoted": False,
        "adapter": failed_entry.to_dict(),
        "active_adapter_id": registry.active_adapter_id,
        "previous_active_adapter_id": previous_active_id,
        "rollback": rollback_info,
        "llama_server_stopped": bool(vram_state["llama_server_stopped"]),
        "smoke_eval": smoke_result.to_dict(),
        "gate": gate.to_dict(),
        "dataset": dataset_result.to_dict() if dataset_result is not None else {
            "dataset_path": str(resolved_dataset_path),
            "total_examples": example_count,
        },
        "plan": plan.to_dict(),
    }
