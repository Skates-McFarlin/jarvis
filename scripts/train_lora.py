"""Standalone offline/overnight CLI runner for Tier B Sleep Cycle LoRA training.

Usage (from repository root):
    .venv\\Scripts\\python.exe -X utf8 scripts\\train_lora.py --dry-run
    .venv\\Scripts\\python.exe -X utf8 scripts\\train_lora.py --export-only
    .venv\\Scripts\\python.exe -X utf8 scripts\\train_lora.py --base-model minicpm5-15b-a2.5b

Strict import boundary: never imports PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jarvis.config import Config, JarvisError  # noqa: E402
from jarvis.lora_dataset import export_behavior_dataset  # noqa: E402
from jarvis.lora_train import resolve_training_base_model, train_lora  # noqa: E402
from jarvis.model_server import build_llama_lifecycle  # noqa: E402
from jarvis.resource_governor import ResourceGovernor  # noqa: E402
from jarvis.state import State  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_lora",
        description="Offline Tier B Sleep Cycle behavior-only LoRA dataset export and Unsloth GGUF trainer.",
    )
    parser.add_argument("--config", type=Path, help="Path to jarvis.toml (defaults to jarvis.local.toml or jarvis.toml)")
    parser.add_argument("--dry-run", action="store_true", help="Run gates, export dataset, and verify plan without training")
    parser.add_argument("--export-only", action="store_true", help="Export the behavior-only JSONL dataset and exit")
    parser.add_argument("--base-model", help="Target base model ID (defaults to active ModelRegistry profile)")
    parser.add_argument("--base-model-path", type=Path, help="Optional explicit path to the base model GGUF")
    parser.add_argument("--dataset", type=Path, help="Optional pre-exported JSONL dataset path")
    parser.add_argument("--dataset-id", help="Optional custom dataset ID for export")
    parser.add_argument("--adapter-id", help="Optional versioned LoRA adapter ID")
    parser.add_argument("--scale", type=float, help="Optional LoRA adapter scale (> 0 and <= 2.0)")
    parser.add_argument("--min-ram-gib", type=float, help="Override [lora] min_ram_gib hardware gate")
    parser.add_argument("--allow-battery", action="store_true", help="Override [lora] require_ac for this run")
    return parser


def _default_config_path() -> Path:
    local = ROOT / "jarvis.local.toml"
    return local if local.is_file() else ROOT / "jarvis.toml"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = args.config if args.config is not None else _default_config_path()
        config = Config.load(config_path)
        state = State(config.state_dir / "jarvis.sqlite3", config.project)

        if args.export_only:
            base_id, _, _ = resolve_training_base_model(
                config,
                state,
                base_model_id=args.base_model,
                base_model_path=args.base_model_path,
            )
            exported = export_behavior_dataset(
                state,
                config.state_dir,
                base_model_id=base_id,
                dataset_id=args.dataset_id,
            )
            print(json.dumps(exported.to_dict(), ensure_ascii=False, indent=2))
            return 0

        governor = ResourceGovernor()
        lifecycle = build_llama_lifecycle(config)
        result = train_lora(
            config,
            state,
            dry_run=bool(args.dry_run),
            base_model_id=args.base_model,
            base_model_path=args.base_model_path,
            dataset_path=args.dataset,
            dataset_id=args.dataset_id,
            adapter_id=args.adapter_id,
            scale=args.scale,
            min_ram_gib=args.min_ram_gib,
            require_ac=False if args.allow_battery else None,
            governor=governor,
            lifecycle=lifecycle,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("status") in {"dry_run", "promoted"} else 1
    except JarvisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
