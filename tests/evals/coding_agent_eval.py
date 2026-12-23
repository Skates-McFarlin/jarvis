"""Reproducible local coding-agent benchmark suite (harness or live llama.cpp/Ollama mode).

Usage:
    python -m tests.evals.coding_agent_eval --mode harness
    python -m tests.evals.coding_agent_eval --mode live --backend llama --mode-name fast
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from jarvis.agent_loop import CodingAgent
from jarvis.config import Config
from jarvis.runtime import Llama, Result, make_runtime
from jarvis.state import State
from tests.baseline import ROOT


@dataclass(frozen=True)
class CodingEvalTask:
    id: str
    description: str
    files: dict[str, str]
    prompt: str
    verify: Callable[[Path], bool]
    scripted_replies: tuple[Result, ...] = ()


def _default_tasks() -> list[CodingEvalTask]:
    return [
        CodingEvalTask(
            id="fix_bug_and_test",
            description="Fix an off-by-one bug in a Python module and verify with source check.",
            files={
                "math_ops.py": "def sum_inclusive(n: int) -> int:\n    return sum(range(1, n))\n",
                "test_math_ops.py": "from math_ops import sum_inclusive\n\ndef test_sum():\n    assert sum_inclusive(5) == 15\n",
            },
            prompt="Fix the off-by-one bug in math_ops.py so sum_inclusive(5) returns 15.",
            verify=lambda root: "range(1, n + 1)" in (root / "math_ops.py").read_text(encoding="utf-8"),
            scripted_replies=(
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{"index": 0, "id": "e1_0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"math_ops.py"}'}}],
                ),
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "e1_1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "math_ops.py",
                                "before": "return sum(range(1, n))",
                                "after": "return sum(range(1, n + 1))",
                            }),
                        },
                    }],
                ),
                Result(text="Fixed sum_inclusive to include n.", finish_reason="stop"),
            ),
        ),
        CodingEvalTask(
            id="cross_file_rename",
            description="Rename a constant across two files so static imports pass.",
            files={
                "config_mod.py": 'APP_TITLE = "Old"\n',
                "ui_mod.py": "from config_mod import APP_TITLE\n\ndef banner():\n    return APP_TITLE\n",
            },
            prompt="Rename APP_TITLE to PRODUCT_TITLE with value 'Jarvis' in both config_mod.py and ui_mod.py.",
            verify=lambda root: (
                'PRODUCT_TITLE = "Jarvis"' in (root / "config_mod.py").read_text(encoding="utf-8")
                and "from config_mod import PRODUCT_TITLE" in (root / "ui_mod.py").read_text(encoding="utf-8")
            ),
            scripted_replies=(
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[
                        {"index": 0, "id": "e2_0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"config_mod.py"}'}},
                        {"index": 1, "id": "e2_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"ui_mod.py"}'}},
                    ],
                ),
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "e2_2",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "config_mod.py",
                                "before": 'APP_TITLE = "Old"',
                                "after": 'PRODUCT_TITLE = "Jarvis"',
                            }),
                        },
                    }],
                ),
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "e2_3",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "ui_mod.py",
                                "before": "from config_mod import APP_TITLE\n\ndef banner():\n    return APP_TITLE",
                                "after": "from config_mod import PRODUCT_TITLE\n\ndef banner():\n    return PRODUCT_TITLE",
                            }),
                        },
                    }],
                ),
                Result(text="Renamed APP_TITLE to PRODUCT_TITLE across both files.", finish_reason="stop"),
            ),
        ),
        CodingEvalTask(
            id="create_new_helper",
            description="Create a new helper file and export a function.",
            files={"README.md": "# Mini Project\n"},
            prompt="Create utils.py containing a function slugify(text: str) -> str that lowercases and replaces spaces with hyphens.",
            verify=lambda root: (root / "utils.py").is_file() and "def slugify" in (root / "utils.py").read_text(encoding="utf-8"),
            scripted_replies=(
                Result(
                    finish_reason="tool_calls",
                    tool_calls=[{
                        "index": 0,
                        "id": "e3_0",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({
                                "path": "utils.py",
                                "content": "def slugify(text: str) -> str:\n    return '-'.join(text.strip().lower().split())\n",
                            }),
                        },
                    }],
                ),
                Result(text="Created utils.py with slugify().", finish_reason="stop"),
            ),
        ),
    ]


class _HarnessLlama(Llama):
    def __init__(self, endpoint, replies: tuple[Result, ...]) -> None:
        super().__init__(endpoint, 30.0, 24576)
        self._replies = iter(replies)

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        reply = next(self._replies)
        if on_text is not None and reply.text and not reply.tool_calls:
            on_text(reply.text)
        return reply


def run_coding_eval(
    *,
    mode: str = "harness",
    config_path: Path | None = None,
    backend: str | None = None,
    inference_mode: str = "fast",
    max_steps: int = 16,
) -> dict[str, Any]:
    """Execute the coding-agent evaluation suite and return structured pass/step/latency metrics."""
    base_cfg = Config.load(config_path or (ROOT / "jarvis.toml"))
    resolved_backend = backend or base_cfg.backend
    tasks = _default_tasks()
    results: list[dict[str, Any]] = []
    suite_start = time.monotonic()

    for task in tasks:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo = tmp_path / "repo"
            repo.mkdir()
            for rel_path, content in task.files.items():
                target = repo / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            cfg = replace(base_cfg, state_dir=tmp_path / "state")
            state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
            if mode == "harness":
                runtime = _HarnessLlama(cfg.endpoints["llama"], task.scripted_replies)
            else:
                runtime = make_runtime(cfg, resolved_backend)

            agent = CodingAgent(
                cfg,
                state,
                runtime,
                repo,
                permission_mode="auto_edit",
                enable_web=False,
                verify_stop_hooks=True,
                max_steps=max_steps,
                mode=inference_mode,
            )
            t0 = time.monotonic()
            error = ""
            try:
                outcome = agent.run(task.prompt)
                verified_goal = bool(task.verify(repo))
                passed = bool(verified_goal and outcome.verified)
                results.append({
                    "id": task.id,
                    "passed": passed,
                    "goal_verified": verified_goal,
                    "stop_hooks_verified": outcome.verified,
                    "steps": outcome.steps,
                    "tool_calls": len(outcome.tool_calls),
                    "modified_files": outcome.modified_files,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
                })
            except Exception as exc:
                error = str(exc)
                results.append({
                    "id": task.id,
                    "passed": False,
                    "goal_verified": False,
                    "stop_hooks_verified": False,
                    "steps": 0,
                    "tool_calls": 0,
                    "modified_files": [],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000, 2),
                    "error": error,
                })
            finally:
                agent.close()

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "mode": mode,
        "backend": resolved_backend,
        "inference_mode": inference_mode,
        "total": len(results),
        "passed": passed_count,
        "pass_rate": round(passed_count / max(1, len(results)), 4),
        "total_elapsed_ms": round((time.monotonic() - suite_start) * 1000, 2),
        "tasks": results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("harness", "live"), default="harness")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--backend", choices=("llama", "ollama"))
    ap.add_argument("--mode-name", choices=("fast", "thinking"), default="fast")
    ap.add_argument("--max-steps", type=int, default=16)
    args = ap.parse_args(argv)
    report = run_coding_eval(
        mode=args.mode,
        config_path=args.config,
        backend=args.backend,
        inference_mode=args.mode_name,
        max_steps=args.max_steps,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
