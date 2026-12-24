"""Reproducible local coding-agent benchmark suite (harness or live llama.cpp/Ollama mode).

Usage:
    python -m tests.evals.coding_agent_eval --mode harness
    python -m tests.evals.coding_agent_eval --mode live --backend llama --mode-name fast
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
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
    # More messages in the same session.
    follow_ups: tuple[str, ...] = ()
    # What the last reply must say.
    verify_reply: Callable[[str], bool] = lambda _text: True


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


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=60)


def _tests_pass(root: Path, test_file: str, original: str) -> bool:
    """The project's own test passes, and the agent did not rewrite it."""
    return ((root / test_file).read_text(encoding="utf-8") == original
            and _run(root, "-m", "pytest", "-q", "-p", "no:cacheprovider", test_file).returncode == 0)


_CART_TEST = """from cart import total


def test_discount_applies_from_ten_items():
    assert total([(2.0, 10)]) == 18.0


def test_no_discount_below_ten():
    assert total([(2.0, 9)]) == 18.0


def test_empty_cart():
    assert total([]) == 0
"""
_REPORT_TEST = """from orders import order_line
from refunds import refund_line


def test_lines():
    assert order_line(1234.5) == "Order: $1,234.50"
    assert refund_line(0.5) == "Refund: $0.50"
"""
_LONG_FILE = "".join(f"SETTING_{index} = {index}\n" for index in range(1, 701))


_FAILED_JOB = "2601"


def _live_tasks() -> list[CodingEvalTask]:
    """Everyday tasks that need a real model. Each is judged by running the result."""

    def big_file(root: Path) -> bool:
        path = root / "inventory.py"
        if not path.is_file() or len(path.read_text(encoding="utf-8").splitlines()) < 150:
            return False
        shown = _run(root, "inventory.py", "--help")
        return shown.returncode == 0 and all(
            word in shown.stdout for word in ("add", "remove", "list", "search", "update"))

    def json_flag(root: Path) -> bool:
        plain, encoded = _run(root, "greet.py", "Ada"), _run(root, "greet.py", "Ada", "--json")
        try:
            return plain.stdout.strip() == "Hello, Ada!" and json.loads(encoded.stdout) == {"greeting": "Hello, Ada!"}
        except ValueError:
            return False

    def shared_helper(root: Path) -> bool:
        found = sum(path.read_text(encoding="utf-8").count("def format_money") for path in root.glob("*.py"))
        return found == 1 and _tests_pass(root, "test_report.py", _REPORT_TEST)

    def one_line_changed(root: Path) -> bool:
        return (root / "settings.py").read_text(encoding="utf-8") == _LONG_FILE.replace(
            "SETTING_512 = 512\n", "SETTING_512 = 9000\n")

    def temperature(root: Path) -> bool:
        code = ("import temps as t; assert t.c_to_f(100) == 212; assert t.f_to_c(32) == 0; "
                "assert abs(t.c_to_k(0) - 273.15) < 1e-9")
        return _run(root, "-c", code).returncode == 0

    money = 'def format_money(value):\n    return f"${value:,.2f}"\n\n\n'
    server = ("import json\nfrom pathlib import Path\n\nDEFAULT_PORT = 8461\n\n\ndef load_settings(path):\n"
              "    file = Path(path)\n    data = json.loads(file.read_text()) if file.exists() else {}\n"
              '    return {"port": data.get("port", DEFAULT_PORT)}\n')
    return [
        CodingEvalTask(
            id="big_file", description="Write one complete program of a few hundred lines.", files={"README.md": "# demo\n"},
            prompt=("Create inventory.py: a complete command-line inventory manager with add, remove, list, search, "
                    "update, low-stock report, CSV import/export and JSON persistence using argparse subcommands, with "
                    "docstrings on every function. Write the whole program."),
            verify=big_file),
        CodingEvalTask(
            id="bug_across_files", description="Find a bug that is not in the file the test imports.",
            files={"cart.py": "from pricing import discount\n\n\ndef total(items):\n    return round(sum(price * count * "
                              "(1 - discount(count)) for price, count in items), 2)\n",
                   "pricing.py": "def discount(count):\n    return 0.1 if count > 10 else 0.0\n",
                   "test_cart.py": _CART_TEST},
            prompt="A test in this project fails. Find the cause and fix it without changing the tests.",
            verify=lambda root: _tests_pass(root, "test_cart.py", _CART_TEST)),
        CodingEvalTask(
            id="add_flag", description="Add an option to a small program and keep its normal output.",
            files={"greet.py": "import argparse\n\n\ndef main():\n    parser = argparse.ArgumentParser()\n"
                               "    parser.add_argument('name')\n    args = parser.parse_args()\n"
                               "    print(f'Hello, {args.name}!')\n\n\nif __name__ == '__main__':\n    main()\n"},
            prompt='Add a --json option to greet.py that prints {"greeting": "Hello, NAME!"} instead of the plain text.',
            verify=json_flag),
        CodingEvalTask(
            id="version_bump", description="Change the same value in two kinds of file.",
            files={"pyproject.toml": '[project]\nname = "demo"\nversion = "1.4.2"\n',
                   "demo/__init__.py": '__version__ = "1.4.2"\n', "CHANGELOG.md": "# Changelog\n\n## 1.4.2\n- First\n"},
            prompt="Bump the version from 1.4.2 to 1.5.0 in the code and the package metadata. Leave CHANGELOG.md alone.",
            verify=lambda root: ('version = "1.5.0"' in (root / "pyproject.toml").read_text(encoding="utf-8")
                                 and '"1.5.0"' in (root / "demo/__init__.py").read_text(encoding="utf-8")
                                 and "1.5.0" not in (root / "CHANGELOG.md").read_text(encoding="utf-8"))),
        CodingEvalTask(
            id="question_only", description="Answer from the code and change nothing.", files={"server.py": server},
            prompt="Which function reads the settings, and which port is used when the file is missing? Don't change anything.",
            verify=lambda root: (root / "server.py").read_text(encoding="utf-8") == server,
            verify_reply=lambda text: "load_settings" in text and "8461" in text),
        CodingEvalTask(
            id="shared_helper", description="Move a duplicated function into one module.",
            files={"orders.py": money + 'def order_line(value):\n    return f"Order: {format_money(value)}"\n',
                   "refunds.py": money + 'def refund_line(value):\n    return f"Refund: {format_money(value)}"\n',
                   "test_report.py": _REPORT_TEST},
            prompt=("format_money is duplicated in orders.py and refunds.py. Move it to a new module money.py and import "
                    "it in both. Don't change the test."),
            verify=shared_helper),
        CodingEvalTask(
            id="deep_in_long_file", description="Change one line far down a long file.", files={"settings.py": _LONG_FILE},
            prompt="In settings.py set SETTING_512 to 9000. Change nothing else.", verify=one_line_changed),
        CodingEvalTask(
            id="find_in_long_output", description="Find one line in the middle of a long command output.",
            files={"nightly.py": "for n in range(1, 4001):\n    code = (n * 7919) % 100003\n"
                                 "    print(f'job {n}: FAILED with code {code}' if code == 96704 else f'job {n}: ok')\n"},
            prompt="Run python nightly.py. One job fails. Which job is it, and what is its code? Don't change any file.",
            verify=lambda root: True, verify_reply=lambda text: "96704" in text and _FAILED_JOB in text.replace(",", "")),
        CodingEvalTask(
            id="several_changes", description="Make four separate changes asked for in one message.",
            files={"shop.py": "TAX = 0.1\n\n\ndef total(prices):\n    return sum(prices)\n", "README.md": "# Shop\n"},
            prompt=("Do these four things: 1. set TAX to 0.13 in shop.py. 2. add a function with_tax(prices) to shop.py that "
                    "returns the total with tax. 3. create test_shop.py that tests both functions. 4. document "
                    "with_tax in README.md."),
            verify=lambda root: ("with_tax" in (root / "README.md").read_text(encoding="utf-8")
                                 and "with_tax" in (root / "test_shop.py").read_text(encoding="utf-8")
                                 and _run(root, "-c", "import shop; assert shop.TAX == 0.13; "
                                          "assert abs(shop.with_tax([100]) - 113) < 1e-6").returncode == 0)),
        CodingEvalTask(
            id="three_messages", description="Build on earlier messages in one session.", files={"README.md": "# Temps\n"},
            prompt="Create temps.py with a function c_to_f(c) that converts Celsius to Fahrenheit.",
            follow_ups=("Now add the reverse, f_to_c.", "And one from Celsius to Kelvin, named the same way."),
            verify=temperature),
    ]


# The model works in a temporary folder. Only commands that inspect or run that project are approved.
_ALLOWED = re.compile(r"^\s*(?:python|py|pytest|git (?:status|diff|log)|dir|ls|type|cat|get-\w+|select-string)\b", re.I)
_REFUSED = re.compile(r"\b(?:remove-|del\b|rm\b|pip|npm|curl|iwr|invoke-|start-|https?:)", re.I)


def _approve(request: Any) -> bool:
    command = str(request.content).partition("$ ")[2].partition("\n\n")[0]
    return request.tool != "run_command" or bool(_ALLOWED.search(command) and not _REFUSED.search(command))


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
    max_steps: int = 24,
    config: Config | None = None,
    live_runtime: Any = None,
    only: tuple[str, ...] = (),
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute the coding-agent evaluation suite and return structured pass/step/latency metrics.

    config and live_runtime reuse a model server that the caller started.
    """
    base_cfg = config or Config.load(config_path or (ROOT / "jarvis.toml"))
    resolved_backend = backend or base_cfg.backend
    tasks = _default_tasks() + (_live_tasks() if mode == "live" else [])
    tasks = [task for task in tasks if not only or task.id in only]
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
                runtime = live_runtime if live_runtime is not None else make_runtime(cfg, resolved_backend)

            agent = CodingAgent(
                cfg,
                state,
                runtime,
                repo,
                permission_mode="auto_edit",
                confirm=_approve,
                enable_web=False,
                verify_stop_hooks=True,
                max_steps=max_steps,
                mode=inference_mode,
            )
            t0 = time.monotonic()
            error = ""
            try:
                outcome = agent.run(task.prompt)
                for message in task.follow_ups:
                    outcome = agent.run(message)
                verified_goal = bool(task.verify(repo) and task.verify_reply(outcome.text))
                passed = bool(verified_goal and outcome.verified)
                results.append({
                    "id": task.id,
                    "passed": passed,
                    "goal_verified": verified_goal,
                    "stop_hooks_verified": outcome.verified,
                    "steps": outcome.steps,
                    "reply": outcome.text[-400:],
                    "failed_calls": [item for item in outcome.tool_calls if item["status"] != "ok"],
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
            if on_result is not None:
                on_result(results[-1])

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
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--only", nargs="*", default=(), help="Run only the tasks with these IDs")
    args = ap.parse_args(argv)
    report = run_coding_eval(
        mode=args.mode,
        config_path=args.config,
        backend=args.backend,
        inference_mode=args.mode_name,
        max_steps=args.max_steps,
        only=tuple(args.only),
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
