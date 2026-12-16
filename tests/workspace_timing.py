"""Measure the two-file workspace workflow against fixture or resident local Qwen."""

import argparse
import ast
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from jarvis.config import Config, JarvisError
from jarvis.knowledge import Knowledge
from jarvis.runtime import make_runtime
from jarvis.state import State
from jarvis.suite import Jsonl
from jarvis.tool_schema import ToolError
from jarvis.workspace import Workspace
from jarvis.workspace_files import decode
from tests.baseline import ROOT
from tests.fixture_server import fixture_server
from tests.test_workspace import ACTIONS, EXPECTED, GOAL, make_project, model, plan


def expected_patch(preview):
    if {edit.path for edit in preview.edits} != set(EXPECTED) or not preview.source_check:
        return False
    return all(ast.dump(ast.parse(decode(edit.patched))) == ast.dump(ast.parse(EXPECTED[edit.path]))
               for edit in preview.edits)


def measure(config, backend, fixture, *, preseed=False):
    server = fixture_server(model([*ACTIONS, plan()])) if fixture else nullcontext()
    with tempfile.TemporaryDirectory() as path, server as local:
        folder = Path(path)
        if local is not None:
            endpoint = replace(config.endpoints[backend], url=f"http://127.0.0.1:{local.server_port}")
            config = replace(config, endpoints=config.endpoints | {backend: endpoint})
        selected = folder / "project"
        make_project(selected)
        runtime = make_runtime(config, backend)
        try:
            runtime.health()
        except JarvisError as exc:
            return {"status": "not_run", "reason": str(exc)}
        state = State(folder / "state.sqlite3", "workspace_timing")
        if preseed:
            Knowledge(state, enable_vectors=False).sync(selected)
        started = perf_counter()
        agent = Workspace(config, state, runtime, selected, GOAL)
        try:
            preview = agent.propose()
            plan_ms = round((perf_counter() - started) * 1000, 2)
            if not expected_patch(preview):
                agent.reject()
                return {"status": "fail", "reason": "The proposal did not match the approved fixture edit.",
                        "plan_ms": plan_ms, "model_calls": agent.inference}
            check_started = []

            def progress(label):
                if label == "Running the Python source check":
                    check_started.append(perf_counter())

            outcome = agent.apply(progress)
            end = perf_counter()
            correct = (outcome.status == "applied" and set(outcome.landed) == set(EXPECTED)
                       and any(c.get("exit_code") == 0 for c in outcome.checks))
            return {"status": "pass" if correct else "fail", "plan_ms": plan_ms,
                    "end_to_end_ms": round((end - started) * 1000, 2),
                    "verification_ms": round((end - check_started[0]) * 1000, 2) if check_started else None,
                    "landed": outcome.landed, "checks": outcome.checks, "model_calls": agent.inference}
        except (JarvisError, ToolError, SyntaxError, OSError, ValueError) as exc:
            return {"status": "fail", "reason": str(exc), "model_calls": agent.inference}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--backend", choices=("llama", "ollama"))
    parser.add_argument("--mode", choices=("fast", "thinking"))
    parser.add_argument("--preseed", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("Use one to ten repeats.")
    local_config = ROOT / "jarvis.local.toml"
    config = Config.load(args.config or (local_config if local_config.is_file() else ROOT / "jarvis.toml"))
    if args.mode:
        config = replace(config, workspace=dict(config.workspace) | {"mode": args.mode})
    mode = config.workspace.get("mode", "fast")
    backend = args.backend or config.backend
    passed = True
    with Jsonl(args.out) as sink:
        for attempt in range(1, args.repeats + 1):
            row = measure(config, backend, fixture=not args.live, preseed=args.preseed)
            sink.write({"attempt": attempt, "backend": backend, "mode": mode, "preseeded": args.preseed,
                        "observed_on": "resident_local_model" if args.live else "synthetic_http_fixture"} | row)
            print(f"Attempt {attempt}: {row['status']}")
            passed &= row["status"] == "pass"
            if row["status"] == "not_run":
                break
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
