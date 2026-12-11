import hashlib
import json
import tempfile
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from .config import JarvisError
from .core import Core, make_system, message
from .state import State


SUITE_VERSION = 1


class Jsonl:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8", newline="\n")
        self.run_id = datetime.now(timezone.utc).isoformat()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def write(self, row):
        record = {"schema": SUITE_VERSION, "run_id": self.run_id} | row
        self.file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.file.flush()
        return record


def load_fixture(config):
    raw = (config.fixtures_dir / "text.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def benchmark_mode(config, name, limit=None):
    defaults = config.modes[name]
    return replace(defaults, temperature=0.0, seed=42, max_tokens=limit or defaults.max_tokens)


def prompt_for(case):
    if "padding_reps" not in case:
        return case["prompt"]
    # The fixed-length archive puts the priority ticket deep inside the prompt.
    lines = ["Regular archive entry: review complete, no action.\n"] * case["padding_reps"]
    lines[len(lines) * 2 // 3] = "Priority archive entry: ticket COPPER-6.\n"
    return case["prompt"] + "".join(lines) + "\nReturn only the priority ticket code."


def score(result, expected):
    return result.usable and result.text.strip() == expected


def capture(result):
    return asdict(result)


def not_run(reason):
    return {"status": "not_run", "reason": reason, "gpu_placement": None, "memory": None,
            "first_token_ms": None, "first_text_ms": None, "correct": None}


def diagnostics(runtime, backend):
    try:
        return runtime.diagnostics()
    except JarvisError as exc:
        return {"error": str(exc), "backend": backend}


def execute_case(config, runtime, case, attempt):
    name = case["mode"]
    mode = benchmark_mode(config, name, case.get("max_tokens"))
    row = {"kind": "case", "case": case["id"], "mode": name, "role": case["role"], "attempt": attempt,
           "sampling": asdict(mode), "expected": case["expected"]}
    try:
        result = runtime.generate(
            [make_system(case["role"]), message("user", prompt_for(case))], name, mode,
        )
    except JarvisError as exc:
        return row | not_run(str(exc)) | {"status": "error"}
    correct = score(result, case["expected"])
    tokens = result.usage.get("prompt_tokens", result.usage.get("prompt_eval_count"))
    measured_load = None
    if "min_prompt_tokens" in case and isinstance(tokens, int):
        measured_load = case["min_prompt_tokens"] <= tokens <= config.context - mode.max_tokens
    behavior = (result.chunks >= case.get("min_chunks", 1)
                and result.reasoning_chunks >= case.get("min_reasoning_chunks", 0)
                and (name != "fast" or result.reasoning_chunks == 0))
    budget_ok = "min_prompt_tokens" not in case or measured_load is True
    return row | capture(result) | {"status": "pass" if correct and behavior and budget_ok else "fail",
                                    "correct": correct, "behavior_pass": behavior, "prompt_tokens": tokens,
                                    "prompt_load_verified": measured_load}


def cancellation(config, runtime, fixture, backend, emit=None):
    mode = benchmark_mode(config, "fast", 512)
    system = make_system("admin")
    result = runtime.generate([system, message("user", fixture["cancel"])], "fast", mode, emit,
                              cancel_after_first=True)
    slot_release_ms = None
    if backend == "llama":
        started = time.perf_counter()
        try:
            while time.perf_counter() - started < 5:
                slots = runtime.get("/slots")
                if slots and all(slot.get("is_processing") is False for slot in slots):
                    slot_release_ms = round((time.perf_counter() - started) * 1000, 2)
                    break
                time.sleep(0.05)
        except JarvisError:
            pass
    recovery = fixture["recovery"]
    after = runtime.generate([system, message("user", recovery["prompt"])], "fast",
                             benchmark_mode(config, "fast", 64), emit)
    correct = score(after, recovery["expected"])
    passed = result.canceled and result.first_token_ms is not None and result.cancel_close_ms is not None and correct
    return {"kind": "cancellation", "status": "pass" if passed else "fail", "correct": correct,
            "slot_release_observed_ms": slot_release_ms, "canceled_reply": capture(result),
            "recovery_reply": capture(after)}


def probe(config, runtime, fixture, backend):
    try:
        health = runtime.health()
    except JarvisError as exc:
        return {"status": "not_run", "health_error": str(exc), "backend": backend,
                "requested_context": config.context,
                "checks": {name: not_run(str(exc)) for name in ("stream_fast", "arithmetic_thinking", "cancellation")}}
    cases = {case["id"]: execute_case(config, runtime, case, 1) for case in fixture["benchmarks"][:2]}
    try:
        cases["cancellation"] = cancellation(config, runtime, fixture, backend)
    except JarvisError as exc:
        cases["cancellation"] = not_run(str(exc)) | {"status": "error"}
    return {"status": "pass" if all(row["status"] == "pass" for row in cases.values()) else "fail",
            "backend": backend, "health": health, "requested_context": config.context,
            "runtime": diagnostics(runtime, backend), "checks": cases}


def lifecycle(config, runtime, fixture, emit=None):
    script = fixture["demo"]
    checks = {}
    replies = {}
    with tempfile.TemporaryDirectory(prefix="demo-", dir=config.state_dir) as folder:
        path = Path(folder) / "demo.sqlite3"
        state = State(path, "demo")
        demo_config = replace(config, modes={name: benchmark_mode(config, name) for name in config.modes})
        core = Core(demo_config, state, runtime)

        def ask(key, task, prompt, expected, mode="fast"):
            if emit:
                emit(key, None)
            reply = core.ask(task, prompt, mode, (lambda chunk: emit(key, chunk)) if emit else None)
            if reply.canceled:
                raise KeyboardInterrupt
            replies[key] = capture(reply)
            checks[key] = score(reply, expected) and (
                reply.reasoning_chunks > 0 if mode == "thinking" else reply.reasoning_chunks == 0
            )

        health_before = runtime.health()
        first = script["first"]
        one = state.create("admin", first["goal"])
        state.update(one, {"pending_questions": [first["clarification"]]}, "waiting")
        ask("clarification", one, first["clarify"], first["clarification"])
        checks["clarification_did_not_count"] = state.status()["completed"] == 0 and state.status(one)["status"] == "waiting"
        state.update(one, {"pending_questions": [], "facts": ["Campus: North"]}, "active")
        ask("clarification_answer", one, first["followup"], first["followup_expected"])
        checks["first_completion_only_once"] = state.complete(one)["completed"] == 1 and not state.complete(one)["counted"]
        second = script["second"]
        two = state.create("admin", second["goal"])
        ask("thinking", two, second["prompt"], second["expected"], "thinking")
        checks["second_completion"] = state.complete(two)["completed"] == 2
        third = script["third"]
        three = state.create("admin", third["goal"])
        state.update(three, {"facts": [third["fact"]]})
        ask("third_objective", three, third["prompt"], third["expected"])
        reset = state.complete(three)
        checks["third_completion_reset"] = reset == {"generation": 2, "completed": 0, "limit": 3,
                                                       "reset": True, "counted": True}
        # Reopen the same database through a fresh instance while keeping the HTTP server.
        state = State(path, "demo")
        core = Core(demo_config, state, runtime)
        fourth = script["fourth"]
        four = state.create("admin", fourth["goal"], source_id=three)
        _, generation, request = core.request_context(four, fourth["first"])
        checks["fresh_history"] = generation == 2 and len(request) == 3 and third["marker"] not in str(request)
        checks["explicit_state_recovered"] = third["fact"] in request[-2]["content"]
        ask("fourth_first_turn", four, fourth["first"], fourth["first_expected"])
        _, _, request = core.request_context(four, fourth["second"])
        checks["fourth_followup_has_new_history"] = len(request) == 5 and request[-3] == message(
            "assistant", fourth["first_expected"]
        ) and third["marker"] not in str(request)
        ask("fourth_followup", four, fourth["second"], fourth["second_expected"])
        checks["fourth_turns_did_not_count"] = state.status()["completed"] == 0
        checks["runtime_responsive_across_reset"] = runtime.health() == health_before
        return {"kind": "lifecycle", "status": "pass" if all(checks.values()) else "fail", "checks": checks,
                "replies": replies, "sprint": state.status(), "fourth_task": four}


def bench(config, runtime, fixture, fixture_hash, backend, sink, repeats=3, warmups=1, labels=None):
    labels = {"backend": backend, "requested_context": config.context, "fixture_sha256": fixture_hash,
              "repeats": repeats, "warmups": warmups} | (labels or {})

    def write(row):
        return sink.write(labels | row)

    try:
        health = runtime.health()
    except JarvisError as exc:
        write_skips(fixture, write, str(exc), repeats, warmups)
        return False

    for index in range(warmups):
        case = fixture["benchmarks"][0]
        row = execute_case(config, runtime, case, index + 1)
        write(row | {"kind": "warmup"})
    passed = True
    for index in range(repeats):
        for case in fixture["benchmarks"]:
            row = write(execute_case(config, runtime, case, index + 1))
            passed &= row["status"] == "pass"
    observed = diagnostics(runtime, backend)
    context_verified = observed.get("context_per_slot") == config.context
    write({"kind": "runtime", "status": "pass" if context_verified else "unverified",
           "health": health, "runtime": observed, "context_verified": context_verified})
    passed &= context_verified
    for kind, check in (("cancellation", lambda: cancellation(config, runtime, fixture, backend)),
                        ("lifecycle", lambda: lifecycle(config, runtime, fixture))):
        try:
            row = write(check())
        except JarvisError as exc:
            row = write({"kind": kind} | not_run(str(exc)) | {"status": "error"})
        passed &= row["status"] == "pass"
    return passed


def write_skips(fixture, write, reason, repeats, warmups):
    write({"kind": "runtime"} | not_run(reason))
    for number in range(1, warmups + 1):
        case = fixture["benchmarks"][0]
        write({"kind": "warmup", "case": case["id"], "mode": case["mode"], "attempt": number} | not_run(reason))
    for number in range(1, repeats + 1):
        for case in fixture["benchmarks"]:
            write({"kind": "case", "case": case["id"], "mode": case["mode"], "attempt": number} | not_run(reason))
    write({"kind": "cancellation"} | not_run(reason))
    write({"kind": "lifecycle"} | not_run(reason))
