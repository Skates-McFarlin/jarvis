"""Schema validation, sandbox verification, and proposal models for Layer 3 skill compilation.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

from . import batch_worker
from .cancellation import check_turn
from .tool_schema import Strict, ToolError, strict_json
from .win32_system import subprocess_no_window_flags
from .win_job import KillOnCloseJob


DEFAULT_MIN_TRACES = 3
DEFAULT_MAX_CLUSTERS = 5
DEFAULT_MAX_REPAIR_FAILURES = 5
MAX_CLUSTER_TRACES = 10
COMPILER_MAX_TOKENS = 2048
SANDBOX_TIMEOUT_SECONDS = 10.0
SANDBOX_CPU_SECONDS = 5
SANDBOX_MEMORY_BYTES = 256 * 1024 * 1024
SANDBOX_MESSAGE_BYTES = 4 * 1024 * 1024
SANDBOX_MAX_CALLS = 200
MAX_SCHEMA_BYTES = 16384

WORKER = Path(batch_worker.__file__)

STANDARD_MOCK_TOOLS = (
    "read_csv",
    "save_csv",
    "file_read",
    "draft_read",
    "email_search",
    "email_read",
    "draft_create",
    "email_draft_create",
)
_WRITE_MOCK_TOOLS = frozenset({"save_csv", "draft_create", "email_draft_create"})


def _check_finite_json(value: Any, *, label: str, max_bytes: int = MAX_SCHEMA_BYTES) -> None:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain finite JSON values.") from exc
    if len(encoded) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes} bytes.")
_RESERVED_SANDBOX_TOOLS = frozenset({"get_inputs", "emit_output", "fuzzy_step"})
_SAFE_TOOL_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
_VALID_JSON_SCHEMA_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
_FORBIDDEN_CALL_NAMES = frozenset({
    "__import__", "breakpoint", "compile", "delattr", "dir", "eval", "exec",
    "getattr", "globals", "hasattr", "input", "locals", "open", "setattr", "type", "vars",
})


def _validate_schema_dict(schema: dict[str, Any], *, label: str) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise ValueError(f"{label} must be a JSON object.")
    _check_finite_json(schema, label=label)
    schema_type = schema.get("type")
    if schema_type is not None:
        if isinstance(schema_type, str):
            if schema_type not in _VALID_JSON_SCHEMA_TYPES:
                raise ValueError(f"{label} has unsupported JSON Schema type {schema_type!r}.")
        elif isinstance(schema_type, list) and schema_type:
            if not all(isinstance(t, str) and t in _VALID_JSON_SCHEMA_TYPES for t in schema_type):
                raise ValueError(f"{label} has unsupported JSON Schema type list.")
        else:
            raise ValueError(f"{label} has invalid 'type' declaration.")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise ValueError(f"{label}.properties must be an object.")
        for prop_name, prop_schema in properties.items():
            if not isinstance(prop_name, str) or not isinstance(prop_schema, dict):
                raise ValueError(f"{label}.properties entries must map strings to schema objects.")
            _validate_schema_dict(prop_schema, label=f"{label}.properties.{prop_name}")
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ValueError(f"{label}.required must be a list of strings.")
    items = schema.get("items")
    if items is not None:
        if not isinstance(items, dict):
            raise ValueError(f"{label}.items must be a schema object.")
        _validate_schema_dict(items, label=f"{label}.items")
    return schema


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_value_against_schema(value: Any, schema: dict[str, Any], *, path: str = "$") -> list[str]:
    """Validate a JSON-compatible Python value against a standard JSON Schema subset."""
    if not isinstance(schema, dict) or not schema:
        return []
    errors: list[str] = []
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(value, expected_type):
            return [f"{path}: expected {expected_type}, got {type(value).__name__}."]
    elif isinstance(expected_type, list):
        if not any(_matches_json_type(value, t) for t in expected_type):
            return [f"{path}: expected one of {expected_type}, got {type(value).__name__}."]

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and value not in enum_vals:
        errors.append(f"{path}: value not in allowed enum.")

    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string shorter than minLength {min_len}.")
        max_len = schema.get("maxLength")
        if isinstance(max_len, int) and len(value) > max_len:
            errors.append(f"{path}: string longer than maxLength {max_len}.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(f"{path}: value {value} is below minimum {minimum}.")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(f"{path}: value {value} exceeds maximum {maximum}.")

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    errors.append(f"{path}: missing required key {key!r}.")
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, prop_schema in properties.items():
                if key in value and isinstance(prop_schema, dict):
                    errors.extend(validate_value_against_schema(value[key], prop_schema, path=f"{path}.{key}"))
            if schema.get("additionalProperties") is False:
                extra = sorted(set(value) - set(properties))
                if extra:
                    errors.append(f"{path}: unexpected keys {extra}.")

    if isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(validate_value_against_schema(item, items_schema, path=f"{path}[{idx}]"))
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path}: array has fewer than {min_items} items.")

    return errors


class FuzzyStepSpec(Strict):
    """At most one narrow fuzzy step (judgment/drafting/summarizing) with explicit I/O schemas."""

    purpose: Annotated[str, StringConstraints(min_length=3, max_length=200)]
    prompt_template: Annotated[str, StringConstraints(min_length=5, max_length=4000)]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]

    @field_validator("input_schema")
    @classmethod
    def _check_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_schema_dict(value, label="fuzzy_step.input_schema")

    @field_validator("output_schema")
    @classmethod
    def _check_output_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_schema_dict(value, label="fuzzy_step.output_schema")


class SkillAssertionSpec(Strict):
    """One synthetic/fixture verification assertion executed inside the isolated sandbox."""

    name: Annotated[str, StringConstraints(min_length=1, max_length=80)]
    inputs: dict[str, Any] = Field(default_factory=dict)
    mock_tools: dict[str, Any] = Field(default_factory=dict)
    expected_output: Any = None
    expected_stdout_contains: list[Annotated[str, StringConstraints(min_length=1, max_length=200)]] = Field(
        default_factory=list, max_length=10
    )
    expected_tool_calls: list[Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")]] = Field(
        default_factory=list, max_length=20
    )

    @field_validator("inputs", "mock_tools")
    @classmethod
    def _check_json_dicts(cls, value: dict[str, Any]) -> dict[str, Any]:
        _check_finite_json(value, label="assertion fixture", max_bytes=65536)
        return value

    @field_validator("expected_output")
    @classmethod
    def _check_expected_output(cls, value: Any) -> Any:
        _check_finite_json(value, label="assertion expected_output", max_bytes=65536)
        return value


class CompiledSkillProposal(Strict):
    """Structured model output proposing one compiled deterministic+optional-fuzzy skill."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{1,63}$")]
    trigger_examples: list[Annotated[str, StringConstraints(min_length=1, max_length=200)]] = Field(
        min_length=1, max_length=8
    )
    deterministic_code: Annotated[str, StringConstraints(min_length=1, max_length=16000)]
    fuzzy_step: FuzzyStepSpec | None = None
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    assertions: list[SkillAssertionSpec] = Field(min_length=1, max_length=10)

    @field_validator("input_schema")
    @classmethod
    def _check_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_schema_dict(value, label="input_schema")

    @field_validator("output_schema")
    @classmethod
    def _check_output_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_schema_dict(value, label="output_schema")


@dataclass(frozen=True)
class TraceCluster:
    """A recurring cluster of completed workflow traces sharing an intent_signature."""

    intent_signature: str
    traces: tuple[dict[str, Any], ...]
    trace_ids: tuple[int, ...]
    total_count: int
    repair_skill_id: int | None = None
    repair_skill_name: str | None = None


@dataclass(frozen=True)
class AssertionResult:
    name: str
    passed: bool
    error: str | None = None
    stdout: str = ""
    emitted_output: Any = None
    tool_calls: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "error": self.error,
            "stdout": self.stdout,
            "emitted_output": self.emitted_output,
            "tool_calls": list(self.tool_calls),
        }


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    ast_valid: bool
    results: tuple[AssertionResult, ...] = ()
    error: str | None = None
    canceled: bool = False

    @property
    def passed_count(self) -> int:
        return sum(1 for item in self.results if item.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for item in self.results if not item.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "ast_valid": self.ast_valid,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "canceled": self.canceled,
            "error": self.error,
            "results": [item.to_dict() for item in self.results],
        }


@dataclass(frozen=True)
class ClusterCompileOutcome:
    intent_signature: str
    compiled: bool
    canceled: bool = False
    skill: dict[str, Any] | None = None
    verification: VerificationReport | None = None
    error: str | None = None


@dataclass(frozen=True)
class CompilePassSummary:
    clusters_considered: int = 0
    skills_compiled: int = 0
    skills_rejected: int = 0
    canceled: bool = False
    outcomes: tuple[ClusterCompileOutcome, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SkillRepairOutcome:
    skill_id: int
    skill_name: str
    intent_signature: str
    repaired: bool
    final_status: str
    canceled: bool = False
    skill: dict[str, Any] | None = None
    verification: VerificationReport | None = None
    error: str | None = None


@dataclass(frozen=True)
class RepairPassSummary:
    skills_considered: int = 0
    skills_repaired: int = 0
    skills_failed: int = 0
    canceled: bool = False
    outcomes: tuple[SkillRepairOutcome, ...] = field(default_factory=tuple)



def validate_deterministic_code(code: str) -> tuple[bool, str | None]:
    """Validate code strictly against the jarvis/batch_worker.py AST subset."""
    if not isinstance(code, str) or not code.strip():
        return False, "deterministic_code must not be empty."
    try:
        batch_worker.check(code)
    except batch_worker.ScriptError as exc:
        return False, str(exc)

    # Reject explicit calls to forbidden host/introspection builtins early before launching sandbox.
    try:
        tree = batch_worker.DropImports().visit(ast.parse(code, "script"))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return False, f"Line {getattr(exc, 'lineno', None) or '?'}: {getattr(exc, 'msg', 'invalid script')}."

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_CALL_NAMES:
            return False, f"Line {getattr(node, 'lineno', '?')}: {node.id} is not available in a compiled skill."
    return True, None


def run_in_sandbox(
    script: str,
    tools: Sequence[str],
    handle: Callable[[str, list[Any], dict[str, Any]], Any],
    *,
    cancel: threading.Event | None = None,
    timeout_seconds: float = SANDBOX_TIMEOUT_SECONDS,
    cpu_seconds: int = SANDBOX_CPU_SECONDS,
    memory_bytes: int = SANDBOX_MEMORY_BYTES,
    max_calls: int = SANDBOX_MAX_CALLS,
    propagate_codes: Collection[str] | None = None,
) -> str:
    """Execute script inside the isolated batch_worker.py + KillOnCloseJob sandbox."""
    job = KillOnCloseJob(processes=1, memory_bytes=memory_bytes, cpu_seconds=cpu_seconds)
    python = getattr(sys, "_base_executable", sys.executable)
    child = subprocess.Popen(
        [python, "-I", "-S", str(WORKER)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=WORKER.parent,
        env={key: os.environ[key] for key in ("SYSTEMROOT",) if key in os.environ},
        creationflags=subprocess_no_window_flags(),
    )
    lines: queue.Queue[bytes] = queue.Queue()

    def collect() -> None:
        assert child.stdout is not None
        while line := child.stdout.readline(SANDBOX_MESSAGE_BYTES):
            lines.put(line)
        lines.put(b"")

    reader = threading.Thread(target=collect, daemon=True)

    def send(value: dict[str, Any]) -> None:
        assert child.stdin is not None
        child.stdin.write(json.dumps(value).encode("ascii") + b"\n")
        child.stdin.flush()

    calls = 0
    try:
        if sys.platform == "win32" and not job.assign(child):
            raise ToolError(
                "sandbox_unavailable",
                "Windows could not limit the skill verification process, so it was not run.",
            )
        reader.start()
        deadline = time.monotonic() + max(0.2, float(timeout_seconds))
        send({"script": script, "tools": list(tools)})
        while True:
            check_turn(cancel)
            if time.monotonic() >= deadline:
                raise ToolError("script_failed", f"Verification timed out after {timeout_seconds} seconds.")
            try:
                line = lines.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                reply = json.loads(line)
            except ValueError:
                raise ToolError(
                    "script_failed",
                    "The verification sandbox stopped unexpectedly (time or memory limit exceeded).",
                ) from None
            if "done" in reply:
                return str(reply["done"])
            if "failed" in reply:
                raise ToolError("script_failed", str(reply["failed"]))
            calls += 1
            if calls > max_calls:
                raise ToolError("limit", f"Skill exceeded {max_calls} sandbox tool calls.")
            try:
                answer: dict[str, Any] = {"result": handle(reply["call"], reply["args"], reply["kwargs"])}
            except ToolError as exc:
                fatal_codes = (
                    propagate_codes
                    if propagate_codes is not None
                    else {"canceled", "limit", "fuzzy_limit", "schema_violation", "mock_missing"}
                )
                if exc.code in fatal_codes:
                    raise
                answer = {"error": f"{reply['call']}: {exc}"}
            send(answer)
    except OSError:
        raise ToolError("script_failed", "The verification sandbox process stopped.") from None
    finally:
        job.close()
        child.kill()
        child.wait()
        if reader.ident is not None:
            reader.join(timeout=2.0)
        if child.stdout is not None:
            child.stdout.close()
        if child.stdin is not None:
            try:
                child.stdin.close()
            except OSError:
                pass


def _is_ordered_subsequence(expected: Sequence[str], actual: Sequence[str]) -> bool:
    iterator = iter(actual)
    return all(any(item == target for item in iterator) for target in expected)


def _mock_write_receipt(name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
    if name in {"save_csv", "draft_create"}:
        if "name" in kwargs:
            return str(kwargs["name"])
        if args:
            return str(args[0])
        return f"{name}_ok"
    if name == "email_draft_create":
        if "subject" in kwargs:
            return str(kwargs["subject"])
        if len(args) >= 4:
            return str(args[3])
        return "email_draft_ok"
    return "ok"


def _resolve_mock_result(mock_entry: Any, call_index: int) -> Any:
    if isinstance(mock_entry, dict) and "__sequence__" in mock_entry and len(mock_entry) == 1:
        seq = mock_entry["__sequence__"]
        if isinstance(seq, list) and seq:
            return seq[min(call_index, len(seq) - 1)]
    return mock_entry


def verify_proposal(
    proposal: CompiledSkillProposal,
    *,
    cancel: threading.Event | None = None,
    timeout_seconds: float = SANDBOX_TIMEOUT_SECONDS,
) -> VerificationReport:
    """Validate AST safety and run every assertion in an isolated batch_worker + win_job sandbox."""
    ast_ok, ast_error = validate_deterministic_code(proposal.deterministic_code)
    if not ast_ok:
        return VerificationReport(passed=False, ast_valid=False, error=ast_error)

    if not proposal.assertions:
        return VerificationReport(passed=False, ast_valid=True, error="Proposal must include at least one assertion.")

    results: list[AssertionResult] = []
    for assertion in proposal.assertions:
        if cancel is not None and cancel.is_set():
            return VerificationReport(
                passed=False,
                ast_valid=True,
                results=tuple(results),
                canceled=True,
                error="canceled",
            )

        input_errors = validate_value_against_schema(assertion.inputs, proposal.input_schema, path="inputs")
        if input_errors:
            results.append(
                AssertionResult(
                    name=assertion.name,
                    passed=False,
                    error="Assertion inputs violate input_schema: " + "; ".join(input_errors[:3]),
                )
            )
            continue

        tool_names: list[str] = ["get_inputs", "emit_output", *STANDARD_MOCK_TOOLS]
        if proposal.fuzzy_step is not None:
            tool_names.append("fuzzy_step")
        for mock_name in sorted(assertion.mock_tools):
            if (
                mock_name not in tool_names
                and mock_name not in _RESERVED_SANDBOX_TOOLS
                and mock_name not in batch_worker.FUNCTIONS
                and _SAFE_TOOL_NAME_RE.fullmatch(mock_name)
            ):
                tool_names.append(mock_name)

        tool_calls: list[str] = []
        emitted: list[Any] = []
        call_counts: dict[str, int] = {}
        fuzzy_calls = 0

        def handle(name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
            nonlocal fuzzy_calls
            if name == "get_inputs":
                return assertion.inputs
            if name == "emit_output":
                if len(args) == 1 and not kwargs:
                    value = args[0]
                elif "value" in kwargs and not args and len(kwargs) == 1:
                    value = kwargs["value"]
                else:
                    raise ToolError("invalid_arguments", "emit_output expects a single result value.")
                out_errors = validate_value_against_schema(value, proposal.output_schema, path="output")
                if out_errors:
                    raise ToolError("schema_violation", "output_schema violation: " + "; ".join(out_errors[:3]))
                emitted.append(value)
                return True
            if name == "fuzzy_step":
                if proposal.fuzzy_step is None:
                    raise ToolError("fuzzy_limit", "fuzzy_step was called without a declared fuzzy_step schema.")
                fuzzy_calls += 1
                if fuzzy_calls > 1:
                    raise ToolError("fuzzy_limit", "At most one narrow fuzzy step call is allowed per skill run.")
                payload = args[0] if (len(args) == 1 and not kwargs) else (kwargs if not args else None)
                if not isinstance(payload, dict):
                    raise ToolError("schema_violation", "fuzzy_step expects a single JSON object payload.")
                in_errors = validate_value_against_schema(
                    payload, proposal.fuzzy_step.input_schema, path="fuzzy_step.input"
                )
                if in_errors:
                    raise ToolError(
                        "schema_violation", "fuzzy_step input_schema violation: " + "; ".join(in_errors[:3])
                    )
                if "fuzzy_step" not in assertion.mock_tools:
                    raise ToolError("mock_missing", "No mock fixture provided for fuzzy_step.")
                mock_out = _resolve_mock_result(assertion.mock_tools["fuzzy_step"], fuzzy_calls - 1)
                out_errors = validate_value_against_schema(
                    mock_out, proposal.fuzzy_step.output_schema, path="fuzzy_step.output"
                )
                if out_errors:
                    raise ToolError(
                        "schema_violation", "fuzzy_step output_schema violation: " + "; ".join(out_errors[:3])
                    )
                tool_calls.append("fuzzy_step")
                return mock_out

            idx = call_counts.get(name, 0)
            call_counts[name] = idx + 1
            tool_calls.append(name)
            if name in assertion.mock_tools:
                return _resolve_mock_result(assertion.mock_tools[name], idx)
            if name in _WRITE_MOCK_TOOLS:
                return _mock_write_receipt(name, args, kwargs)
            raise ToolError("mock_missing", f"No mock fixture provided for tool {name!r}.")

        try:
            stdout = run_in_sandbox(
                proposal.deterministic_code,
                tool_names,
                handle,
                cancel=cancel,
                timeout_seconds=timeout_seconds,
            )
        except ToolError as exc:
            if exc.code == "canceled":
                return VerificationReport(
                    passed=False,
                    ast_valid=True,
                    results=tuple(results),
                    canceled=True,
                    error="canceled",
                )
            results.append(
                AssertionResult(
                    name=assertion.name,
                    passed=False,
                    error=f"{exc.code}: {exc}",
                    tool_calls=tuple(tool_calls),
                )
            )
            continue

        failure_reason: str | None = None
        final_output = emitted[-1] if emitted else None
        has_any_expectation = (
            assertion.expected_output is not None
            or bool(assertion.expected_stdout_contains)
            or bool(assertion.expected_tool_calls)
        )
        if not has_any_expectation and not emitted:
            failure_reason = "Assertion neither emitted structured output nor checked stdout/tool calls."
        elif assertion.expected_output is not None:
            if not emitted:
                failure_reason = "deterministic_code did not call emit_output(...)."
            elif final_output != assertion.expected_output:
                failure_reason = (
                    f"Output mismatch: expected {assertion.expected_output!r}, got {final_output!r}."
                )
        if failure_reason is None and assertion.expected_stdout_contains:
            missing = [needle for needle in assertion.expected_stdout_contains if needle not in stdout]
            if missing:
                failure_reason = f"Stdout missing expected text: {missing!r}."
        if failure_reason is None and assertion.expected_tool_calls:
            if not _is_ordered_subsequence(assertion.expected_tool_calls, tool_calls):
                failure_reason = (
                    f"Expected tool call sequence {list(assertion.expected_tool_calls)!r} not satisfied by "
                    f"{tool_calls!r}."
                )

        results.append(
            AssertionResult(
                name=assertion.name,
                passed=failure_reason is None,
                error=failure_reason,
                stdout=stdout,
                emitted_output=final_output,
                tool_calls=tuple(tool_calls),
            )
        )

    all_passed = bool(results) and all(item.passed for item in results)
    first_error = next((item.error for item in results if not item.passed and item.error), None)
    return VerificationReport(
        passed=all_passed,
        ast_valid=True,
        results=tuple(results),
        error=None if all_passed else (first_error or "One or more assertions failed."),
    )



def parse_skill_proposal(raw: str) -> tuple[CompiledSkillProposal | None, str | None]:
    """Parse and strictly validate a model JSON response into a CompiledSkillProposal."""
    try:
        parsed = CompiledSkillProposal.model_validate(strict_json(raw))
    except (ToolError, ValidationError, ValueError) as exc:
        return None, str(exc)
    return parsed, None


