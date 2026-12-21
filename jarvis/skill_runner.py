"""Hot-path execution engine for verified Layer 3 compiled skills.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

from . import artifacts, batch_worker
from .batch_flow import BatchSteps
from .cancellation import check_turn
from .config import JarvisError
from .lists import read_table, write_table_once
from .prompt_boundary import (
    assert_messages_isolated,
    ensure_untrusted_policy,
    sanitize_untrusted_text,
    untrusted_message,
)
from .request_dump import request_scope
from .run_store import RunEvents
from .runtime import Result, pause_turn_limit
from .runtime_events import ToolProgressEvent
from .session_state import ADDRESS
from .skill_bank import SkillBank
from .skill_compiler import (
    SANDBOX_MAX_CALLS,
    SANDBOX_TIMEOUT_SECONDS,
    run_in_sandbox,
    validate_deterministic_code,
    validate_value_against_schema,
)
from .skill_matching import (
    MAX_ERROR_CHARS,
    SkillMatch,
    _BATCH_READ_TOOLS,
    _BATCH_WRITE_TOOLS,
    _EMAIL_PROP_HINTS,
    _EMAIL_RE,
    _FILE_TOKEN_RE,
    _KV_SECRET_RE,
    _NON_FALLBACK_ERROR_CODES,
    _NUMBER_RE,
    _PEM_BLOCK_RE,
    _PLACEHOLDER_RE,
    _QUERY_PROP_HINTS,
    _QUESTION_OR_REFUSAL_RE,
    _QUOTED_STR_RE,
    _RESERVED_SANDBOX_TOOLS,
    _SANDBOX_PROPAGATE_CODES,
    _SECRET_VALUE_RE,
    _SKILL_WRITE_TOOLS,
    _SOURCE_PROP_HINTS,
    _STOPWORDS,
    _TARGET_PROP_HINTS,
    _TOOL_PARAMETERS,
    _UNIX_PATH_RE,
    _URL_RE,
    _WIN_PATH_RE,
    _assertion_example_for,
    _coerce_typed_value,
    _expected_file_ext,
    _explicit_regex_match,
    _extract_files_by_extension,
    _prepositional_file_role,
    _score_pattern_match,
    _split_signature_tokens,
    _stem_token,
    extract_skill_inputs,
    match_compiled_skill,
    sanitize_skill_error,
    skill_performs_writes,
    skill_referenced_tools,
    skill_tools_permitted,
)
from .state import _UNSET
from .taint import preview
from .tool_flow import Attempt, ToolFlow, plan_mode_error
from .tool_schema import (
    READ_ONLY_TOOLS,
    TOOLS,
    DraftCreate,
    EmailDraftCreate,
    ToolError,
    strict_json,
    validate_arguments,
)

SKILL_SANDBOX_MAX_CALLS = SANDBOX_MAX_CALLS
SKILL_FUZZY_MAX_TOKENS = 512


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SkillExecutionOutcome:
    """Outcome of attempting to execute a matched compiled skill on the hot path."""

    succeeded: bool
    skill_id: int
    skill_name: str
    skill_version: int
    reply: Result | None = None
    emitted_output: Any = None
    stdout: str = ""
    tool_calls: tuple[str, ...] = ()
    taint_sources: tuple[str, ...] = ()
    llm_calls: int = 0
    elapsed_ms: float = 0.0
    deterministic_ms: float = 0.0
    fuzzy_ms: float = 0.0
    fallback_reason: str | None = None
    marked_needs_repair: bool = False



def _is_ordered_subsequence(expected: Sequence[str], actual: Sequence[str]) -> bool:
    iterator = iter(actual)
    return all(any(item == target for item in iterator) for target in expected)


def _validate_runtime_output(
    emitted: list[Any],
    stdout: str,
    tool_calls: Sequence[str],
    skill: Mapping[str, Any],
    inputs: Mapping[str, Any],
) -> tuple[Any, str | None]:
    """Validate deterministic output against output_schema and runtime-applicable assertions."""
    output_schema = skill.get("output_schema") if isinstance(skill.get("output_schema"), Mapping) else {}
    assertions = skill.get("assertions") if isinstance(skill.get("assertions"), list) else []

    if not emitted:
        if output_schema or any(isinstance(a, Mapping) and a.get("expected_output") is not None for a in assertions):
            return None, "deterministic_code did not call emit_output(...)."
        return None, None

    final_output = emitted[-1]
    schema_errors = validate_value_against_schema(final_output, dict(output_schema), path="output")
    if schema_errors:
        return final_output, "output_schema violation: " + "; ".join(schema_errors[:3])

    # Evaluate explicit runtime assertions and fixture-derived structural invariants.
    fixture_expected_types: set[type] = set()
    fixture_dict_key_sets: list[set[str]] = []

    for entry in assertions:
        if not isinstance(entry, Mapping):
            continue
        is_runtime = bool(entry.get("runtime"))
        has_mocks = bool(entry.get("mock_tools"))

        if isinstance(entry.get("schema"), Mapping):
            errs = validate_value_against_schema(final_output, dict(entry["schema"]), path="output")
            if errs:
                return final_output, f"Assertion {entry.get('name', '?')!r} schema failed: " + "; ".join(errs[:3])

        if isinstance(entry.get("required_keys"), list):
            if not isinstance(final_output, dict):
                return final_output, f"Assertion {entry.get('name', '?')!r} requires a dict output."
            missing = [k for k in entry["required_keys"] if k not in final_output or final_output[k] is None]
            if missing:
                return final_output, f"Assertion {entry.get('name', '?')!r} missing required keys: {missing!r}."

        if isinstance(entry.get("non_empty_keys"), list):
            if not isinstance(final_output, dict):
                return final_output, f"Assertion {entry.get('name', '?')!r} requires a dict output."
            empty = [k for k in entry["non_empty_keys"] if not final_output.get(k)]
            if empty:
                return final_output, f"Assertion {entry.get('name', '?')!r} has empty keys: {empty!r}."

        if isinstance(entry.get("stdout_contains"), list):
            missing = [needle for needle in entry["stdout_contains"] if str(needle) not in stdout]
            if missing:
                return final_output, f"Assertion {entry.get('name', '?')!r} missing stdout text: {missing!r}."

        if is_runtime or (not has_mocks and not entry.get("inputs")):
            exp_tools = entry.get("expected_tool_calls")
            if isinstance(exp_tools, list) and exp_tools:
                if not _is_ordered_subsequence([str(t) for t in exp_tools], tool_calls):
                    return final_output, (
                        f"Assertion {entry.get('name', '?')!r} tool sequence mismatch: "
                        f"expected {exp_tools!r}, got {list(tool_calls)!r}."
                    )

        if "expected_output" in entry and entry["expected_output"] is not None:
            exp = entry["expected_output"]
            if is_runtime or (not has_mocks and entry.get("inputs") == dict(inputs)):
                if final_output != exp:
                    return final_output, f"Assertion {entry.get('name', '?')!r} output mismatch."
            else:
                fixture_expected_types.add(type(exp))
                if isinstance(exp, dict):
                    fixture_dict_key_sets.append(set(exp.keys()))

    if len(fixture_expected_types) == 1 and not output_schema:
        expected_cls = next(iter(fixture_expected_types))
        if type(final_output) is not expected_cls:
            return final_output, f"Output type drift: expected {expected_cls.__name__}, got {type(final_output).__name__}."
        if expected_cls is dict and fixture_dict_key_sets:
            common_keys = set.intersection(*fixture_dict_key_sets)
            missing_common = sorted(common_keys - set(final_output.keys()))
            if missing_common:
                return final_output, f"Output missing expected keys from skill assertions: {missing_common!r}."

    return final_output, None


def _render_deterministic_reply(
    skill_name: str,
    emitted_output: Any,
    stdout: str,
    write_notes: Sequence[str],
) -> str:
    parts: list[str] = []
    if write_notes:
        parts.append(" ".join(write_notes))
    if isinstance(emitted_output, dict):
        if isinstance(emitted_output.get("summary"), str) and emitted_output["summary"].strip():
            parts.append(emitted_output["summary"].strip())
        elif isinstance(emitted_output.get("message"), str) and emitted_output["message"].strip():
            parts.append(emitted_output["message"].strip())
        elif isinstance(emitted_output.get("text"), str) and emitted_output["text"].strip():
            parts.append(emitted_output["text"].strip())
        else:
            parts.append(json.dumps(emitted_output, ensure_ascii=False, indent=2))
    elif isinstance(emitted_output, str) and emitted_output.strip():
        parts.append(emitted_output.strip())
    elif emitted_output is not None:
        parts.append(json.dumps(emitted_output, ensure_ascii=False, indent=2))
    if stdout.strip() and stdout.strip() not in "\n".join(parts):
        parts.append(stdout.strip())
    return "\n\n".join(part for part in parts if part) or f"Completed skill {skill_name}."


def _bind_tool_arguments(name: str, args: list[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    fields = _TOOL_PARAMETERS.get(name)
    if fields is None:
        raise ToolError("permission_denied", f"Tool {name!r} is not available to compiled skills.")
    values = dict(zip(fields, args))
    if len(args) > len(fields) or (set(values) & set(kwargs)) or (set(kwargs) - set(fields)):
        raise ToolError("invalid_arguments", f"Tool {name} expects ({', '.join(fields)}).")
    return {**values, **kwargs}


class SkillRunner:
    """Executes verified active compiled skills inside the batch_worker + win_job sandbox via ToolFlow."""

    def __init__(
        self,
        config: Any,
        state: Any,
        runtime: Any = None,
        *,
        sandbox_timeout: float = SANDBOX_TIMEOUT_SECONDS,
        max_calls: int = SKILL_SANDBOX_MAX_CALLS,
    ) -> None:
        self.config = config
        self.state = state
        self.runtime = runtime
        self.sandbox_timeout = float(sandbox_timeout)
        self.max_calls = int(max_calls)

    def _log_run_store(
        self,
        tool_flow: ToolFlow,
        attempt: Any,
        skill: Mapping[str, Any],
        *,
        status: str,
        elapsed_ms: float,
        deterministic_ms: float,
        fuzzy_ms: float,
        llm_calls: int,
        taint_sources: Sequence[str],
        detail_note: str = "",
    ) -> None:
        skill_name = str(skill["name"])
        version = int(skill.get("version", 1))
        run_id = tool_flow._trace_run_id(attempt)
        turn_id = getattr(tool_flow.on_event, "turn_id", None) or attempt.id
        detail = (
            f"v{version} elapsed_ms={round(elapsed_ms, 2)} "
            f"deterministic_ms={round(deterministic_ms, 2)} "
            f"fuzzy_ms={round(fuzzy_ms, 2)} llm_calls={llm_calls}"
        )
        if detail_note:
            detail = f"{detail} {detail_note}"

        step_payload = {
            "skill_id": int(skill["id"]),
            "name": skill_name,
            "version": version,
            "status": status,
            "elapsed_ms": round(elapsed_ms, 2),
            "deterministic_ms": round(deterministic_ms, 2),
            "fuzzy_ms": round(fuzzy_ms, 2),
            "llm_calls": int(llm_calls),
            "taint": list(taint_sources),
        }
        try:
            attempt.run.put(f"skill:{skill_name}", step_payload)
        except Exception:
            pass

        if self.state is not None:
            try:
                RunEvents(self.state).append(
                    ToolProgressEvent(
                        turn_id=str(turn_id),
                        run_id=str(run_id),
                        tool_call_id=attempt.id,
                        tool=f"skill:{skill_name}",
                        stage="skill_run",
                        status=status,
                        detail=detail,
                        target=skill_name,
                    )
                )
            except Exception:
                pass

        if tool_flow.on_event is not None and hasattr(tool_flow.on_event, "tool_progress"):
            try:
                tool_flow.on_event.tool_progress(
                    tool=f"skill:{skill_name}",
                    stage="skill_run",
                    status=status,
                    detail=detail,
                    target=skill_name,
                    tool_call_id=attempt.id,
                )
            except Exception:
                pass

    def _invoke_fuzzy_model(
        self,
        fuzzy_template: str,
        payload: Any,
        *,
        tainted: bool,
        mode: str,
        expect_json: bool,
        on_text: Callable[[str], None] | None,
        cancel: threading.Event | None,
    ) -> Result:
        if self.runtime is None:
            raise ToolError("fuzzy_failed", "No local runtime is available for the skill's fuzzy step.")
        instructions = str(fuzzy_template).strip()
        if expect_json:
            instructions += (
                "\nReturn ONLY a valid JSON object matching the expected structured response. "
                "Do not wrap it in markdown fences."
            )
        if tainted:
            instructions = ensure_untrusted_policy(instructions)
            user_msg = untrusted_message(
                payload,
                source="tool_output",
                label="Structured deterministic skill output (JSON):",
            )
        else:
            body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
            user_msg = {"role": "user", "content": body}

        messages = [
            {"role": "system", "content": instructions},
            user_msg,
        ]
        if tainted:
            assert_messages_isolated(messages)

        modes = getattr(self.config, "modes", {}) or {}
        mode_name = mode if mode in modes else ("fast" if "fast" in modes else next(iter(modes)))
        base_mode = modes[mode_name]
        bounded_mode = replace(
            base_mode,
            temperature=0,
            max_tokens=min(SKILL_FUZZY_MAX_TOKENS, base_mode.max_tokens),
        )
        options: dict[str, Any] = {}
        if cancel is not None:
            options["cancel"] = cancel
        if expect_json:
            return self.runtime.generate(messages, mode_name, bounded_mode, **options)
        return self.runtime.generate(messages, mode_name, bounded_mode, on_text, **options)

    def _commit_staged_writes(
        self,
        tool_flow: ToolFlow,
        attempt: Any,
        staged: Sequence[dict[str, Any]],
        user_text: str,
        cancel: threading.Event | None,
    ) -> list[str]:
        """Commit staged writes strictly through ToolFlow approval, Plan Mode, and guard gates."""
        notes: list[str] = []
        csv_idx = 0
        for item in staged:
            check_turn(cancel)
            kind = item["kind"]
            # Each distinct write in a tainted turn requires explicit approval.
            if attempt.taint.sources:
                attempt.taint.approved = False

            if kind == "csv":
                shown = "\n".join(
                    " | ".join(row.get(col, "") for col in item["header"]) for row in item["rows"][:20]
                )
                artifact = artifacts.table(item["name"], item["header"], item["rows"])
                summary = f"Save {len(item['rows'])} row{'s' if len(item['rows']) != 1 else ''} to {item['name']}"
                details = (
                    " | ".join(item["header"])
                    + "\n"
                    + preview(shown, 4000)
                    + (f"\n[{len(item['rows']) - 20} more rows not shown]" if len(item["rows"]) > 20 else "")
                )
                changes = tool_flow.confirm_write(
                    attempt,
                    "batch_run",
                    summary,
                    details,
                    cancel,
                    content=json.dumps([item["header"], item["rows"]], ensure_ascii=False),
                    artifact=artifact,
                )
                kept_rows = artifacts.revise_rows(artifact, item["rows"], changes) if changes else item["rows"]
                with tool_flow.state.transaction("BEGIN IMMEDIATE") as db:
                    tool_flow.guard(db, attempt, writes=True)
                saved_name = write_table_once(
                    attempt.run,
                    f"skill_csv:{csv_idx}",
                    tool_flow.draft_root,
                    item["name"],
                    item["header"],
                    kept_rows,
                )
                csv_idx += 1
                notes.append(f"Saved {len(kept_rows)} row{'s' if len(kept_rows) != 1 else ''} to {saved_name}.")
            elif kind in {"draft_create", "email_draft_create"}:
                receipt = tool_flow.execute(
                    attempt,
                    (kind,),
                    kind,
                    item["raw"],
                    text=user_text,
                    cancel=cancel,
                )
                tool_flow.log(attempt, "outcome", (receipt.tool,), receipt.status, receipt.target)
                notes.append(receipt.display_text())
        return notes

    def _mark_drift_and_log(
        self,
        tool_flow: ToolFlow,
        attempt: Any,
        skill: Mapping[str, Any],
        error: Any,
        *,
        started_at: float,
        deterministic_ms: float,
        fuzzy_ms: float,
        llm_calls: int,
    ) -> SkillExecutionOutcome:
        elapsed_ms = (time.monotonic() - started_at) * 1000.0
        sanitized = sanitize_skill_error(error)
        marked = False
        if self.state is not None:
            bank = SkillBank(self.state)
            try:
                bank.record_outcome(int(skill["id"]), passed=False, error=sanitized)
                bank.mark_needs_repair(int(skill["id"]), sanitized)
                marked = True
            except Exception:
                pass
        taint_sorted = tuple(sorted(attempt.taint.sources))
        self._log_run_store(
            tool_flow,
            attempt,
            skill,
            status="fallback",
            elapsed_ms=elapsed_ms,
            deterministic_ms=deterministic_ms,
            fuzzy_ms=fuzzy_ms,
            llm_calls=llm_calls,
            taint_sources=taint_sorted,
            detail_note=f"needs_repair error={sanitized[:120]}",
        )
        return SkillExecutionOutcome(
            succeeded=False,
            skill_id=int(skill["id"]),
            skill_name=str(skill["name"]),
            skill_version=int(skill.get("version", 1)),
            taint_sources=taint_sorted,
            llm_calls=llm_calls,
            elapsed_ms=elapsed_ms,
            deterministic_ms=deterministic_ms,
            fuzzy_ms=fuzzy_ms,
            fallback_reason=sanitized,
            marked_needs_repair=marked,
        )

    def execute(
        self,
        tool_flow: ToolFlow,
        task_id: int,
        user_text: str,
        match: SkillMatch,
        *,
        mode: str = "fast",
        on_text: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
        parent_turn_id: Any = _UNSET,
        confirm: Any = None,
    ) -> SkillExecutionOutcome:
        """Execute a matched active compiled skill, falling back cleanly on drift."""
        started_at = time.monotonic()
        skill = match.skill
        skill_id = int(skill["id"])
        skill_name = str(skill["name"])
        skill_version = int(skill.get("version", 1))
        fuzzy_template = str(skill.get("fuzzy_prompt_template") or "").strip() or None

        attempt = tool_flow.attempt(task_id, "skill", confirm=confirm, parent_turn_id=parent_turn_id)

        # Hard Plan Mode gate: never run a write skill while Plan Mode is enabled.
        if tool_flow.only is not None and not attempt.approved_plan and skill_performs_writes(skill):
            raise plan_mode_error()

        ast_ok, ast_error = validate_deterministic_code(str(skill.get("deterministic_code") or ""))
        if not ast_ok:
            return self._mark_drift_and_log(
                tool_flow,
                attempt,
                skill,
                f"AST validation failed: {ast_error}",
                started_at=started_at,
                deterministic_ms=0.0,
                fuzzy_ms=0.0,
                llm_calls=0,
            )

        output_schema = skill.get("output_schema") if isinstance(skill.get("output_schema"), Mapping) else {}
        tool_names: list[str] = ["get_inputs", "emit_output", *sorted(_TOOL_PARAMETERS)]
        if fuzzy_template is not None:
            tool_names.append("fuzzy_step")

        emitted: list[Any] = []
        staged_writes: list[dict[str, Any]] = []
        staged_csvs: list[dict[str, Any]] = []
        tool_calls: list[str] = []
        llm_calls = 0
        fuzzy_ms = 0.0
        fuzzy_first_token_ms: float | None = None
        streamed_fuzzy_reply: Result | None = None

        def handle(name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
            nonlocal llm_calls, fuzzy_ms, fuzzy_first_token_ms
            check_turn(cancel)

            if name == "get_inputs":
                if args or kwargs:
                    raise ToolError("invalid_arguments", "get_inputs() takes no arguments.")
                return dict(match.inputs)

            if name == "emit_output":
                if len(args) == 1 and not kwargs:
                    value = args[0]
                elif "value" in kwargs and not args and len(kwargs) == 1:
                    value = kwargs["value"]
                else:
                    raise ToolError("invalid_arguments", "emit_output expects a single result value.")
                out_errors = validate_value_against_schema(value, dict(output_schema), path="output")
                if out_errors:
                    raise ToolError("schema_violation", "output_schema violation: " + "; ".join(out_errors[:3]))
                emitted.append(value)
                return True

            if name == "fuzzy_step":
                if fuzzy_template is None:
                    raise ToolError("fuzzy_limit", "fuzzy_step called without a declared fuzzy_prompt_template.")
                if llm_calls >= 1:
                    raise ToolError("fuzzy_limit", "At most one narrow fuzzy step call is allowed per skill run.")
                payload = args[0] if (len(args) == 1 and not kwargs) else (kwargs if not args else None)
                if not isinstance(payload, dict):
                    raise ToolError("schema_violation", "fuzzy_step expects a single JSON object payload.")
                fuzzy_start = time.monotonic()
                llm_calls += 1
                reply = self._invoke_fuzzy_model(
                    fuzzy_template,
                    payload,
                    tainted=bool(attempt.taint.sources),
                    mode=mode,
                    expect_json=True,
                    on_text=None,
                    cancel=cancel,
                )
                fuzzy_ms += (time.monotonic() - fuzzy_start) * 1000.0
                fuzzy_first_token_ms = reply.first_token_ms
                if reply.canceled or (cancel is not None and cancel.is_set()):
                    raise ToolError("canceled", "Canceled.")
                if not reply.usable:
                    raise ToolError("fuzzy_failed", f"Fuzzy step returned unusable reply ({reply.finish_reason!r}).")
                tool_calls.append("fuzzy_step")
                try:
                    return strict_json(reply.text)
                except ToolError:
                    # Fall back to dict wrapper if skill fixture doesn't require strict JSON object.
                    raise ToolError("fuzzy_failed", "Fuzzy step did not return valid JSON.") from None

            values = _bind_tool_arguments(name, args, kwargs)
            allowed = tool_flow.allowed(attempt.task["role"])
            tool_calls.append(name)

            if name == "read_csv":
                if "draft_read" not in allowed and "batch_run" not in allowed:
                    raise ToolError("permission_denied", "read_csv is not permitted in this chat.")
                if not isinstance(values.get("name"), str) or not values["name"].strip():
                    raise ToolError("invalid_arguments", "read_csv requires a CSV file name.")
                with tool_flow.state.transaction("BEGIN") as db:
                    tool_flow.guard(db, attempt, writes=False)
                attempt.taint.mark("list")
                table = read_table(tool_flow.draft_root, values["name"])
                tool_flow.log(attempt, "outcome", ("draft_read",), "read", table.name)
                return table.rows

            if name == "save_csv":
                if tool_flow.only is not None and not attempt.approved_plan:
                    raise plan_mode_error()
                if "draft_create" not in allowed and "batch_run" not in allowed:
                    raise ToolError("permission_denied", "save_csv is not permitted in this chat.")
                table_item = BatchSteps.table(values.get("name"), values.get("rows"), staged_csvs)
                staged_csvs.append(table_item)
                staged_writes.append(table_item)
                return table_item["name"]

            raw_json = json.dumps(values, ensure_ascii=False)
            if name in _BATCH_READ_TOOLS:
                receipt = tool_flow.execute(attempt, (name,), name, raw_json, cancel=cancel)
                tool_flow.log(attempt, "outcome", (receipt.tool,), receipt.status, receipt.target)
                return receipt.source

            if name in {"draft_create", "email_draft_create"}:
                if tool_flow.only is not None and not attempt.approved_plan:
                    raise plan_mode_error()
                if name not in allowed:
                    raise ToolError("permission_denied", f"{name} is not permitted in this chat.")
                validated = validate_arguments(name, raw_json)
                if name == "draft_create":
                    assert isinstance(validated, DraftCreate)
                    tool_flow.scope(name, validated.name)
                    staged_writes.append({"kind": name, "raw": validated.model_dump_json()})
                    return validated.name
                assert isinstance(validated, EmailDraftCreate)
                staged_writes.append({"kind": name, "raw": validated.model_dump_json()})
                return validated.subject

            raise ToolError("permission_denied", f"Tool {name!r} is not available to compiled skills.")

        def handle_tool_error(exc: ToolError, det_elapsed_ms: float) -> SkillExecutionOutcome:
            if exc.code in _NON_FALLBACK_ERROR_CODES:
                self._log_run_store(
                    tool_flow,
                    attempt,
                    skill,
                    status="canceled" if exc.code == "canceled" else "blocked",
                    elapsed_ms=(time.monotonic() - started_at) * 1000.0,
                    deterministic_ms=det_elapsed_ms,
                    fuzzy_ms=fuzzy_ms,
                    llm_calls=llm_calls,
                    taint_sources=tuple(sorted(attempt.taint.sources)),
                    detail_note=f"code={exc.code}",
                )
                raise exc
            return self._mark_drift_and_log(
                tool_flow,
                attempt,
                skill,
                f"{exc.code}: {exc}",
                started_at=started_at,
                deterministic_ms=det_elapsed_ms,
                fuzzy_ms=fuzzy_ms,
                llm_calls=llm_calls,
            )

        det_start = time.monotonic()
        try:
            with pause_turn_limit():
                stdout = run_in_sandbox(
                    str(skill["deterministic_code"]),
                    tool_names,
                    handle,
                    cancel=cancel,
                    timeout_seconds=self.sandbox_timeout,
                    max_calls=self.max_calls,
                    propagate_codes=_SANDBOX_PROPAGATE_CODES,
                )
        except ToolError as exc:
            det_ms = max(0.0, (time.monotonic() - det_start) * 1000.0 - fuzzy_ms)
            return handle_tool_error(exc, det_ms)
        except Exception as exc:
            det_ms = max(0.0, (time.monotonic() - det_start) * 1000.0 - fuzzy_ms)
            return self._mark_drift_and_log(
                tool_flow,
                attempt,
                skill,
                f"{type(exc).__name__}: {exc}",
                started_at=started_at,
                deterministic_ms=det_ms,
                fuzzy_ms=fuzzy_ms,
                llm_calls=llm_calls,
            )

        det_ms = max(0.0, (time.monotonic() - det_start) * 1000.0 - fuzzy_ms)

        # Validate deterministic outputs against output_schema_json / assertions_json BEFORE committing writes.
        final_output, validation_error = _validate_runtime_output(emitted, stdout, tool_calls, skill, match.inputs)
        if validation_error is not None:
            return self._mark_drift_and_log(
                tool_flow,
                attempt,
                skill,
                f"assertion_failed: {validation_error}",
                started_at=started_at,
                deterministic_ms=det_ms,
                fuzzy_ms=fuzzy_ms,
                llm_calls=llm_calls,
            )

        # Commit staged writes through ToolFlow (enforcing taint, confirm_write, Plan Mode, guard).
        write_notes: list[str] = []
        if staged_writes:
            try:
                write_notes = self._commit_staged_writes(tool_flow, attempt, staged_writes, user_text, cancel)
            except ToolError as exc:
                return handle_tool_error(exc, det_ms)

        # Post-deterministic bounded fuzzy step if fuzzy_prompt_template is present and not already called inline.
        if fuzzy_template is not None and llm_calls == 0:
            fuzzy_start = time.monotonic()
            llm_calls += 1
            try:
                streamed_fuzzy_reply = self._invoke_fuzzy_model(
                    fuzzy_template,
                    final_output if final_output is not None else {"stdout": stdout},
                    tainted=bool(attempt.taint.sources),
                    mode=mode,
                    expect_json=False,
                    on_text=on_text,
                    cancel=cancel,
                )
            except Exception as exc:
                fuzzy_ms += (time.monotonic() - fuzzy_start) * 1000.0
                return self._mark_drift_and_log(
                    tool_flow,
                    attempt,
                    skill,
                    f"fuzzy_failed: {exc}",
                    started_at=started_at,
                    deterministic_ms=det_ms,
                    fuzzy_ms=fuzzy_ms,
                    llm_calls=llm_calls,
                )
            fuzzy_ms += (time.monotonic() - fuzzy_start) * 1000.0
            fuzzy_first_token_ms = streamed_fuzzy_reply.first_token_ms
            if streamed_fuzzy_reply.canceled or (cancel is not None and cancel.is_set()):
                self._log_run_store(
                    tool_flow,
                    attempt,
                    skill,
                    status="canceled",
                    elapsed_ms=(time.monotonic() - started_at) * 1000.0,
                    deterministic_ms=det_ms,
                    fuzzy_ms=fuzzy_ms,
                    llm_calls=llm_calls,
                    taint_sources=tuple(sorted(attempt.taint.sources)),
                )
                return SkillExecutionOutcome(
                    succeeded=True,
                    skill_id=skill_id,
                    skill_name=skill_name,
                    skill_version=skill_version,
                    reply=streamed_fuzzy_reply,
                    emitted_output=final_output,
                    stdout=stdout,
                    tool_calls=tuple(tool_calls),
                    taint_sources=tuple(sorted(attempt.taint.sources)),
                    llm_calls=llm_calls,
                    elapsed_ms=(time.monotonic() - started_at) * 1000.0,
                    deterministic_ms=det_ms,
                    fuzzy_ms=fuzzy_ms,
                )
            if not streamed_fuzzy_reply.usable:
                return self._mark_drift_and_log(
                    tool_flow,
                    attempt,
                    skill,
                    f"fuzzy_failed: unusable model response ({streamed_fuzzy_reply.finish_reason!r})",
                    started_at=started_at,
                    deterministic_ms=det_ms,
                    fuzzy_ms=fuzzy_ms,
                    llm_calls=llm_calls,
                )
            final_text = streamed_fuzzy_reply.text
        else:
            final_text = _render_deterministic_reply(skill_name, final_output, stdout, write_notes)
            if on_text is not None:
                on_text(final_text)

        elapsed_ms = (time.monotonic() - started_at) * 1000.0
        taint_sorted = tuple(sorted(attempt.taint.sources))

        # Persist completed turn and propagate accumulated taint into conversation history.
        if self.state is not None and (cancel is None or not cancel.is_set()):
            note = f"[Jarvis ran compiled skill {skill_name} v{skill_version}: {len(tool_calls)} tool calls.]"
            kept_text = ADDRESS.sub("[address]", " ".join(write_notes) if write_notes else note)
            try:
                self.state.save_turn(
                    attempt.task,
                    attempt.generation,
                    user_text,
                    kept_text,
                    note=note,
                    shown=final_text,
                    parent_turn_id=parent_turn_id,
                    taint=attempt.taint.sources - {"script"},
                )
            except Exception:
                pass

            try:
                SkillBank(self.state).record_outcome(skill_id, passed=True)
            except Exception:
                pass

        self._log_run_store(
            tool_flow,
            attempt,
            skill,
            status="passed",
            elapsed_ms=elapsed_ms,
            deterministic_ms=det_ms,
            fuzzy_ms=fuzzy_ms,
            llm_calls=llm_calls,
            taint_sources=taint_sorted,
        )

        reply = Result(
            text=final_text,
            first_token_ms=0.0 if llm_calls == 0 else fuzzy_first_token_ms,
            elapsed_ms=elapsed_ms,
            finish_reason="stop",
        )
        return SkillExecutionOutcome(
            succeeded=True,
            skill_id=skill_id,
            skill_name=skill_name,
            skill_version=skill_version,
            reply=reply,
            emitted_output=final_output,
            stdout=stdout,
            tool_calls=tuple(tool_calls),
            taint_sources=taint_sorted,
            llm_calls=llm_calls,
            elapsed_ms=elapsed_ms,
            deterministic_ms=det_ms,
            fuzzy_ms=fuzzy_ms,
        )
