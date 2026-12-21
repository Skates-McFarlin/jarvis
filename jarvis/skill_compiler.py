"""Overnight Layer 3 Skill Compiler: clusters recurring workflow traces, decomposes them into
deterministic Python + optional bounded fuzzy LLM steps, and verifies proposals in the sandbox.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import json
import logging
import threading
from typing import Any

from .config import JarvisError
from .resource_governor import governor_llm_scope, is_governor_preempted
from .skill_bank import SkillBank
from .skill_traces import completed_traces_for_intent
from .skill_verify import (
    AssertionResult,
    COMPILER_MAX_TOKENS,
    ClusterCompileOutcome,
    CompilePassSummary,
    CompiledSkillProposal,
    DEFAULT_MAX_CLUSTERS,
    DEFAULT_MAX_REPAIR_FAILURES,
    DEFAULT_MIN_TRACES,
    FuzzyStepSpec,
    MAX_CLUSTER_TRACES,
    MAX_SCHEMA_BYTES,
    RepairPassSummary,
    SANDBOX_CPU_SECONDS,
    SANDBOX_MAX_CALLS,
    SANDBOX_MEMORY_BYTES,
    SANDBOX_MESSAGE_BYTES,
    SANDBOX_TIMEOUT_SECONDS,
    STANDARD_MOCK_TOOLS,
    SkillAssertionSpec,
    SkillRepairOutcome,
    TraceCluster,
    VerificationReport,
    WORKER,
    _FORBIDDEN_CALL_NAMES,
    _RESERVED_SANDBOX_TOOLS,
    _SAFE_TOOL_NAME_RE,
    _VALID_JSON_SCHEMA_TYPES,
    _WRITE_MOCK_TOOLS,
    _check_finite_json,
    _is_ordered_subsequence,
    _matches_json_type,
    _mock_write_receipt,
    _resolve_mock_result,
    _validate_schema_dict,
    parse_skill_proposal,
    run_in_sandbox,
    validate_deterministic_code,
    validate_value_against_schema,
    verify_proposal,
)


logger = logging.getLogger(__name__)


SKILL_COMPILER_INSTRUCTIONS = (
    "You compile a recurring Jarvis workflow cluster into a verified reusable skill.\n"
    "Analyze the sanitized workflow traces (tool sequences, argument schemas, safe literals, and output shapes) "
    "and decompose the workflow selectively into:\n"
    "1. deterministic_code: Python code written STRICTLY in the jarvis/batch_worker.py subset.\n"
    "   - Do NOT use imports, classes, with-statements, assert, decorators, global/del, generators, .format(), "
    ".format_map(), or any dunder (__*) names/attributes.\n"
    "   - Only standard builtins (abs, all, any, bool, dict, enumerate, filter, float, int, isinstance, len, list, "
    "map, max, min, range, reversed, round, set, sorted, str, sum, tuple, zip, print) and standard str/list/dict/set "
    "methods are available.\n"
    "   - Read skill inputs with `inputs = get_inputs()`.\n"
    "   - Call Jarvis tools (e.g. read_csv, save_csv, file_read, draft_read, email_search, email_read, draft_create, "
    "email_draft_create) for deterministic data access and transformations.\n"
    "   - Emit the final structured result via `emit_output(result)` matching output_schema.\n"
    "2. fuzzy_step: null if the workflow is fully deterministic, OR at most ONE narrow fuzzy step (judgment, "
    "drafting, or summarizing) with explicit purpose, prompt_template, input_schema, and output_schema. "
    "If declared, deterministic_code calls `fuzzy_step(payload)` at most once with a dict matching "
    "fuzzy_step.input_schema.\n"
    "3. input_schema and output_schema: explicit JSON Schema objects for the compiled skill.\n"
    "4. assertions: 1 to 5 synthetic/fixture test cases with inputs, mock_tools, and expected_output "
    "(plus optional expected_stdout_contains and expected_tool_calls). Every assertion must pass 100% in the "
    "isolated sandbox.\n"
    "Never invent real personal data, local file paths, or secrets in examples or assertions."
)


SKILL_REPAIR_INSTRUCTIONS = (
    "You repair a previously compiled Jarvis skill that failed on the hot path due to schema, data, or tool drift.\n"
    "Inspect the existing skill definition, its sanitized last_error, and any recent completed workflow traces.\n"
    "Produce a fixed CompiledSkillProposal with:\n"
    "1. deterministic_code strictly within the jarvis/batch_worker.py subset (no imports, classes, with, assert, "
    "decorators, global/del, .format(), or dunder names).\n"
    "2. At most one optional narrow fuzzy_step with explicit input_schema and output_schema.\n"
    "3. Valid input_schema and output_schema JSON Schema objects.\n"
    "4. 1 to 5 synthetic/fixture assertions that cover both normal cases and the failure/drift case so all "
    "assertions pass 100% in the isolated sandbox.\n"
    "Never include real personal data, local file paths, or secrets."
)


def cluster_completed_traces(
    state: Any,
    *,
    min_traces: int = DEFAULT_MIN_TRACES,
    max_clusters: int = DEFAULT_MAX_CLUSTERS,
    traces_per_cluster: int = MAX_CLUSTER_TRACES,
) -> list[TraceCluster]:
    """Find recurring 'completed' workflow_traces clusters ready for compilation or repair.

    Skips intent signatures that already have a compiled skill unless the latest skill for that
    signature is marked 'needs_repair'.
    """
    threshold = max(1, int(min_traces))
    limit = max(1, int(max_clusters))
    existing_by_intent = SkillBank(state).latest_intent_statuses()

    with state.transaction("BEGIN") as db:
        rows = db.execute(
            """SELECT intent_signature, COUNT(*) AS cnt, MAX(id) AS latest_id
               FROM workflow_traces
               WHERE project=? AND outcome='completed'
               GROUP BY intent_signature
               HAVING COUNT(*) >= ?
               ORDER BY cnt DESC, latest_id DESC""",
            (state.project, threshold),
        ).fetchall()

    clusters: list[TraceCluster] = []
    for row in rows:
        signature = str(row["intent_signature"])
        total_count = int(row["cnt"])
        existing = existing_by_intent.get(signature)
        repair_skill_id: int | None = None
        repair_skill_name: str | None = None
        if existing is not None:
            if str(existing["status"]) != "needs_repair":
                continue
            repair_skill_id = int(existing["id"])
            repair_skill_name = str(existing["name"])

        traces = completed_traces_for_intent(state, signature, limit=max(threshold, int(traces_per_cluster)))
        if len(traces) < threshold:
            continue
        trace_ids = tuple(int(item["id"]) for item in traces)
        clusters.append(
            TraceCluster(
                intent_signature=signature,
                traces=tuple(traces[: max(1, int(traces_per_cluster))]),
                trace_ids=trace_ids,
                total_count=total_count,
                repair_skill_id=repair_skill_id,
                repair_skill_name=repair_skill_name,
            )
        )
        if len(clusters) >= limit:
            break
    return clusters



def has_compilable_clusters(state: Any, *, min_traces: int = DEFAULT_MIN_TRACES) -> bool:
    """Fast DB-only check for whether at least one trace cluster is ready to compile."""
    return bool(cluster_completed_traces(state, min_traces=min_traces, max_clusters=1, traces_per_cluster=min_traces))


def has_repairable_skills(state: Any) -> bool:
    """Fast DB-only check for whether at least one compiled skill is marked 'needs_repair'."""
    return bool(SkillBank(state).list(status="needs_repair", limit=1))


def _summarize_traces(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "trace_id": int(trace["id"]),
            "harness_tier": trace.get("harness_tier", "compact"),
            "step_count": int(trace.get("step_count", len(trace.get("steps") or []))),
            "taint_sources": trace.get("taint_sources") or [],
            "steps": trace.get("steps") or [],
        }
        for trace in traces
    ]


def build_compilation_messages(cluster: TraceCluster) -> list[dict[str, str]]:
    """Build sanitized prompt messages asking the local model to decompose one trace cluster."""
    trace_summaries = _summarize_traces(cluster.traces)
    payload: dict[str, Any] = {
        "intent_signature": cluster.intent_signature,
        "completed_trace_count": cluster.total_count,
        "available_standard_tools": list(STANDARD_MOCK_TOOLS),
        "traces": trace_summaries,
    }
    if cluster.repair_skill_name is not None:
        payload["repair_existing_skill"] = cluster.repair_skill_name
    return [
        {"role": "system", "content": SKILL_COMPILER_INSTRUCTIONS},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def build_repair_messages(
    skill: dict[str, Any],
    traces: Sequence[dict[str, Any]] = (),
) -> list[dict[str, str]]:
    """Build sanitized prompt messages asking the local model to repair a drifted skill."""
    trace_summaries = _summarize_traces(traces)
    payload: dict[str, Any] = {
        "existing_skill": {
            "name": skill.get("name"),
            "version": int(skill.get("version", 1)),
            "intent_pattern": skill.get("intent_pattern"),
            "trigger_examples": skill.get("trigger_examples") or [],
            "deterministic_code": skill.get("deterministic_code") or "",
            "fuzzy_prompt_template": skill.get("fuzzy_prompt_template"),
            "input_schema": skill.get("input_schema") or {},
            "output_schema": skill.get("output_schema") or {},
            "assertions": skill.get("assertions") or [],
            "last_error": skill.get("last_error"),
            "pass_count": int(skill.get("pass_count", 0)),
            "fail_count": int(skill.get("fail_count", 0)),
        },
        "available_standard_tools": list(STANDARD_MOCK_TOOLS),
        "recent_traces": trace_summaries,
    }
    return [
        {"role": "system", "content": SKILL_REPAIR_INSTRUCTIONS},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]



class SkillCompiler:
    """Overnight compiler turning recurring workflow traces into verified pending_approval skills."""

    def __init__(
        self,
        config: Any,
        state: Any,
        runtime: Any,
        *,
        governor: Any = None,
        min_traces: int = DEFAULT_MIN_TRACES,
        max_clusters: int = DEFAULT_MAX_CLUSTERS,
        sandbox_timeout: float = SANDBOX_TIMEOUT_SECONDS,
    ) -> None:
        self.config = config
        self.state = state
        self.runtime = runtime
        self.governor = governor
        self.min_traces = max(1, int(min_traces))
        self.max_clusters = max(1, int(max_clusters))
        self.sandbox_timeout = float(sandbox_timeout)

    def _is_preempted(self, cancel: threading.Event | None) -> bool:
        return is_governor_preempted(self.governor, cancel)

    def _llm_scope(self, step_id: str):
        return governor_llm_scope(self.governor, step_id)

    def find_clusters(self, *, max_clusters: int | None = None) -> list[TraceCluster]:
        return cluster_completed_traces(
            self.state,
            min_traces=self.min_traces,
            max_clusters=self.max_clusters if max_clusters is None else max_clusters,
        )

    def _record_repair_failure(self, cluster: TraceCluster, error: str) -> None:
        if cluster.repair_skill_id is not None:
            try:
                SkillBank(self.state).mark_needs_repair(cluster.repair_skill_id, error)
            except Exception:
                pass

    def compile_cluster(
        self,
        cluster: TraceCluster,
        *,
        cancel: threading.Event | None = None,
        step_id: str = "skill_compile",
    ) -> ClusterCompileOutcome:
        """Synthesize, AST-check, sandbox-verify, and stage one trace cluster if 100% pass."""
        if self._is_preempted(cancel):
            return ClusterCompileOutcome(
                intent_signature=cluster.intent_signature,
                compiled=False,
                canceled=True,
                error="preempted",
            )

        messages = build_compilation_messages(cluster)
        modes = getattr(self.config, "modes", {}) or {}
        mode_name = "thinking" if "thinking" in modes else "fast"
        base = modes[mode_name]
        mode = replace(base, temperature=0, max_tokens=min(COMPILER_MAX_TOKENS, base.max_tokens))

        with self._llm_scope(step_id):
            if cancel is not None and cancel.is_set():
                return ClusterCompileOutcome(
                    intent_signature=cluster.intent_signature,
                    compiled=False,
                    canceled=True,
                    error="canceled",
                )
            response = self.runtime.generate(
                messages,
                mode_name,
                mode,
                envelope=CompiledSkillProposal.model_json_schema(),
                cancel=cancel,
            )

        if response.canceled or (cancel is not None and cancel.is_set()):
            return ClusterCompileOutcome(
                intent_signature=cluster.intent_signature,
                compiled=False,
                canceled=True,
                error="canceled",
            )
        if not response.usable:
            err = f"Model response unusable (finish_reason={response.finish_reason!r})."
            self._record_repair_failure(cluster, err)
            return ClusterCompileOutcome(intent_signature=cluster.intent_signature, compiled=False, error=err)

        proposal, parse_error = parse_skill_proposal(response.text)
        if proposal is None:
            err = f"Invalid skill proposal: {parse_error}"
            self._record_repair_failure(cluster, err)
            return ClusterCompileOutcome(intent_signature=cluster.intent_signature, compiled=False, error=err)

        report = verify_proposal(proposal, cancel=cancel, timeout_seconds=self.sandbox_timeout)
        if report.canceled or (cancel is not None and cancel.is_set()):
            return ClusterCompileOutcome(
                intent_signature=cluster.intent_signature,
                compiled=False,
                canceled=True,
                verification=report,
                error="canceled",
            )
        if not report.passed:
            err = report.error or "Sandbox verification failed."
            self._record_repair_failure(cluster, err)
            return ClusterCompileOutcome(
                intent_signature=cluster.intent_signature,
                compiled=False,
                verification=report,
                error=err,
            )

        bank = SkillBank(self.state)
        skill_name = cluster.repair_skill_name or proposal.name
        staged = bank.stage(
            name=skill_name,
            intent_pattern=cluster.intent_signature,
            trigger_examples=proposal.trigger_examples,
            deterministic_code=proposal.deterministic_code,
            fuzzy_prompt_template=proposal.fuzzy_step.prompt_template if proposal.fuzzy_step else None,
            input_schema=proposal.input_schema,
            output_schema=proposal.output_schema,
            assertions=[item.model_dump() for item in proposal.assertions],
            source_trace_ids=cluster.trace_ids,
            status="pending_approval",
            pass_count=report.passed_count,
            fail_count=0,
            last_error=None,
        )
        return ClusterCompileOutcome(
            intent_signature=cluster.intent_signature,
            compiled=True,
            skill=staged,
            verification=report,
        )

    def compile_pending(
        self,
        *,
        cancel: threading.Event | None = None,
        run_prefix: str = "skill_compile",
    ) -> CompilePassSummary:
        """Compile all eligible trace clusters, checking cancel preemption before each cluster."""
        clusters = self.find_clusters()
        outcomes: list[ClusterCompileOutcome] = []
        compiled = 0
        rejected = 0
        canceled = False

        for idx, cluster in enumerate(clusters):
            if self._is_preempted(cancel):
                canceled = True
                break
            outcome = self.compile_cluster(cluster, cancel=cancel, step_id=f"{run_prefix}:{idx}")
            outcomes.append(outcome)
            if outcome.compiled:
                compiled += 1
            elif not outcome.canceled:
                rejected += 1
            if outcome.canceled or self._is_preempted(cancel):
                canceled = True
                break

        return CompilePassSummary(
            clusters_considered=len(outcomes),
            skills_compiled=compiled,
            skills_rejected=rejected,
            canceled=canceled,
            outcomes=tuple(outcomes),
        )

    def _record_skill_repair_failure(
        self,
        skill_id: int,
        error: str,
        *,
        max_failures: int = DEFAULT_MAX_REPAIR_FAILURES,
    ) -> str:
        """Record a failed repair attempt, keeping status 'needs_repair' or 'disabled' (never 'active')."""
        bank = SkillBank(self.state)
        try:
            updated = bank.record_outcome(skill_id, passed=False, error=error)
            if int(updated.get("fail_count", 0)) >= max(1, int(max_failures)):
                disabled = bank.disable(skill_id, reason=error)
                return str(disabled["status"])
            marked = bank.mark_needs_repair(skill_id, error)
            return str(marked["status"])
        except Exception:
            return "needs_repair"

    def repair_skill(
        self,
        skill: dict[str, Any],
        *,
        cancel: threading.Event | None = None,
        step_id: str = "skill_repair",
        max_failures: int = DEFAULT_MAX_REPAIR_FAILURES,
    ) -> SkillRepairOutcome:
        """Re-synthesize and sandbox-verify one 'needs_repair' skill. Never activates broken code."""
        skill_id = int(skill["id"])
        skill_name = str(skill["name"])
        intent_signature = str(skill["intent_pattern"])

        if self._is_preempted(cancel):
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=str(skill.get("status", "needs_repair")),
                canceled=True,
                error="preempted",
            )

        traces = completed_traces_for_intent(self.state, intent_signature, limit=MAX_CLUSTER_TRACES)
        messages = build_repair_messages(skill, traces)
        modes = getattr(self.config, "modes", {}) or {}
        mode_name = "thinking" if "thinking" in modes else "fast"
        base = modes[mode_name]
        mode = replace(base, temperature=0, max_tokens=min(COMPILER_MAX_TOKENS, base.max_tokens))

        with self._llm_scope(step_id):
            if cancel is not None and cancel.is_set():
                return SkillRepairOutcome(
                    skill_id=skill_id,
                    skill_name=skill_name,
                    intent_signature=intent_signature,
                    repaired=False,
                    final_status=str(skill.get("status", "needs_repair")),
                    canceled=True,
                    error="canceled",
                )
            response = self.runtime.generate(
                messages,
                mode_name,
                mode,
                envelope=CompiledSkillProposal.model_json_schema(),
                cancel=cancel,
            )

        if response.canceled or (cancel is not None and cancel.is_set()):
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=str(skill.get("status", "needs_repair")),
                canceled=True,
                error="canceled",
            )
        if not response.usable:
            err = f"Repair model response unusable (finish_reason={response.finish_reason!r})."
            final_status = self._record_skill_repair_failure(skill_id, err, max_failures=max_failures)
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=final_status,
                error=err,
            )

        proposal, parse_error = parse_skill_proposal(response.text)
        if proposal is None:
            err = f"Invalid repaired skill proposal: {parse_error}"
            final_status = self._record_skill_repair_failure(skill_id, err, max_failures=max_failures)
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=final_status,
                error=err,
            )

        report = verify_proposal(proposal, cancel=cancel, timeout_seconds=self.sandbox_timeout)
        if report.canceled or (cancel is not None and cancel.is_set()):
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=str(skill.get("status", "needs_repair")),
                canceled=True,
                verification=report,
                error="canceled",
            )
        if not report.passed:
            err = report.error or "Repaired skill failed sandbox verification."
            final_status = self._record_skill_repair_failure(skill_id, err, max_failures=max_failures)
            return SkillRepairOutcome(
                skill_id=skill_id,
                skill_name=skill_name,
                intent_signature=intent_signature,
                repaired=False,
                final_status=final_status,
                verification=report,
                error=err,
            )

        trace_ids = sorted(
            {
                *(int(tid) for tid in (skill.get("source_trace_ids") or ())),
                *(int(t["id"]) for t in traces),
            }
        )
        bank = SkillBank(self.state)
        staged = bank.stage(
            name=skill_name,
            intent_pattern=intent_signature,
            trigger_examples=proposal.trigger_examples,
            deterministic_code=proposal.deterministic_code,
            fuzzy_prompt_template=proposal.fuzzy_step.prompt_template if proposal.fuzzy_step else None,
            input_schema=proposal.input_schema,
            output_schema=proposal.output_schema,
            assertions=[item.model_dump() for item in proposal.assertions],
            source_trace_ids=trace_ids,
            status="pending_approval",
            pass_count=report.passed_count,
            fail_count=0,
            last_error=None,
        )
        return SkillRepairOutcome(
            skill_id=skill_id,
            skill_name=skill_name,
            intent_signature=intent_signature,
            repaired=True,
            final_status=str(staged["status"]),
            skill=staged,
            verification=report,
        )

    def repair_skills(
        self,
        *,
        cancel: threading.Event | None = None,
        run_prefix: str = "skill_repair",
        max_skills: int | None = None,
        max_failures: int = DEFAULT_MAX_REPAIR_FAILURES,
    ) -> RepairPassSummary:
        """Re-synthesize and sandbox-verify all 'needs_repair' skills during sleep cycle."""
        limit = self.max_clusters if max_skills is None else max(1, int(max_skills))
        broken_skills = SkillBank(self.state).list(status="needs_repair", limit=limit)
        outcomes: list[SkillRepairOutcome] = []
        repaired = 0
        failed = 0
        canceled = False

        for idx, skill in enumerate(broken_skills):
            if self._is_preempted(cancel):
                canceled = True
                break
            outcome = self.repair_skill(
                skill,
                cancel=cancel,
                step_id=f"{run_prefix}:{idx}",
                max_failures=max_failures,
            )
            outcomes.append(outcome)
            if outcome.repaired:
                repaired += 1
            elif not outcome.canceled:
                failed += 1
            if outcome.canceled or self._is_preempted(cancel):
                canceled = True
                break

        return RepairPassSummary(
            skills_considered=len(outcomes),
            skills_repaired=repaired,
            skills_failed=failed,
            canceled=canceled,
            outcomes=tuple(outcomes),
        )
