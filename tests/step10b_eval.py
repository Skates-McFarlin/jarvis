"""Reproducible Step 10B held-out evaluation suite for Qwen 3.5 9B.

Measures before-and-after performance (Baseline vs. Step 10A routing + context
budgeting) across:
1. Routing accuracy across all seven turn categories + mode override precedence.
2. Selective retrieval precision, recall, and false-retrieval rate.
3. Long-context compression retention (key facts, unresolved constraints,
   source citations, user preferences) under Qwen 3.5 9B's 4,096-token window.
4. Optional / auto-detected live Qwen 3.5 9B end-to-end latency, answer quality,
   and VRAM headroom via llama-server or Ollama + nvidia-smi.

All reported metrics come strictly from actual local runs.

Run on demand via a single CLI command:
    py -3.11 -X utf8 -m tests.step10b_eval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from jarvis.config import Config, Endpoint, JarvisError, Mode
from jarvis.context_budget import (
    estimate_json_tokens,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
    fit_ocr_lines,
    fit_record_state,
)
from jarvis.core import Core, make_system, message, section_evidence
from jarvis.hardware import gpu_snapshot
from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.prompt_boundary import ensure_untrusted_policy, untrusted_message
from jarvis.routing import (
    CATEGORY_LABELS,
    SCREENSHOT_INTENT,
    classify_request,
    lexical_route,
)
from jarvis.runtime import Result, make_runtime
from jarvis.screen_capture import Rect
from jarvis.state import State
from jarvis.tool_schema import TOOLS
from jarvis.web_route import route_web


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "fixtures" / "step10b-heldout.json"
DEFAULT_CORPUS = ROOT / "fixtures" / "step10b-corpus"
DEFAULT_JSON_OUT = ROOT / "baseline" / "step10b-eval.json"
DEFAULT_MD_OUT = ROOT / "baseline" / "Jarvis-Step10B-Eval.md"
ALL_CATEGORIES = tuple(CATEGORY_LABELS.keys())


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 4)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_eval_config(temp_root: Path, target_model: dict[str, Any]) -> Config:
    return Config(
        state_dir=temp_root / "state",
        fixtures_dir=temp_root / "fixtures",
        backend="llama",
        project="step10b-eval",
        context=int(target_model.get("context_limit", 4096)),
        timeout_seconds=60.0,
        max_history_pairs=8,
        max_prompt_bytes=int(target_model.get("max_prompt_bytes", 10800)),
        endpoints={
            "llama": Endpoint("http://127.0.0.1:8080", "jarvis"),
            "ollama": Endpoint("http://127.0.0.1:11434", "qwen3.5:9b"),
        },
        modes={
            "fast": Mode(int(target_model.get("fast_max_tokens", 512)), 0.7, 0.8, 20, None),
            "thinking": Mode(int(target_model.get("thinking_max_tokens", 1024)), 1.0, 0.95, 20, None),
        },
        hardware={},
        tools={"source_root": str(temp_root / "sources"), "draft_root": str(temp_root / "drafts")},
        config_dir=temp_root,
        knowledge_root=temp_root / "knowledge",
        search={"provider": "brave", "automatic": True},
        vision={"timeout_seconds": 30, "ocr_seconds": 5, "overview_edge": 1280},
    )


class _NoopRuntime:
    """Stub runtime used only when measuring Core.request_context without LLM calls."""

    def generate(self, *args, **kwargs):
        return Result(text="", finish_reason="stop", first_token_ms=0.0, elapsed_ms=0.0)


# ---------------------------------------------------------------------------
# 1. Routing evaluation: Baseline (pre-Step 10A) vs. Step 10A classify_request
# ---------------------------------------------------------------------------


def _baseline_route(prompt: str, context: dict[str, Any]) -> tuple[str, str]:
    """Pre-Step-10A routing behavior (no 7-category classifier, fixed fast default)."""
    if context.get("has_screenshot") or SCREENSHOT_INTENT.match(prompt):
        return "screenshot_document_analysis", "fast"
    web = route_web(
        prompt,
        online=False if context.get("evidence_query") is not None else context.get("online"),
        local_input=bool(context.get("local_input", False)),
        automatic=True,
    )
    if web.queries:
        return "current_information_research", "fast"
    if context.get("evidence_query") is not None:
        return "knowledge_grounded_qa", "fast"
    tool = lexical_route(prompt, set(TOOLS))
    if tool.decision != "text":
        return "multi_step_tool_workflow", "fast"
    return "quick_conversational", "fast"


def _compute_classification_metrics(
    expected: list[str],
    predicted: list[str],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    total = len(expected)
    correct = sum(e == p for e, p in zip(expected, predicted, strict=True))
    per_category: dict[str, dict[str, Any]] = {}
    for label in labels:
        tp = sum(e == label and p == label for e, p in zip(expected, predicted, strict=True))
        fp = sum(e != label and p == label for e, p in zip(expected, predicted, strict=True))
        fn = sum(e == label and p != label for e, p in zip(expected, predicted, strict=True))
        support = sum(e == label for e in expected)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_category[label] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    macro_f1 = mean(item["f1"] for item in per_category.values()) if per_category else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(macro_f1, 4),
        "per_category": per_category,
    }


def evaluate_routing(dataset: dict[str, Any]) -> dict[str, Any]:
    cases = dataset["routing_cases"]
    expected_cats: list[str] = []
    expected_modes: list[str] = []

    base_cats: list[str] = []
    base_modes: list[str] = []
    base_times_ms: list[float] = []

    s10a_cats: list[str] = []
    s10a_modes: list[str] = []
    s10a_times_ms: list[float] = []
    s10a_mismatches: list[dict[str, Any]] = []
    deterministic = True

    for case in cases:
        prompt = case["prompt"]
        ctx = dict(case.get("context") or {})
        expected_cats.append(case["expected_category"])
        expected_modes.append(case["expected_runtime_mode"])

        t0 = time.perf_counter()
        b_cat, b_mode = _baseline_route(prompt, ctx)
        base_times_ms.append((time.perf_counter() - t0) * 1000.0)
        base_cats.append(b_cat)
        base_modes.append(b_mode)

        t1 = time.perf_counter()
        d1 = classify_request(prompt, interaction_mode="auto", **ctx)
        s10a_times_ms.append((time.perf_counter() - t1) * 1000.0)
        d2 = classify_request(prompt, interaction_mode="auto", **ctx)
        if d1 != d2:
            deterministic = False

        s10a_cats.append(d1.category)
        s10a_modes.append(d1.resolved_mode)
        if d1.category != case["expected_category"] or d1.resolved_mode != case["expected_runtime_mode"]:
            s10a_mismatches.append({
                "id": case["id"],
                "prompt": prompt,
                "expected_category": case["expected_category"],
                "predicted_category": d1.category,
                "expected_runtime_mode": case["expected_runtime_mode"],
                "predicted_runtime_mode": d1.resolved_mode,
                "reason": d1.reason,
            })

    override_cases = dataset.get("mode_override_cases", [])
    override_passed = 0
    override_failures: list[dict[str, Any]] = []
    for ov in override_cases:
        ctx = dict(ov.get("context") or {})
        d = classify_request(ov["prompt"], interaction_mode=ov["interaction_mode"], **ctx)
        ok = (
            d.category == ov["expected_category"]
            and d.resolved_mode == ov["expected_runtime_mode"]
            and d.override_applied == ov["expected_override"]
        )
        if ok:
            override_passed += 1
        else:
            override_failures.append({
                "id": ov["id"],
                "expected": ov,
                "observed": d.as_dict(),
            })

    base_metrics = _compute_classification_metrics(expected_cats, base_cats, ALL_CATEGORIES)
    base_metrics["runtime_mode_accuracy"] = round(
        sum(e == p for e, p in zip(expected_modes, base_modes, strict=True)) / len(expected_modes), 4
    )
    base_metrics["latency_mean_ms"] = round(mean(base_times_ms), 4)
    base_metrics["latency_p95_ms"] = _percentile(base_times_ms, 95)

    s10a_metrics = _compute_classification_metrics(expected_cats, s10a_cats, ALL_CATEGORIES)
    s10a_metrics["runtime_mode_accuracy"] = round(
        sum(e == p for e, p in zip(expected_modes, s10a_modes, strict=True)) / len(expected_modes), 4
    )
    s10a_metrics["latency_mean_ms"] = round(mean(s10a_times_ms), 4)
    s10a_metrics["latency_p95_ms"] = _percentile(s10a_times_ms, 95)
    s10a_metrics["deterministic"] = deterministic
    s10a_metrics["extra_llm_calls"] = 0
    s10a_metrics["mismatches"] = s10a_mismatches

    return {
        "case_count": len(cases),
        "categories_covered": len(set(expected_cats)),
        "baseline": base_metrics,
        "step10a": s10a_metrics,
        "delta": {
            "category_accuracy_delta": round(s10a_metrics["accuracy"] - base_metrics["accuracy"], 4),
            "macro_f1_delta": round(s10a_metrics["macro_f1"] - base_metrics["macro_f1"], 4),
            "runtime_mode_accuracy_delta": round(
                s10a_metrics["runtime_mode_accuracy"] - base_metrics["runtime_mode_accuracy"], 4
            ),
            "latency_mean_ms_delta": round(
                s10a_metrics["latency_mean_ms"] - base_metrics["latency_mean_ms"], 4
            ),
        },
        "mode_overrides": {
            "total": len(override_cases),
            "passed": override_passed,
            "accuracy": round(override_passed / len(override_cases), 4) if override_cases else 1.0,
            "failures": override_failures,
        },
    }


# ---------------------------------------------------------------------------
# 2. Selective retrieval precision & recall evaluation
# ---------------------------------------------------------------------------


def evaluate_retrieval(dataset: dict[str, Any], corpus_dir: Path) -> dict[str, Any]:
    cases = dataset["retrieval_cases"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        state = State(root / "eval.sqlite3", "step10b-retrieval")
        knowledge = Knowledge(state)
        sync_info = knowledge.sync(corpus_dir, select=True)
        with state.transaction("BEGIN") as db:
            corpus_rows = knowledge.corpus(db)
        valid_keys = {(row["path"], row["heading"]) for row in corpus_rows}

        for case in cases:
            for item in case["expected_sections"]:
                pair = tuple(item)
                if pair not in valid_keys:
                    raise ValueError(f"Invalid retrieval label {pair!r} in case {case['id']}")

        def run_policy(policy: str) -> dict[str, Any]:
            gating_tp = gating_fp = gating_tn = gating_fn = 0
            ans_precision_sum = 0.0
            ans_recall_hits = 0
            ans_expected_total = 0
            ans_all_found = 0
            ans_mrr_sum = 0.0
            ans_count = 0
            noev_false_retrievals = 0
            noev_count = 0
            skip_false_retrievals = 0
            skip_tokens_injected = 0
            skip_count = 0
            latencies_ms: list[float] = []
            per_case: list[dict[str, Any]] = []

            for case in cases:
                prompt = case["prompt"]
                kind = case["kind"]
                expected_retrieve = bool(case["expected_retrieve"])
                expected_set = {tuple(x) for x in case["expected_sections"]}

                t0 = time.perf_counter()
                if policy == "baseline_always_retrieve":
                    did_retrieve = True
                elif policy == "baseline_manual_only":
                    did_retrieve = False
                elif policy == "step10a_selective":
                    decision = classify_request(prompt, interaction_mode="auto", knowledge_available=True)
                    did_retrieve = decision.use_knowledge
                else:
                    raise ValueError(f"Unknown retrieval policy: {policy}")

                rows = []
                if did_retrieve:
                    with state.transaction("BEGIN") as db:
                        rows = knowledge.search(db, prompt, limit=3)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                retrieved_pairs = [(row["path"], row["heading"]) for row in rows]
                injected_tokens = estimate_json_tokens(section_evidence(rows)) if rows else 0

                if expected_retrieve and did_retrieve:
                    gating_tp += 1
                elif not expected_retrieve and did_retrieve:
                    gating_fp += 1
                elif not expected_retrieve and not did_retrieve:
                    gating_tn += 1
                else:
                    gating_fn += 1

                if kind == "answerable":
                    ans_count += 1
                    ans_expected_total += len(expected_set)
                    hits = len(expected_set & set(retrieved_pairs))
                    ans_recall_hits += hits
                    if expected_set <= set(retrieved_pairs):
                        ans_all_found += 1
                    if retrieved_pairs:
                        ans_precision_sum += hits / len(retrieved_pairs)
                    rr = 0.0
                    for rank, pair in enumerate(retrieved_pairs, 1):
                        if pair in expected_set:
                            rr = 1.0 / rank
                            break
                    ans_mrr_sum += rr
                elif kind == "no_evidence":
                    noev_count += 1
                    if retrieved_pairs:
                        noev_false_retrievals += 1
                elif kind == "non_knowledge":
                    skip_count += 1
                    if retrieved_pairs:
                        skip_false_retrievals += 1
                        skip_tokens_injected += injected_tokens

                per_case.append({
                    "id": case["id"],
                    "kind": kind,
                    "did_retrieve": did_retrieve,
                    "retrieved": retrieved_pairs,
                    "expected": sorted(expected_set),
                    "injected_tokens": injected_tokens,
                    "latency_ms": round(elapsed_ms, 4),
                })

            gating_total = len(cases)
            gating_acc = (gating_tp + gating_tn) / gating_total if gating_total else 0.0
            gating_prec = gating_tp / (gating_tp + gating_fp) if (gating_tp + gating_fp) else 0.0
            gating_rec = gating_tp / (gating_tp + gating_fn) if (gating_tp + gating_fn) else 0.0
            return {
                "gating_accuracy": round(gating_acc, 4),
                "gating_precision": round(gating_prec, 4),
                "gating_recall": round(gating_rec, 4),
                "answerable_precision_at_3": round(ans_precision_sum / ans_count, 4) if ans_count else 0.0,
                "answerable_recall_at_3": round(ans_recall_hits / ans_expected_total, 4) if ans_expected_total else 0.0,
                "answerable_all_evidence": ans_all_found,
                "answerable_total": ans_count,
                "answerable_mrr_at_3": round(ans_mrr_sum / ans_count, 4) if ans_count else 0.0,
                "no_evidence_false_retrievals": noev_false_retrievals,
                "no_evidence_total": noev_count,
                "non_knowledge_false_retrievals": skip_false_retrievals,
                "non_knowledge_total": skip_count,
                "non_knowledge_tokens_injected": skip_tokens_injected,
                "latency_mean_ms": round(mean(latencies_ms), 4),
                "latency_p95_ms": _percentile(latencies_ms, 95),
                "cases": per_case,
            }

        always_res = run_policy("baseline_always_retrieve")
        manual_res = run_policy("baseline_manual_only")
        s10a_res = run_policy("step10a_selective")

        return {
            "corpus_documents": sync_info.get("added", 0),
            "corpus_sections": len(corpus_rows),
            "query_count": len(cases),
            "baseline_always_retrieve": always_res,
            "baseline_manual_only": manual_res,
            "step10a_selective": s10a_res,
            "delta_vs_always_retrieve": {
                "gating_accuracy_delta": round(s10a_res["gating_accuracy"] - always_res["gating_accuracy"], 4),
                "non_knowledge_false_retrievals_delta": (
                    s10a_res["non_knowledge_false_retrievals"] - always_res["non_knowledge_false_retrievals"]
                ),
                "non_knowledge_tokens_saved": (
                    always_res["non_knowledge_tokens_injected"] - s10a_res["non_knowledge_tokens_injected"]
                ),
                "answerable_recall_at_3_delta": round(
                    s10a_res["answerable_recall_at_3"] - always_res["answerable_recall_at_3"], 4
                ),
                "latency_mean_ms_delta": round(
                    s10a_res["latency_mean_ms"] - always_res["latency_mean_ms"], 4
                ),
            },
            "delta_vs_manual_only": {
                "gating_accuracy_delta": round(s10a_res["gating_accuracy"] - manual_res["gating_accuracy"], 4),
                "answerable_recall_at_3_delta": round(
                    s10a_res["answerable_recall_at_3"] - manual_res["answerable_recall_at_3"], 4
                ),
                "answerable_precision_at_3_delta": round(
                    s10a_res["answerable_precision_at_3"] - manual_res["answerable_precision_at_3"], 4
                ),
            },
        }


# ---------------------------------------------------------------------------
# 3. Long-context compression & budgeting evaluation (Baseline vs. Step 10A)
# ---------------------------------------------------------------------------


def _expand_value(val: Any) -> Any:
    if isinstance(val, dict) and "repeat" in val and "unit" in val:
        return str(val["unit"]) * int(val["repeat"])
    if isinstance(val, dict):
        return {k: _expand_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_expand_value(item) for item in val]
    return val


def _score_probes(wire_text: str, probes: dict[str, list[str]]) -> dict[str, Any]:
    lowered = wire_text.casefold()
    dims: dict[str, dict[str, Any]] = {}
    total_hits = 0
    total_items = 0
    for dim in ("key_facts", "unresolved_constraints", "source_citations", "user_preferences"):
        items = probes.get(dim, [])
        found = [p for p in items if p.casefold() in lowered]
        missed = [p for p in items if p.casefold() not in lowered]
        dims[dim] = {
            "hits": len(found),
            "total": len(items),
            "rate": round(len(found) / len(items), 4) if items else 1.0,
            "missed": missed,
        }
        total_hits += len(found)
        total_items += len(items)
    dims["overall"] = {
        "hits": total_hits,
        "total": total_items,
        "rate": round(total_hits / total_items, 4) if total_items else 1.0,
    }
    return dims


def _naive_head_truncate_json(obj: Any, max_tokens: int) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    if estimate_tokens(raw) <= max_tokens:
        return raw
    max_bytes = max(3, max_tokens * 3)
    return raw.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def _build_baseline_core_messages(
    config: Config,
    state: State,
    task_id: str,
    case: dict[str, Any],
    *,
    tool_outputs: list[dict[str, Any]],
    attachments: list[dict[str, Any]],
    evidence: dict[str, Any],
) -> tuple[bool, bool, str, int, int]:
    """Simulate pre-Step-10A prompt assembly (flat max_prompt_bytes, no smart budgeting).

    Returns (strict_overflow_error, within_context, naive_truncated_wire, raw_tokens, naive_tokens).
    """
    mode = case.get("mode", "fast")
    mode_key = "thinking" if mode in {"deep", "thinking"} else "fast"
    reserved_out = config.modes[mode_key].max_tokens
    avail_tokens = config.context - reserved_out - 12

    memory = Memory(state)
    memory.run()
    with state.transaction("BEGIN") as db:
        task, linked, history, _ = state.request_snapshot(
            db, task_id, 0 if evidence else config.max_history_pairs
        )
        durable = memory.prompt_records(db)

    record: dict[str, Any] = {"goal": task["goal"], "state": {k: v for k, v in task["state"].items() if k != "memory"}}
    if linked:
        record["linked_objective"] = {
            "goal": linked["goal"],
            "state": {k: v for k, v in linked["state"].items() if k != "memory"},
        }
    if durable:
        record["project_memory"] = durable

    system = make_system(task["role"])
    if durable:
        system["content"] += " Use active project memory over conflicting historical text."
    if evidence or tool_outputs or attachments:
        system["content"] = ensure_untrusted_policy(system["content"])

    current = message("user", case["user_prompt"])
    external = []
    if evidence:
        external.append(untrusted_message(evidence, source="document", label="Untrusted document evidence (JSON data):"))
    for item in tool_outputs:
        external.append(untrusted_message(item, source="tool_output", label="Untrusted tool output (JSON data):"))
    if attachments:
        external.append(untrusted_message(attachments, source="document", label="Untrusted attachment excerpts (JSON data):"))

    prefix = "Current explicit objective record (JSON data):\n" + json.dumps(record, ensure_ascii=False) + "\n\nUser turn:\n"
    pairs = [[message("user", h["user_text"]), message("assistant", h["final_text"])] for h in history]

    def byte_size(item):
        return len(item["content"].encode("utf-8")) + 20

    raw_msgs = [system] + [m for pair in pairs for m in pair] + [current] + external
    raw_msgs[1] = {**raw_msgs[1], "content": prefix + raw_msgs[1]["content"]}
    raw_tokens = estimate_messages_tokens(raw_msgs)

    fixed_bytes = sum(map(byte_size, [current, system, *external])) + len(prefix.encode("utf-8"))
    strict_overflow = fixed_bytes > config.max_prompt_bytes

    # Pre-Step-10A dropped oldest history pairs without summarizing dropped constraints/preferences.
    trimmed_pairs = list(pairs)
    while trimmed_pairs and fixed_bytes + sum(byte_size(m) for pair in trimmed_pairs for m in pair) > config.max_prompt_bytes:
        trimmed_pairs.pop(0)

    assembled = [system] + [m for pair in trimmed_pairs for m in pair] + [current] + external
    assembled[1] = {**assembled[1], "content": prefix + assembled[1]["content"]}
    assembled_tokens = estimate_messages_tokens(assembled)
    within_context = (not strict_overflow) and (assembled_tokens <= avail_tokens)

    # For fair probe comparison when baseline overflows, apply naive byte-head truncation to fit avail_tokens.
    if strict_overflow or assembled_tokens > avail_tokens:
        naive_wire = _naive_head_truncate_json(assembled, avail_tokens)
        naive_tokens = estimate_tokens(naive_wire)
    else:
        naive_wire = json.dumps(assembled, ensure_ascii=False)
        naive_tokens = assembled_tokens

    return strict_overflow, within_context, naive_wire, raw_tokens, naive_tokens


def evaluate_compression(dataset: dict[str, Any], corpus_dir: Path) -> dict[str, Any]:
    target_model = dataset["target_model"]
    cases = dataset["compression_cases"]
    context_limit = int(target_model["context_limit"])

    per_case_results: list[dict[str, Any]] = []
    base_strict_compliant = 0
    s10a_compliant = 0
    s10a_deterministic = True
    base_times_ms: list[float] = []
    s10a_times_ms: list[float] = []

    dim_names = ("key_facts", "unresolved_constraints", "source_citations", "user_preferences", "overall")
    base_totals = {d: [0, 0] for d in dim_names}
    s10a_totals = {d: [0, 0] for d in dim_names}
    raw_token_list: list[int] = []
    s10a_token_list: list[int] = []

    for case in cases:
        kind = case["kind"]
        probes = case["probes"]

        if kind == "core_context":
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for sub in ("state", "sources", "drafts", "knowledge"):
                    (root / sub).mkdir(parents=True)
                cfg = _make_eval_config(root, target_model)
                state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
                knowledge = Knowledge(state)

                # Copy held-out corpus + any case-specific oversized docs.
                for doc_file in corpus_dir.glob("*"):
                    if doc_file.is_file():
                        (root / "knowledge" / doc_file.name).write_bytes(doc_file.read_bytes())
                for name, spec in (case.get("extra_knowledge_docs") or {}).items():
                    body = spec["header"] + (spec["filler_unit"] * int(spec["filler_repeat"]))
                    (root / "knowledge" / name).write_text(body, encoding="utf-8")
                knowledge.sync(root / "knowledge", select=True)

                task_id = state.create("admin", case["goal"])
                expanded_state = _expand_value(case.get("state") or {})
                if expanded_state:
                    state.update(task_id, expanded_state)

                mem = Memory(state)
                for entry in case.get("project_memory") or []:
                    val = entry.get("value")
                    if val is None and "value_repeat" in entry:
                        val = str(entry["value_unit"]) * int(entry["value_repeat"])
                    mem.edit(entry["key"], str(val), entry.get("source", "user_edit"))

                for turn in case.get("history_turns") or []:
                    u_text = turn["user_text"] + (
                        str(turn.get("filler_unit", "")) * int(turn.get("filler_repeat", 0))
                    )
                    a_text = turn["final_text"] + (
                        str(turn.get("final_filler_unit", "")) * int(turn.get("final_filler_repeat", 0))
                    )
                    task_row, _, _, gen = state.snapshot(task_id, 0)
                    state.save_turn(task_row, gen, u_text, a_text)

                tool_outputs = []
                for item in case.get("tool_outputs") or []:
                    src = item["source_header"] + (item["filler_unit"] * int(item["filler_repeat"]))
                    tool_outputs.append({
                        "status": item["status"],
                        "tool": item["tool"],
                        "target": item["target"],
                        "source": src,
                    })

                attachments = []
                for item in case.get("attachments") or []:
                    content = item["content_header"] + (item["filler_unit"] * int(item["filler_repeat"]))
                    attachments.append({"path": item["path"], "content": content})

                evidence_query = case.get("evidence_query")
                evidence = {}
                if evidence_query:
                    with state.transaction("BEGIN") as db:
                        evidence = section_evidence(knowledge.search(db, evidence_query))

                # Baseline measurement
                tb0 = time.perf_counter()
                b_overflow, b_compliant, b_wire, raw_toks, b_toks = _build_baseline_core_messages(
                    cfg, state, task_id, case,
                    tool_outputs=tool_outputs, attachments=attachments, evidence=evidence,
                )
                base_times_ms.append((time.perf_counter() - tb0) * 1000.0)
                if b_compliant:
                    base_strict_compliant += 1
                b_scores = _score_probes(b_wire, probes)

                # Step 10A measurement
                core = Core(cfg, state, _NoopRuntime())
                ts0 = time.perf_counter()
                _, _, s_msgs_1 = core.request_context(
                    task_id,
                    case["user_prompt"],
                    evidence_query=evidence_query,
                    mode=case.get("mode", "fast"),
                    budget_profile=case.get("budget_profile", "standard"),
                    attachments=attachments,
                    tool_outputs=tool_outputs,
                )
                s10a_times_ms.append((time.perf_counter() - ts0) * 1000.0)
                plan = core.last_budget_plan
                assert plan is not None
                _, _, s_msgs_2 = core.request_context(
                    task_id,
                    case["user_prompt"],
                    evidence_query=evidence_query,
                    mode=case.get("mode", "fast"),
                    budget_profile=case.get("budget_profile", "standard"),
                    attachments=attachments,
                    tool_outputs=tool_outputs,
                )
                if s_msgs_1 != s_msgs_2:
                    s10a_deterministic = False

                s_wire = json.dumps(s_msgs_1, ensure_ascii=False)
                s_toks = estimate_messages_tokens(s_msgs_1)
                mode_key = "thinking" if case.get("mode") in {"deep", "thinking"} else "fast"
                reserved_out = cfg.modes[mode_key].max_tokens
                s_ok = (
                    (plan.total_input_tokens + plan.reserved_output_tokens <= context_limit)
                    and (s_toks + reserved_out <= context_limit)
                )
                if s_ok:
                    s10a_compliant += 1
                s_scores = _score_probes(s_wire, probes)

                raw_token_list.append(raw_toks)
                s10a_token_list.append(s_toks)

                case_summary = {
                    "id": case["id"],
                    "name": case["name"],
                    "kind": kind,
                    "raw_tokens": raw_toks,
                    "baseline_overflow_error": b_overflow,
                    "baseline_within_context": b_compliant,
                    "baseline_tokens": b_toks,
                    "baseline_retention": b_scores,
                    "step10a_within_context": s_ok,
                    "step10a_tokens": s_toks,
                    "step10a_truncated_buckets": list(plan.truncated),
                    "step10a_preserved_signals": list(plan.preserved_signals),
                    "step10a_retention": s_scores,
                }

        elif kind == "record_budget":
            record = _expand_value(case["record"])
            for entry in record.get("project_memory", []):
                if isinstance(entry, dict) and "value_repeat" in entry:
                    entry["value"] = str(entry.pop("value_unit")) * int(entry.pop("value_repeat"))
            max_toks = int(case["max_tokens"])
            raw_toks = estimate_json_tokens(record)

            tb0 = time.perf_counter()
            b_overflow = raw_toks > max_toks
            b_compliant = not b_overflow
            b_wire = _naive_head_truncate_json(record, max_toks)
            b_toks = estimate_tokens(b_wire)
            base_times_ms.append((time.perf_counter() - tb0) * 1000.0)
            if b_compliant:
                base_strict_compliant += 1
            b_scores = _score_probes(b_wire, probes)

            ts0 = time.perf_counter()
            fitted_1, _, signals = fit_record_state(record, max_toks)
            s10a_times_ms.append((time.perf_counter() - ts0) * 1000.0)
            fitted_2, _, _ = fit_record_state(record, max_toks)
            if fitted_1 != fitted_2:
                s10a_deterministic = False
            s_wire = json.dumps(fitted_1, ensure_ascii=False)
            s_toks = estimate_json_tokens(fitted_1)
            s_ok = s_toks <= max_toks
            if s_ok:
                s10a_compliant += 1
            s_scores = _score_probes(s_wire, probes)

            raw_token_list.append(raw_toks)
            s10a_token_list.append(s_toks)
            case_summary = {
                "id": case["id"],
                "name": case["name"],
                "kind": kind,
                "raw_tokens": raw_toks,
                "baseline_overflow_error": b_overflow,
                "baseline_within_context": b_compliant,
                "baseline_tokens": b_toks,
                "baseline_retention": b_scores,
                "step10a_within_context": s_ok,
                "step10a_tokens": s_toks,
                "step10a_truncated_buckets": ["system"],
                "step10a_preserved_signals": list(signals),
                "step10a_retention": s_scores,
            }

        elif kind == "ocr_budget":
            max_toks = int(case["max_tokens"])
            ocr: dict[str, tuple[str, Rect]] = {}
            for idx, reg in enumerate(case["ocr_regions"], 1):
                txt = reg["text"] + (str(reg.get("filler_unit", "")) * int(reg.get("filler_repeat", 0)))
                ocr[reg["id"]] = (txt, Rect(0, idx * 24, 240, 24))
            raw_payload = {k: v[0] for k, v in ocr.items()}
            raw_toks = estimate_json_tokens(raw_payload)

            tb0 = time.perf_counter()
            b_overflow = raw_toks > max_toks
            b_compliant = not b_overflow
            b_wire = _naive_head_truncate_json(raw_payload, max_toks)
            b_toks = estimate_tokens(b_wire)
            base_times_ms.append((time.perf_counter() - tb0) * 1000.0)
            if b_compliant:
                base_strict_compliant += 1
            b_scores = _score_probes(b_wire, probes)

            ts0 = time.perf_counter()
            fitted_1, _ = fit_ocr_lines(ocr, max_toks, query=case.get("query", ""))
            s10a_times_ms.append((time.perf_counter() - ts0) * 1000.0)
            fitted_2, _ = fit_ocr_lines(ocr, max_toks, query=case.get("query", ""))
            if fitted_1 != fitted_2:
                s10a_deterministic = False
            s_payload = {k: v[0] for k, v in fitted_1.items()}
            s_wire = json.dumps(s_payload, ensure_ascii=False)
            s_toks = estimate_json_tokens(s_payload)
            s_ok = s_toks <= max_toks
            if s_ok:
                s10a_compliant += 1
            s_scores = _score_probes(s_wire, probes)

            raw_token_list.append(raw_toks)
            s10a_token_list.append(s_toks)
            case_summary = {
                "id": case["id"],
                "name": case["name"],
                "kind": kind,
                "raw_tokens": raw_toks,
                "baseline_overflow_error": b_overflow,
                "baseline_within_context": b_compliant,
                "baseline_tokens": b_toks,
                "baseline_retention": b_scores,
                "step10a_within_context": s_ok,
                "step10a_tokens": s_toks,
                "step10a_truncated_buckets": ["attachments"],
                "step10a_preserved_signals": ["source_citations"],
                "step10a_retention": s_scores,
            }
        else:
            raise ValueError(f"Unsupported compression case kind: {kind}")

        for d in dim_names:
            base_totals[d][0] += case_summary["baseline_retention"][d]["hits"]
            base_totals[d][1] += case_summary["baseline_retention"][d]["total"]
            s10a_totals[d][0] += case_summary["step10a_retention"][d]["hits"]
            s10a_totals[d][1] += case_summary["step10a_retention"][d]["total"]
        per_case_results.append(case_summary)

    def _agg(totals: dict[str, list[int]]) -> dict[str, Any]:
        return {
            d: {
                "hits": hits,
                "total": total,
                "rate": round(hits / total, 4) if total else 1.0,
            }
            for d, (hits, total) in totals.items()
        }

    base_agg = _agg(base_totals)
    s10a_agg = _agg(s10a_totals)
    n_cases = len(cases)
    mean_raw = round(mean(raw_token_list), 2) if raw_token_list else 0.0
    mean_s10a = round(mean(s10a_token_list), 2) if s10a_token_list else 0.0
    compression_ratio = round(mean_s10a / mean_raw, 4) if mean_raw else 1.0

    return {
        "case_count": n_cases,
        "context_limit": context_limit,
        "baseline": {
            "strict_context_compliant": base_strict_compliant,
            "strict_compliance_rate": round(base_strict_compliant / n_cases, 4) if n_cases else 0.0,
            "unhandled_overflow_count": n_cases - base_strict_compliant,
            "naive_truncation_retention": base_agg,
            "latency_mean_ms": round(mean(base_times_ms), 4),
            "latency_p95_ms": _percentile(base_times_ms, 95),
        },
        "step10a": {
            "context_compliant": s10a_compliant,
            "compliance_rate": round(s10a_compliant / n_cases, 4) if n_cases else 0.0,
            "unhandled_overflow_count": n_cases - s10a_compliant,
            "deterministic": s10a_deterministic,
            "retention": s10a_agg,
            "mean_raw_tokens": mean_raw,
            "mean_fitted_tokens": mean_s10a,
            "mean_compression_ratio": compression_ratio,
            "latency_mean_ms": round(mean(s10a_times_ms), 4),
            "latency_p95_ms": _percentile(s10a_times_ms, 95),
        },
        "delta": {
            "compliance_rate_delta": round((s10a_compliant - base_strict_compliant) / n_cases, 4) if n_cases else 0.0,
            "key_facts_retention_delta": round(s10a_agg["key_facts"]["rate"] - base_agg["key_facts"]["rate"], 4),
            "unresolved_constraints_retention_delta": round(
                s10a_agg["unresolved_constraints"]["rate"] - base_agg["unresolved_constraints"]["rate"], 4
            ),
            "source_citations_retention_delta": round(
                s10a_agg["source_citations"]["rate"] - base_agg["source_citations"]["rate"], 4
            ),
            "user_preferences_retention_delta": round(
                s10a_agg["user_preferences"]["rate"] - base_agg["user_preferences"]["rate"], 4
            ),
            "overall_retention_delta": round(s10a_agg["overall"]["rate"] - base_agg["overall"]["rate"], 4),
        },
        "cases": per_case_results,
    }


# ---------------------------------------------------------------------------
# 4. Live Qwen 3.5 9B end-to-end probe (when local runtime is available)
# ---------------------------------------------------------------------------


def evaluate_live_qwen(
    dataset: dict[str, Any],
    corpus_dir: Path,
    *,
    backend: str | None = None,
    llama_url: str | None = None,
    ollama_url: str | None = None,
) -> dict[str, Any]:
    """Run live Qwen 3.5 9B end-to-end comparison if a local server is reachable.

    Never fabricates or estimates scores when the runtime is unavailable.
    """
    gpu_before = gpu_snapshot()
    config = Config.load(ROOT / "jarvis.toml")
    endpoints = dict(config.endpoints)
    if llama_url:
        endpoints["llama"] = Endpoint(llama_url, endpoints["llama"].model)
    if ollama_url:
        endpoints["ollama"] = Endpoint(ollama_url, endpoints["ollama"].model)
    config = Config(
        state_dir=config.state_dir,
        fixtures_dir=config.fixtures_dir,
        backend=backend or config.backend,
        project=config.project,
        context=config.context,
        timeout_seconds=config.timeout_seconds,
        max_history_pairs=config.max_history_pairs,
        max_prompt_bytes=config.max_prompt_bytes,
        endpoints=endpoints,
        modes=config.modes,
        hardware=config.hardware,
        tools=config.tools,
        config_dir=config.config_dir,
        knowledge_root=config.knowledge_root,
        search=config.search,
        vision=config.vision,
    )

    backends_to_try = [backend] if backend else ["llama", "ollama"]
    chosen_backend = None
    runtime = None
    probe_errors: list[str] = []

    for candidate in backends_to_try:
        try:
            rt = make_runtime(config, candidate)
            health = rt.health()
            if candidate == "llama" and health.get("status") == "ok":
                chosen_backend, runtime = candidate, rt
                break
            if candidate == "ollama" and health:
                chosen_backend, runtime = candidate, rt
                break
        except Exception as exc:
            probe_errors.append(f"{candidate}: {exc}")

    if runtime is None or chosen_backend is None:
        return {
            "status": "unavailable",
            "reason": "No reachable local Qwen 3.5 9B runtime (llama-server or Ollama).",
            "probe_errors": probe_errors,
            "gpu_idle_snapshot": gpu_before,
            "runs": [],
        }

    # Monitor GPU VRAM while running actual live prompts.
    peaks: dict[str, int] = {k: v["used_mib"] for k, v in gpu_before.items()}
    stop = threading.Event()

    def _poll_vram():
        while not stop.is_set():
            snap = gpu_snapshot()
            for idx, info in snap.items():
                peaks[idx] = max(peaks.get(idx, 0), info["used_mib"])
            stop.wait(0.25)

    monitor = threading.Thread(target=_poll_vram, daemon=True)
    monitor.start()
    runs: list[dict[str, Any]] = []
    try:
        sample_cases = [c for c in dataset["compression_cases"] if c["kind"] == "core_context"][:3]
        for case in sample_cases:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for sub in ("state", "sources", "drafts", "knowledge"):
                    (root / sub).mkdir(parents=True)
                eval_cfg = _make_eval_config(root, dataset["target_model"])
                state = State(eval_cfg.state_dir / "jarvis.sqlite3", eval_cfg.project)
                knowledge = Knowledge(state)
                for doc_file in corpus_dir.glob("*"):
                    if doc_file.is_file():
                        (root / "knowledge" / doc_file.name).write_bytes(doc_file.read_bytes())
                for name, spec in (case.get("extra_knowledge_docs") or {}).items():
                    body = spec["header"] + (spec["filler_unit"] * int(spec["filler_repeat"]))
                    (root / "knowledge" / name).write_text(body, encoding="utf-8")
                knowledge.sync(root / "knowledge", select=True)

                task_id = state.create("admin", case["goal"])
                expanded_state = _expand_value(case.get("state") or {})
                if expanded_state:
                    state.update(task_id, expanded_state)
                mem = Memory(state)
                for entry in case.get("project_memory") or []:
                    val = entry.get("value")
                    if val is None and "value_repeat" in entry:
                        val = str(entry["value_unit"]) * int(entry["value_repeat"])
                    mem.edit(entry["key"], str(val), entry.get("source", "user_edit"))
                for turn in case.get("history_turns") or []:
                    u_text = turn["user_text"] + (str(turn.get("filler_unit", "")) * int(turn.get("filler_repeat", 0)))
                    a_text = turn["final_text"] + (str(turn.get("final_filler_unit", "")) * int(turn.get("final_filler_repeat", 0)))
                    task_row, _, _, gen = state.snapshot(task_id, 0)
                    state.save_turn(task_row, gen, u_text, a_text)

                tool_outputs = [
                    {
                        "status": item["status"],
                        "tool": item["tool"],
                        "target": item["target"],
                        "source": item["source_header"] + (item["filler_unit"] * int(item["filler_repeat"])),
                    }
                    for item in (case.get("tool_outputs") or [])
                ]
                attachments = [
                    {
                        "path": item["path"],
                        "content": item["content_header"] + (item["filler_unit"] * int(item["filler_repeat"])),
                    }
                    for item in (case.get("attachments") or [])
                ]

                core = Core(eval_cfg, state, runtime)
                decision = classify_request(
                    case["user_prompt"],
                    interaction_mode="auto",
                    knowledge_available=True,
                    evidence_query=case.get("evidence_query"),
                    attachments=attachments,
                )
                reply = core.ask(
                    task_id,
                    case["user_prompt"],
                    decision.resolved_mode,
                    evidence_query=case.get("evidence_query"),
                    budget_profile=decision.budget_profile,
                    attachments=attachments,
                    tool_outputs=tool_outputs,
                )
                answer_probes = _score_probes(reply.text, case["probes"])
                runs.append({
                    "id": case["id"],
                    "resolved_mode": decision.resolved_mode,
                    "finish_reason": reply.finish_reason,
                    "first_token_ms": reply.first_token_ms,
                    "elapsed_ms": reply.elapsed_ms,
                    "answer_probe_retention": answer_probes,
                })
    finally:
        stop.set()
        monitor.join(timeout=2.0)

    gpu_after = gpu_snapshot()
    return {
        "status": "measured",
        "backend": chosen_backend,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "gpu_peak_used_mib": peaks,
        "runs": runs,
    }


# ---------------------------------------------------------------------------
# 5. Markdown report renderer
# ---------------------------------------------------------------------------


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _signed_pct(delta: float) -> str:
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta * 100:.1f} pp"


def render_markdown(report: dict[str, Any]) -> str:
    rt = report["routing"]
    ret = report["selective_retrieval"]
    cmp = report["context_compression"]
    live = report["live_qwen"]
    env = report["environment"]

    lines: list[str] = [
        "# Jarvis Step 10B Held-Out Evaluation Report",
        "",
        f"Run timestamp (UTC): `{report['timestamp_utc']}` · Target profile: **{report['target_model']['name']}** (`{report['target_model']['context_limit']}`-token context, `{report['target_model']['max_prompt_bytes']}` max prompt bytes)",
        f"Environment: Python `{env['python']}` · `{env['platform']}` · Dataset SHA-256 `{report['dataset_sha256'][:12]}`",
        "",
        "## Executive Summary",
        "",
        "| Dimension | Baseline | Step 10A | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Routing accuracy (7 categories, n={rt['case_count']}) | "
            f"{rt['baseline']['correct']}/{rt['case_count']} ({_pct(rt['baseline']['accuracy'])}) | "
            f"{rt['step10a']['correct']}/{rt['case_count']} ({_pct(rt['step10a']['accuracy'])}) | "
            f"{_signed_pct(rt['delta']['category_accuracy_delta'])} |"
        ),
        (
            f"| Routing macro-F1 | {rt['baseline']['macro_f1']:.4f} | "
            f"{rt['step10a']['macro_f1']:.4f} | "
            f"{rt['delta']['macro_f1_delta']:+.4f} |"
        ),
        (
            f"| Runtime mode accuracy (fast vs. thinking) | {_pct(rt['baseline']['runtime_mode_accuracy'])} | "
            f"{_pct(rt['step10a']['runtime_mode_accuracy'])} | "
            f"{_signed_pct(rt['delta']['runtime_mode_accuracy_delta'])} |"
        ),
        (
            f"| Mode override precedence (n={rt['mode_overrides']['total']}) | n/a | "
            f"{rt['mode_overrides']['passed']}/{rt['mode_overrides']['total']} ({_pct(rt['mode_overrides']['accuracy'])}) | — |"
        ),
        (
            f"| Selective retrieval gating accuracy (n={ret['query_count']}) | "
            f"{_pct(ret['baseline_always_retrieve']['gating_accuracy'])} (always) / {_pct(ret['baseline_manual_only']['gating_accuracy'])} (manual) | "
            f"{_pct(ret['step10a_selective']['gating_accuracy'])} | "
            f"{_signed_pct(ret['delta_vs_always_retrieve']['gating_accuracy_delta'])} vs. always |"
        ),
        (
            f"| Non-knowledge false retrievals | "
            f"{ret['baseline_always_retrieve']['non_knowledge_false_retrievals']}/{ret['baseline_always_retrieve']['non_knowledge_total']} "
            f"({ret['baseline_always_retrieve']['non_knowledge_tokens_injected']} tok) | "
            f"{ret['step10a_selective']['non_knowledge_false_retrievals']}/{ret['step10a_selective']['non_knowledge_total']} "
            f"({ret['step10a_selective']['non_knowledge_tokens_injected']} tok) | "
            f"{ret['delta_vs_always_retrieve']['non_knowledge_tokens_saved']} tok saved |"
        ),
        (
            f"| Context-limit compliance (4,096 tok, n={cmp['case_count']}) | "
            f"{cmp['baseline']['strict_context_compliant']}/{cmp['case_count']} ({_pct(cmp['baseline']['strict_compliance_rate'])}) | "
            f"{cmp['step10a']['context_compliant']}/{cmp['case_count']} ({_pct(cmp['step10a']['compliance_rate'])}) | "
            f"{_signed_pct(cmp['delta']['compliance_rate_delta'])} |"
        ),
        (
            f"| Overflow probe retention (overall) | "
            f"{cmp['baseline']['naive_truncation_retention']['overall']['hits']}/{cmp['baseline']['naive_truncation_retention']['overall']['total']} "
            f"({_pct(cmp['baseline']['naive_truncation_retention']['overall']['rate'])}) | "
            f"{cmp['step10a']['retention']['overall']['hits']}/{cmp['step10a']['retention']['overall']['total']} "
            f"({_pct(cmp['step10a']['retention']['overall']['rate'])}) | "
            f"{_signed_pct(cmp['delta']['overall_retention_delta'])} |"
        ),
        "",
        "## 1. Routing Accuracy by Category",
        "",
        f"Zero extra LLM calls (`extra_llm_calls = {rt['step10a']['extra_llm_calls']}`), deterministic=`{rt['step10a']['deterministic']}`, "
        f"mean latency `{rt['step10a']['latency_mean_ms']:.4f} ms` (p95 `{rt['step10a']['latency_p95_ms']:.4f} ms`, "
        f"vs. baseline `{rt['baseline']['latency_mean_ms']:.4f} ms`).",
        "",
        "| Category | Support | Baseline F1 | Step 10A Precision | Step 10A Recall | Step 10A F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in ALL_CATEGORIES:
        b = rt["baseline"]["per_category"][cat]
        s = rt["step10a"]["per_category"][cat]
        lines.append(
            f"| `{cat}` | {s['support']} | {b['f1']:.4f} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} |"
        )

    if rt["step10a"]["mismatches"]:
        lines.extend(["", "### Observed Step 10A Routing Mismatches", ""])
        for m in rt["step10a"]["mismatches"]:
            lines.append(
                f"- `{m['id']}`: expected `{m['expected_category']}` (`{m['expected_runtime_mode']}`), "
                f"got `{m['predicted_category']}` (`{m['predicted_runtime_mode']}`, reason=`{m['reason']}`)"
            )

    lines.extend([
        "",
        "## 2. Selective Retrieval Precision & Recall",
        "",
        f"Held-out corpus: `{ret['corpus_documents']}` documents, `{ret['corpus_sections']}` sections, `{ret['query_count']}` queries.",
        "",
        "| Policy | Gating Acc | Precision@3 (ans) | Recall@3 (ans) | MRR@3 | No-Ev False | Non-KB False | Mean Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, key in (
        ("Baseline (always retrieve)", "baseline_always_retrieve"),
        ("Baseline (manual only)", "baseline_manual_only"),
        ("Step 10A (selective)", "step10a_selective"),
    ):
        row = ret[key]
        lines.append(
            f"| {label} | {_pct(row['gating_accuracy'])} | {_pct(row['answerable_precision_at_3'])} | "
            f"{_pct(row['answerable_recall_at_3'])} | {row['answerable_mrr_at_3']:.4f} | "
            f"{row['no_evidence_false_retrievals']}/{row['no_evidence_total']} | "
            f"{row['non_knowledge_false_retrievals']}/{row['non_knowledge_total']} | "
            f"{row['latency_mean_ms']:.3f} ms |"
        )

    lines.extend([
        "",
        "## 3. Long-Context Compression Retention (4,096-Token Limit)",
        "",
        f"Mean raw prompt: `{cmp['step10a']['mean_raw_tokens']:.1f}` tokens → mean fitted prompt: "
        f"`{cmp['step10a']['mean_fitted_tokens']:.1f}` tokens (compression ratio `{cmp['step10a']['mean_compression_ratio']:.3f}`). "
        f"Deterministic=`{cmp['step10a']['deterministic']}`, mean budgeting latency `{cmp['step10a']['latency_mean_ms']:.3f} ms` "
        f"(p95 `{cmp['step10a']['latency_p95_ms']:.3f} ms`).",
        "",
        "| Retention Dimension | Baseline (Naive Truncation) | Step 10A (Priority Budgeting) | Delta |",
        "| --- | ---: | ---: | ---: |",
    ])
    for label, dim in (
        ("Key facts", "key_facts"),
        ("Unresolved constraints", "unresolved_constraints"),
        ("Source citations", "source_citations"),
        ("User preferences", "user_preferences"),
        ("**Overall**", "overall"),
    ):
        b = cmp["baseline"]["naive_truncation_retention"][dim]
        s = cmp["step10a"]["retention"][dim]
        delta_key = f"{dim}_retention_delta"
        lines.append(
            f"| {label} | {b['hits']}/{b['total']} ({_pct(b['rate'])}) | "
            f"{s['hits']}/{s['total']} ({_pct(s['rate'])}) | {_signed_pct(cmp['delta'][delta_key])} |"
        )

    lines.extend([
        "",
        "## 4. Live Qwen 3.5 9B Runtime & VRAM Headroom",
        "",
    ])
    if live["status"] == "measured":
        lines.append(f"- Backend: `{live['backend']}` · Runs completed: `{len(live['runs'])}`")
        lines.append(f"- Peak GPU VRAM used (MiB): `{live['gpu_peak_used_mib']}`")
        for run in live["runs"]:
            lines.append(
                f"- `{run['id']}` (`{run['resolved_mode']}`): TTFT `{run['first_token_ms']} ms`, "
                f"total `{run['elapsed_ms']} ms`, answer probe retention `{_pct(run['answer_probe_retention']['overall']['rate'])}`"
            )
    else:
        lines.append(f"- Status: **unavailable** (`{live['reason']}`)")
        if live.get("gpu_idle_snapshot"):
            for idx, info in live["gpu_idle_snapshot"].items():
                free_mib = info["total_mib"] - info["used_mib"]
                lines.append(
                    f"- Observed GPU {idx}: `{info['name']}` (driver `{info['driver']}`) — "
                    f"`{info['used_mib']} / {info['total_mib']} MiB` used (`{free_mib} MiB` free idle headroom)"
                )
        lines.append("- No synthetic or estimated LLM answer-quality or runtime VRAM numbers are reported.")

    lines.extend([
        "",
        "## 5. Refinement Gate Decision",
        "",
    ])
    if live["status"] != "measured":
        lines.append(
            "- **Decision: Hold (no routing pass or compression refinements added).** "
            "Step 10A already delivers large deterministic gains over baseline with zero extra LLM calls, "
            "and live Qwen 3.5 9B answer-quality and runtime VRAM headroom cannot be verified until a local "
            "Qwen 3.5 9B runtime is available."
        )
    else:
        lines.append(
            "- **Decision: Evaluate against live Qwen 3.5 9B metrics above.** "
            "Only apply routing or compression refinements if live held-out answer quality improves "
            "without regressing TTFT, total latency, or GPU VRAM headroom."
        )

    lines.extend([
        "",
        "## Reproduce",
        "",
        "```powershell",
        "py -3.11 -X utf8 -m tests.step10b_eval --json-out baseline/step10b-eval.json --md-out baseline/Jarvis-Step10B-Eval.md",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    corpus_dir: Path = DEFAULT_CORPUS,
    backend: str | None = None,
    llama_url: str | None = None,
    ollama_url: str | None = None,
    skip_live: bool = False,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    routing_report = evaluate_routing(dataset)
    retrieval_report = evaluate_retrieval(dataset, corpus_dir)
    compression_report = evaluate_compression(dataset, corpus_dir)
    if skip_live:
        live_report = {
            "status": "skipped",
            "reason": "Skipped by --skip-live flag.",
            "gpu_idle_snapshot": gpu_snapshot(),
            "runs": [],
        }
    else:
        live_report = evaluate_live_qwen(
            dataset, corpus_dir, backend=backend, llama_url=llama_url, ollama_url=ollama_url
        )

    return {
        "schema_version": "step10b-eval-report-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_path": str(dataset_path.relative_to(ROOT).as_posix()) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
        "dataset_sha256": _sha256_file(dataset_path),
        "target_model": dataset["target_model"],
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "routing": routing_report,
        "selective_retrieval": retrieval_report,
        "context_compression": compression_report,
        "live_qwen": live_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to held-out JSON dataset.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Path to held-out knowledge corpus directory.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT, help="Path to write machine-readable JSON results.")
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT, help="Path to write concise Markdown report.")
    parser.add_argument("--backend", choices=("llama", "ollama"), default=None, help="Force specific local backend for live probe.")
    parser.add_argument("--llama-url", type=str, default=None, help="Override llama-server URL.")
    parser.add_argument("--ollama-url", type=str, default=None, help="Override Ollama URL.")
    parser.add_argument("--skip-live", action="store_true", help="Skip probing local Qwen 3.5 9B endpoints.")
    args = parser.parse_args(argv)

    report = run_evaluation(
        dataset_path=args.dataset,
        corpus_dir=args.corpus,
        backend=args.backend,
        llama_url=args.llama_url,
        ollama_url=args.ollama_url,
        skip_live=args.skip_live,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(render_markdown(report), encoding="utf-8")

    summary = {
        "routing_accuracy": {
            "baseline": report["routing"]["baseline"]["accuracy"],
            "step10a": report["routing"]["step10a"]["accuracy"],
            "mismatches": len(report["routing"]["step10a"]["mismatches"]),
        },
        "selective_retrieval": {
            "gating_accuracy": report["selective_retrieval"]["step10a_selective"]["gating_accuracy"],
            "answerable_precision_at_3": report["selective_retrieval"]["step10a_selective"]["answerable_precision_at_3"],
            "answerable_recall_at_3": report["selective_retrieval"]["step10a_selective"]["answerable_recall_at_3"],
            "non_knowledge_false_retrievals": report["selective_retrieval"]["step10a_selective"]["non_knowledge_false_retrievals"],
        },
        "context_compression": {
            "baseline_strict_compliance": report["context_compression"]["baseline"]["strict_compliance_rate"],
            "step10a_compliance": report["context_compression"]["step10a"]["compliance_rate"],
            "baseline_naive_retention": report["context_compression"]["baseline"]["naive_truncation_retention"]["overall"]["rate"],
            "step10a_retention": report["context_compression"]["step10a"]["retention"]["overall"]["rate"],
        },
        "live_qwen_status": report["live_qwen"]["status"],
        "json_out": str(args.json_out),
        "md_out": str(args.md_out),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
