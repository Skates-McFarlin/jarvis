"""Tier A Sleep Cycle: background offline memory consolidation and thread compaction.

Runs only when enabled, plugged into AC power, idle past the configured threshold, and
not preempted by an active user turn or cancel event. All untrusted inputs (emails, files,
web snippets) remain strictly quarantined via prompt_boundary and taint metadata; extracted
facts are staged as pending memory suggestions for explicit human approval.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import logging
import threading
import time
from typing import Any, Callable

from .config import JarvisError
from .decisions import Decisions
from .entities import Entities
from .memory import Memory, capture, content_hash, utc_now
from .memory_suggest import EXTRACT_MAX_TOKENS, has_durable_fact_cue, suggest as suggest_turn, trivial
from .prompt_boundary import assert_messages_isolated, ensure_untrusted_policy, untrusted_message
from .resource_governor import governor_llm_scope, is_governor_preempted
from .skill_compiler import SkillCompiler, has_compilable_clusters, has_repairable_skills
from .sleep_models import (
    DEFAULT_IDLE_SECONDS,
    DEFAULT_MAX_ITEMS,
    DEFAULT_MAX_THREADS,
    DEFAULT_POLL_SECONDS,
    DEFAULT_STALE_DAYS,
    GateResult,
    Key,
    MAX_SOURCE_CHARS,
    MAX_THREAD_CHARS,
    MAX_THREAD_TURNS,
    REPLAY_KINDS,
    SLEEP_CYCLE_SCHEMA,
    SUMMARY_MAX_TOKENS,
    SleepSettings,
    THREAD_SUMMARY_INSTRUCTIONS,
    ThreadSummary,
    UNTRUSTED_EXTRACT_INSTRUCTIONS,
    UntrustedFact,
    UntrustedFacts,
    _TURNS_CREATED_AT_TRIGGER,
    _clip_text,
    _default_email_reader,
    _default_file_reader,
    _parse_thread_summary,
    _parse_untrusted_facts,
    check_sleep_gate,
    ensure_sleep_schema,
    get_idle_seconds,
    is_on_ac_power,
    list_thread_summaries,
    sleep_enabled,
    sleep_settings,
    sleep_status,
)
from .sleep_queue import SleepQueue


logger = logging.getLogger(__name__)


class SleepCycle:
    """Runs one Tier A Sleep-Cycle consolidation pass with preemption and governor coordination."""

    def __init__(
        self,
        config,
        state,
        runtime,
        *,
        governor=None,
        ac_power_fn: Callable[[], bool] = is_on_ac_power,
        idle_seconds_fn: Callable[[], float] = get_idle_seconds,
        now_fn: Callable[[], datetime] | None = None,
        email_reader: Callable[[str, dict], str | None] | None = None,
        file_reader: Callable[[str, dict], str | None] | None = None,
        embedder=None,
    ) -> None:
        self.config = config
        self.state = state
        self.runtime = runtime
        self.governor = governor
        self.ac_power_fn = ac_power_fn
        self.idle_seconds_fn = idle_seconds_fn
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._email_reader = email_reader
        self._file_reader = file_reader
        self._embedder = embedder

    @property
    def settings(self) -> SleepSettings:
        return sleep_settings(self.config)

    def check_gate(self, *, force: bool = False) -> GateResult:
        return check_sleep_gate(
            self.settings,
            force=force,
            ac_power_fn=self.ac_power_fn,
            idle_seconds_fn=self.idle_seconds_fn,
        )

    def _is_preempted(self, cancel: threading.Event | None) -> bool:
        return is_governor_preempted(self.governor, cancel)

    def _llm_scope(self, step_id: str):
        return governor_llm_scope(self.governor, step_id)

    def _begin_run(self, reason: str = "") -> int:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            return int(
                db.execute(
                    """INSERT INTO sleep_runs(project, started_at, status, reason)
                       VALUES(?, ?, 'running', ?)""",
                    (self.state.project, utc_now(), reason),
                ).lastrowid
            )

    def _finish_run(
        self,
        run_id: int,
        status: str,
        *,
        items_processed: int = 0,
        suggestions_staged: int = 0,
        merges_suggested: int = 0,
        threads_compacted: int = 0,
        skills_compiled: int = 0,
        reason: str = "",
    ) -> dict[str, Any]:
        finished_at = utc_now()
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """UPDATE sleep_runs
                   SET finished_at=?, status=?, items_processed=?, suggestions_staged=?,
                       merges_suggested=?, threads_compacted=?, skills_compiled=?, reason=?
                   WHERE id=? AND project=?""",
                (
                    finished_at,
                    status,
                    int(items_processed),
                    int(suggestions_staged),
                    int(merges_suggested),
                    int(threads_compacted),
                    int(skills_compiled),
                    reason,
                    int(run_id),
                    self.state.project,
                ),
            )
            row = db.execute("SELECT * FROM sleep_runs WHERE id=?", (int(run_id),)).fetchone()
        return dict(row)

    def _read_email(self, ref: str, payload: dict) -> str | None:
        if self._email_reader is not None:
            return self._email_reader(ref, payload)
        return _default_email_reader(self.config, self.state, ref, payload)

    def _read_file(self, ref: str, payload: dict) -> str | None:
        if self._file_reader is not None:
            return self._file_reader(ref, payload)
        return _default_file_reader(self.config, ref, payload)

    def _extract_untrusted_item(
        self,
        kind: str,
        ref: str,
        source_text: str,
        *,
        task_id: int | None,
        cancel: threading.Event | None,
        step_id: str,
    ) -> list[dict]:
        clipped = _clip_text(source_text, MAX_SOURCE_CHARS)
        if not clipped:
            return []
        memory = Memory(self.state)
        with self.state.transaction("BEGIN") as db:
            known = {k: rec["value"] for k, rec in memory.prompt_records(db).items() if "value" in rec}
        pending = {row["key"]: row["value"] for row in memory.pending()}
        context_block = json.dumps(
            {"known_facts": known, "pending_suggestions": pending}, ensure_ascii=False
        )
        source_type = "external" if kind == "email" else "document"
        messages = [
            {"role": "system", "content": ensure_untrusted_policy(UNTRUSTED_EXTRACT_INSTRUCTIONS)},
            {"role": "user", "content": f"Existing facts and pending suggestions (JSON):\n{context_block}"},
            untrusted_message(clipped, source=source_type, label=f"{kind.title()} ({ref}):"),
        ]
        assert_messages_isolated(messages)
        base = self.config.modes["fast"]
        mode = replace(base, temperature=0, max_tokens=min(EXTRACT_MAX_TOKENS, base.max_tokens))

        if self._is_preempted(cancel):
            return []
        with self._llm_scope(step_id):
            if cancel is not None and cancel.is_set():
                return []
            response = self.runtime.generate(
                messages, "fast", mode, envelope=UntrustedFacts.model_json_schema(), cancel=cancel
            )
        if response.canceled or not response.usable or (cancel is not None and cancel.is_set()):
            return []

        facts = _parse_untrusted_facts(response.text, source_text)
        if not facts:
            return []

        with self.state.transaction("BEGIN IMMEDIATE") as db:
            episode_id = capture(db, kind, ref, source_text)

        staged: list[dict] = []
        for idx, fact in enumerate(facts):
            if self._is_preempted(cancel):
                break
            with self._llm_scope(f"{step_id}:conflict:{idx}"):
                if cancel is not None and cancel.is_set():
                    break
                decisions = Decisions.of(self.config, "memory_conflicts", self.runtime, cancel=cancel)
                try:
                    result = memory.propose_fact(
                        fact.key,
                        fact.value,
                        episode_id,
                        quote=fact.quote,
                        task_id=task_id,
                        replaces=fact.replaces,
                        decisions=decisions,
                        taint_level="untrusted",
                        object_entity=fact.object_entity,
                    )
                except JarvisError:
                    continue
            if result["status"] in {"pending", "updated"}:
                staged.append(result)
        return staged

    def _replay_turn_item(
        self,
        row: dict,
        *,
        cancel: threading.Event | None,
        step_id: str,
    ) -> list[dict]:
        payload = row.get("payload") or {}
        task_id = row.get("task_id")
        turn_id = payload.get("turn_id")
        user_text = payload.get("user_text")
        assistant_text = payload.get("assistant_text")
        if user_text is None:
            ref = str(row.get("ref") or "")
            if ref.isdigit():
                with self.state.transaction("BEGIN") as db:
                    turn_row = db.execute(
                        "SELECT id, task_id, user_text FROM turns WHERE id=?", (int(ref),)
                    ).fetchone()
                if turn_row is not None:
                    turn_id = int(turn_row["id"])
                    if task_id is None:
                        task_id = int(turn_row["task_id"])
                    user_text = turn_row["user_text"]
        if not user_text or trivial(user_text) or not has_durable_fact_cue(user_text):
            return []
        if self._is_preempted(cancel):
            return []
        with self._llm_scope(step_id):
            if cancel is not None and cancel.is_set():
                return []
            return suggest_turn(
                self.config,
                self.state,
                self.runtime,
                task_id,
                user_text,
                assistant_text,
                cancel=cancel,
                turn_id=turn_id,
            )

    def _compactable_threads(self, limit: int) -> list[dict[str, Any]]:
        cutoff = (self.now_fn() - timedelta(days=max(0, self.settings.stale_days))).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        candidates: list[dict[str, Any]] = []
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT t.id, t.role, t.goal, t.status, MAX(tr.id) AS last_turn_id
                   FROM tasks AS t
                   JOIN turns AS tr ON tr.task_id = t.id
                   WHERE t.project = ? AND t.status IN ('completed', 'active', 'waiting')
                   GROUP BY t.id
                   ORDER BY t.id ASC""",
                (self.state.project,),
            ).fetchall()
            for row in rows:
                task_id = int(row["id"])
                last_turn_id = int(row["last_turn_id"])
                already = db.execute(
                    "SELECT 1 FROM thread_summaries WHERE project=? AND task_id=? AND last_turn_id=?",
                    (self.state.project, task_id, last_turn_id),
                ).fetchone()
                if already is not None:
                    continue
                if row["status"] == "completed":
                    candidates.append(dict(row))
                else:
                    activity = db.execute(
                        """SELECT MAX(ts) FROM (
                               SELECT created_at AS ts FROM turns WHERE task_id = ?
                               UNION ALL
                               SELECT time AS ts FROM tool_events WHERE task_id = ?
                               UNION ALL
                               SELECT updated_at AS ts FROM workflow_runs WHERE task_id = ?
                           ) WHERE ts IS NOT NULL""",
                        (task_id, task_id, task_id),
                    ).fetchone()
                    last_ts = activity[0] if activity is not None else None
                    if last_ts is not None and str(last_ts) <= cutoff:
                        candidates.append(dict(row))
                if len(candidates) >= limit:
                    break
        return candidates

    def _compact_thread(
        self,
        task_info: dict[str, Any],
        *,
        cancel: threading.Event | None,
        step_id: str,
    ) -> bool:
        task_id = int(task_info["id"])
        last_turn_id = int(task_info["last_turn_id"])
        with self.state.transaction("BEGIN") as db:
            turns = db.execute(
                """SELECT id, user_text, final_text FROM turns
                   WHERE task_id=? ORDER BY id DESC LIMIT ?""",
                (task_id, MAX_THREAD_TURNS),
            ).fetchall()
        if not turns:
            return False
        ordered = list(reversed(turns))
        transcript_lines: list[str] = []
        for turn in ordered:
            transcript_lines.append(f"User: {turn['user_text']}")
            transcript_lines.append(f"Assistant: {turn['final_text']}")
        transcript = _clip_text("\n".join(transcript_lines), MAX_THREAD_CHARS)
        payload = {
            "task_id": task_id,
            "role": task_info["role"],
            "goal": task_info["goal"],
            "status": task_info["status"],
            "transcript": transcript,
        }
        messages = [
            {"role": "system", "content": THREAD_SUMMARY_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        base = self.config.modes["fast"]
        mode = replace(base, temperature=0, max_tokens=min(SUMMARY_MAX_TOKENS, base.max_tokens))

        if self._is_preempted(cancel):
            return False
        with self._llm_scope(step_id):
            if cancel is not None and cancel.is_set():
                return False
            response = self.runtime.generate(
                messages, "fast", mode, envelope=ThreadSummary.model_json_schema(), cancel=cancel
            )
        if response.canceled or not response.usable or (cancel is not None and cancel.is_set()):
            return False
        parsed = _parse_thread_summary(response.text)
        if parsed is None:
            return False
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO thread_summaries(project, task_id, last_turn_id, summary, key_points, open_items)
                   VALUES(?, ?, ?, ?, ?, ?)
                   ON CONFLICT(task_id, last_turn_id) DO UPDATE SET
                       summary=excluded.summary,
                       key_points=excluded.key_points,
                       open_items=excluded.open_items,
                       created_at=CURRENT_TIMESTAMP""",
                (
                    self.state.project,
                    task_id,
                    last_turn_id,
                    parsed.summary.strip(),
                    json.dumps(list(parsed.key_points), ensure_ascii=False),
                    json.dumps(list(parsed.open_items), ensure_ascii=False),
                ),
            )
        return True

    def has_pending_work(self) -> bool:
        """Fast DB-only check for whether a sleep pass has anything to consolidate."""
        if SleepQueue(self.state).pending_count(kinds=REPLAY_KINDS) > 0:
            return True
        with self.state.transaction("BEGIN") as db:
            uncompared = db.execute(
                "SELECT 1 FROM entities WHERE project=? AND compared=0 AND merged_into IS NULL LIMIT 1",
                (self.state.project,),
            ).fetchone()
        if uncompared is not None:
            return True
        if self._compactable_threads(limit=1):
            return True
        if self.settings.compile_skills and (
            has_compilable_clusters(self.state) or has_repairable_skills(self.state)
        ):
            return True
        return False

    def run(
        self,
        *,
        force: bool = False,
        cancel: threading.Event | None = None,
        record_skipped: bool = True,
        compile_skills: bool | None = None,
    ) -> dict[str, Any]:
        """Execute one full Tier A Sleep-Cycle consolidation pass and record it in sleep_runs."""
        should_compile_skills = self.settings.compile_skills if compile_skills is None else bool(compile_skills)
        gate = self.check_gate(force=force)
        if not gate.allowed:
            if record_skipped:
                run_id = self._begin_run(reason=gate.reason)
                record = self._finish_run(run_id, "skipped", reason=gate.reason)
                return record | {"gate": gate.to_dict()}
            return {
                "id": None,
                "project": self.state.project,
                "status": "skipped",
                "reason": gate.reason,
                "items_processed": 0,
                "suggestions_staged": 0,
                "merges_suggested": 0,
                "threads_compacted": 0,
                "skills_compiled": 0,
                "gate": gate.to_dict(),
            }

        if self._is_preempted(cancel):
            run_id = self._begin_run(reason="preempted")
            record = self._finish_run(run_id, "canceled", reason="preempted")
            return record | {"gate": gate.to_dict()}

        run_id = self._begin_run(reason=gate.reason)
        items_processed = 0
        suggestions_staged = 0
        merges_suggested = 0
        threads_compacted = 0
        skills_compiled = 0
        skills_repaired = 0
        preempted = False

        queue = SleepQueue(self.state)
        batch = queue.claim_pending(kinds=REPLAY_KINDS, limit=self.settings.max_items)
        remaining_ids: list[int | None] = [int(row["id"]) for row in batch]

        try:
            # Phase A: Replay pending 'turn', 'email', and 'file' items from sleep_queue.
            for index, row in enumerate(batch):
                if self._is_preempted(cancel):
                    preempted = True
                    break
                row_id = int(row["id"])
                kind = str(row["kind"])
                ref = str(row["ref"])
                payload = row.get("payload") or {}
                task_id = row.get("task_id")
                step_id = f"sleep:{run_id}:{kind}:{row_id}"
                try:
                    if kind == "turn":
                        staged = self._replay_turn_item(row, cancel=cancel, step_id=step_id)
                    elif kind == "email":
                        text = self._read_email(ref, payload)
                        staged = (
                            self._extract_untrusted_item(
                                "email", ref, text, task_id=task_id, cancel=cancel, step_id=step_id
                            )
                            if text
                            else []
                        )
                    elif kind == "file":
                        text = self._read_file(ref, payload)
                        staged = (
                            self._extract_untrusted_item(
                                "file", ref, text, task_id=task_id, cancel=cancel, step_id=step_id
                            )
                            if text
                            else []
                        )
                    else:
                        staged = []
                except Exception as exc:
                    if self._is_preempted(cancel):
                        preempted = True
                        break
                    queue.mark_failed(row_id, f"{type(exc).__name__}: {exc}")
                    remaining_ids[index] = None
                    continue

                if self._is_preempted(cancel):
                    preempted = True
                    break
                queue.mark_done(row_id)
                remaining_ids[index] = None
                items_processed += 1
                suggestions_staged += len(staged)

            # Release any unclaimed/unfinished items immediately before moving on.
            unfinished = [row_id for row_id in remaining_ids if row_id is not None]
            if unfinished:
                queue.release_to_pending(unfinished)
                remaining_ids = []

            if preempted or self._is_preempted(cancel):
                record = self._finish_run(
                    run_id,
                    "canceled",
                    items_processed=items_processed,
                    suggestions_staged=suggestions_staged,
                    merges_suggested=merges_suggested,
                    threads_compacted=threads_compacted,
                    skills_compiled=skills_compiled,
                    reason="preempted",
                )
                return record | {"gate": gate.to_dict()}

            # Phase B: Entity merge suggestions via Entities(state).compare_new().
            try:
                merges = Entities(self.state, embedder=self._embedder).compare_new()
                merges_suggested = len(merges)
            except Exception:
                merges_suggested = 0

            if self._is_preempted(cancel):
                record = self._finish_run(
                    run_id,
                    "canceled",
                    items_processed=items_processed,
                    suggestions_staged=suggestions_staged,
                    merges_suggested=merges_suggested,
                    threads_compacted=threads_compacted,
                    skills_compiled=skills_compiled,
                    reason="preempted",
                )
                return record | {"gate": gate.to_dict()}

            # Phase C: Compact completed or stale threads into thread_summaries.
            threads = self._compactable_threads(limit=self.settings.max_threads)
            for task_info in threads:
                if self._is_preempted(cancel):
                    preempted = True
                    break
                step_id = f"sleep:{run_id}:thread:{task_info['id']}"
                try:
                    compacted = self._compact_thread(task_info, cancel=cancel, step_id=step_id)
                except Exception:
                    if self._is_preempted(cancel):
                        preempted = True
                        break
                    continue
                if self._is_preempted(cancel):
                    preempted = True
                    break
                if compacted:
                    threads_compacted += 1

            # Phase D: Optional overnight Skill Repair & Compilation from recurring workflow traces.
            if not preempted and should_compile_skills:
                if self._is_preempted(cancel):
                    preempted = True
                else:
                    compiler = SkillCompiler(self.config, self.state, self.runtime, governor=self.governor)
                    attempted_repair_intents: set[str] = set()
                    try:
                        repair_summary = compiler.repair_skills(
                            cancel=cancel,
                            run_prefix=f"sleep:{run_id}:repair",
                        )
                    except Exception:
                        repair_summary = None
                        if self._is_preempted(cancel):
                            preempted = True
                    if repair_summary is not None:
                        skills_repaired = repair_summary.skills_repaired
                        skills_compiled += repair_summary.skills_repaired
                        attempted_repair_intents = {
                            outcome.intent_signature for outcome in repair_summary.outcomes
                        }
                        if repair_summary.canceled or self._is_preempted(cancel):
                            preempted = True

                    if not preempted:
                        clusters = compiler.find_clusters()
                        for idx, cluster in enumerate(clusters):
                            if cluster.intent_signature in attempted_repair_intents:
                                continue
                            if self._is_preempted(cancel):
                                preempted = True
                                break
                            step_id = f"sleep:{run_id}:skill:{idx}"
                            try:
                                outcome = compiler.compile_cluster(cluster, cancel=cancel, step_id=step_id)
                            except Exception:
                                if self._is_preempted(cancel):
                                    preempted = True
                                    break
                                continue
                            if outcome.compiled:
                                skills_compiled += 1
                            if outcome.canceled or self._is_preempted(cancel):
                                preempted = True
                                break

            status = "canceled" if preempted else "completed"
            reason = "preempted" if preempted else gate.reason
            record = self._finish_run(
                run_id,
                status,
                items_processed=items_processed,
                suggestions_staged=suggestions_staged,
                merges_suggested=merges_suggested,
                threads_compacted=threads_compacted,
                skills_compiled=skills_compiled,
                reason=reason,
            )
            return record | {"skills_repaired": skills_repaired, "gate": gate.to_dict()}
        except Exception as exc:
            unfinished = [row_id for row_id in remaining_ids if row_id is not None]
            if unfinished:
                queue.release_to_pending(unfinished)
            record = self._finish_run(
                run_id,
                "failed",
                items_processed=items_processed,
                suggestions_staged=suggestions_staged,
                merges_suggested=merges_suggested,
                threads_compacted=threads_compacted,
                skills_compiled=skills_compiled,
                reason=f"{type(exc).__name__}: {exc}",
            )
            return record | {"gate": gate.to_dict()}
        finally:
            unfinished = [row_id for row_id in remaining_ids if row_id is not None]
            if unfinished:
                queue.release_to_pending(unfinished)



class SleepScheduler:
    """Optional background scheduler for the desktop app lifecycle.

    Periodically checks config, AC power, and Windows idle threshold; runs a sleep pass only when
    enabled, plugged in, idle past threshold, no user turn is active, and pending work exists.
    Any new user turn calls preempt() to cancel an active sleep pass immediately.
    """

    def __init__(
        self,
        config,
        state,
        runtime,
        *,
        governor=None,
        ac_power_fn: Callable[[], bool] = is_on_ac_power,
        idle_seconds_fn: Callable[[], float] = get_idle_seconds,
        now_fn: Callable[[], datetime] | None = None,
        email_reader: Callable[[str, dict], str | None] | None = None,
        file_reader: Callable[[str, dict], str | None] | None = None,
        embedder=None,
        poll_seconds: float | None = None,
    ) -> None:
        self.config = config
        self.cycle = SleepCycle(
            config,
            state,
            runtime,
            governor=governor,
            ac_power_fn=ac_power_fn,
            idle_seconds_fn=idle_seconds_fn,
            now_fn=now_fn,
            email_reader=email_reader,
            file_reader=file_reader,
            embedder=embedder,
        )
        self._poll_seconds = (
            float(poll_seconds)
            if poll_seconds is not None
            else max(0.05, sleep_settings(config).poll_seconds)
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_result: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start the background scheduler thread if enabled in config. Returns True when started."""
        if not sleep_enabled(self.config):
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._cancel_event.clear()
            thread = threading.Thread(target=self._loop, name="jarvis-sleep-scheduler", daemon=True)
            self._thread = thread
            thread.start()
            return True

    def preempt(self) -> None:
        """Immediately cancel any in-flight sleep pass (called when a user turn begins)."""
        self._cancel_event.set()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the scheduler thread and cancel any active pass."""
        self._stop_event.set()
        self._cancel_event.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))
        with self._lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def tick(self) -> dict[str, Any] | None:
        """Evaluate gates once and run a sleep pass if enabled, ready, idle, and work exists."""
        if self._stop_event.is_set() or not sleep_enabled(self.config):
            return None
        if self.cycle.governor is not None and self.cycle.governor.is_turn_active:
            return None
        gate = self.cycle.check_gate(force=False)
        if not gate.allowed:
            return None
        if not self.cycle.has_pending_work():
            return None
        self._cancel_event.clear()
        result = self.cycle.run(force=False, cancel=self._cancel_event, record_skipped=False)
        self.last_result = result
        return result

    def _loop(self) -> None:
        while not self._stop_event.wait(self._poll_seconds):
            if self._stop_event.is_set():
                break
            try:
                self.tick()
            except Exception:
                pass
