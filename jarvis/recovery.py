"""Crash recovery journal for interrupted turns and multi-step workflows.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from .errors import RecoveryError
from .state import State


@dataclass(frozen=True)
class RecoveredRun:
    """Metadata describing a workflow or turn interrupted before completion."""

    run_id: str
    turn_id: str
    kind: str
    task_id: int | None
    previous_status: str
    resumable: bool
    idempotent: bool
    side_effect_committed: bool
    can_resume: bool
    reason: str
    checkpoint: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "turn_id": self.turn_id,
            "kind": self.kind,
            "task_id": self.task_id,
            "previous_status": self.previous_status,
            "resumable": self.resumable,
            "idempotent": self.idempotent,
            "side_effect_committed": self.side_effect_committed,
            "can_resume": self.can_resume,
            "reason": self.reason,
            "checkpoint": self.checkpoint,
        }


@dataclass(frozen=True)
class RecoveryReport:
    """Summary of startup crash-recovery reconciliation."""

    project: str
    interrupted_runs: tuple[RecoveredRun, ...]
    resumable_runs: tuple[RecoveredRun, ...]
    non_resumable_runs: tuple[RecoveredRun, ...]
    uncertain_writes: tuple[dict[str, Any], ...]
    canceled_permissions: int

    @property
    def has_incomplete(self) -> bool:
        return bool(self.interrupted_runs or self.uncertain_writes or self.canceled_permissions)

    def as_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "interrupted_runs": [run.as_dict() for run in self.interrupted_runs],
            "resumable_runs": [run.as_dict() for run in self.resumable_runs],
            "non_resumable_runs": [run.as_dict() for run in self.non_resumable_runs],
            "uncertain_writes": list(self.uncertain_writes),
            "canceled_permissions": self.canceled_permissions,
        }


class RunJournal:
    """Persists run checkpoints and reconciles interrupted workflows on startup.

    Safety invariant: non-idempotent runs or runs whose side effect may have started
    are never automatically re-executed.
    """

    def __init__(self, state: State) -> None:
        self.state = state

    def begin_run(
        self,
        *,
        run_id: str,
        turn_id: str,
        kind: str,
        task_id: int | None = None,
        resumable: bool = False,
        idempotent: bool = True,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        payload = json.dumps(checkpoint or {}, ensure_ascii=False)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO workflow_runs(
                       run_id, turn_id, project, task_id, kind, status,
                       resumable, idempotent, side_effect_committed, checkpoint
                   ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, 0, ?)
                   ON CONFLICT(run_id) DO UPDATE SET
                       status='running',
                       resumable=excluded.resumable,
                       idempotent=excluded.idempotent,
                       checkpoint=excluded.checkpoint,
                       updated_at=CURRENT_TIMESTAMP,
                       finished_at=NULL""",
                (
                    run_id,
                    turn_id,
                    self.state.project,
                    task_id,
                    kind,
                    int(bool(resumable)),
                    int(bool(idempotent)),
                    payload,
                ),
            )

    def checkpoint_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        resumable: bool | None = None,
        idempotent: bool | None = None,
        side_effect_committed: bool | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT status, resumable, idempotent, side_effect_committed, checkpoint "
                "FROM workflow_runs WHERE run_id=? AND project=?",
                (run_id, self.state.project),
            ).fetchone()
            if row is None:
                return
            current_checkpoint = json.loads(row["checkpoint"]) if row["checkpoint"] else {}
            if checkpoint:
                current_checkpoint.update(checkpoint)
            next_status = status if status is not None else row["status"]
            next_side_effect = (
                int(bool(side_effect_committed))
                if side_effect_committed is not None
                else int(row["side_effect_committed"])
            )
            next_idempotent = (
                0 if next_side_effect
                else (int(bool(idempotent)) if idempotent is not None else int(row["idempotent"]))
            )
            next_resumable = (
                0 if (next_side_effect or not next_idempotent)
                else (int(bool(resumable)) if resumable is not None else int(row["resumable"]))
            )
            db.execute(
                """UPDATE workflow_runs
                   SET status=?, resumable=?, idempotent=?, side_effect_committed=?,
                       checkpoint=?, updated_at=CURRENT_TIMESTAMP
                   WHERE run_id=? AND project=?""",
                (
                    next_status,
                    next_resumable,
                    next_idempotent,
                    next_side_effect,
                    json.dumps(current_checkpoint, ensure_ascii=False),
                    run_id,
                    self.state.project,
                ),
            )

    def mark_side_effect_started(
        self,
        run_id: str,
        *,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        """Record that a non-idempotent side effect is starting so crash recovery never replays it."""
        self.checkpoint_run(
            run_id,
            status="running",
            resumable=False,
            idempotent=False,
            side_effect_committed=True,
            checkpoint=checkpoint,
        )

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
        checkpoint: dict[str, Any] | None = None,
    ) -> None:
        if status not in {"completed", "canceled", "failed", "interrupted"}:
            status = "failed"
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                "SELECT checkpoint FROM workflow_runs WHERE run_id=? AND project=?",
                (run_id, self.state.project),
            ).fetchone()
            if row is None:
                return
            current_checkpoint = json.loads(row["checkpoint"]) if row["checkpoint"] else {}
            if checkpoint:
                current_checkpoint.update(checkpoint)
            db.execute(
                """UPDATE workflow_runs
                   SET status=?, error_code=?, error_message=?, checkpoint=?,
                       updated_at=CURRENT_TIMESTAMP, finished_at=CURRENT_TIMESTAMP
                   WHERE run_id=? AND project=?""",
                (
                    status,
                    error_code,
                    error_message,
                    json.dumps(current_checkpoint, ensure_ascii=False),
                    run_id,
                    self.state.project,
                ),
            )

    def record_permission_requested(
        self,
        *,
        request_id: str,
        run_id: str,
        tool: str,
        summary: str,
        task_id: int | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT OR REPLACE INTO permission_records(
                       request_id, project, task_id, run_id, tool, summary, decision, reason, idempotency_key
                   ) VALUES (?, ?, ?, ?, ?, ?, 'pending', '', ?)""",
                (request_id, self.state.project, task_id, run_id, tool, summary, idempotency_key),
            )

    def record_permission_resolved(self, request_id: str, decision: str, reason: str = "") -> None:
        if decision not in {"approved", "denied", "canceled"}:
            decision = "canceled"
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """UPDATE permission_records
                   SET decision=?, reason=?, resolved_at=CURRENT_TIMESTAMP
                   WHERE request_id=? AND project=?""",
                (decision, reason, request_id, self.state.project),
            )

    def recover_on_startup(self) -> RecoveryReport:
        """Detect incomplete runs/permissions on startup and classify resumability safely."""
        interrupted: list[RecoveredRun] = []
        resumable: list[RecoveredRun] = []
        non_resumable: list[RecoveredRun] = []

        with self.state.transaction("BEGIN IMMEDIATE") as db:
            uncertain_rows = db.execute(
                """SELECT w.task_id, w.intent, w.fingerprint
                   FROM tool_writes w JOIN tasks t ON t.id = w.task_id
                   WHERE t.project=? AND w.receipt IS NULL ORDER BY w.task_id, w.intent""",
                (self.state.project,),
            ).fetchall()
            uncertain_writes = tuple(dict(row) for row in uncertain_rows)
            uncertain_task_ids = {row["task_id"] for row in uncertain_writes}

            canceled_permissions = db.execute(
                """UPDATE permission_records
                   SET decision='canceled',
                       reason='Interrupted by prior shutdown or crash.',
                       resolved_at=CURRENT_TIMESTAMP
                   WHERE project=? AND decision='pending'""",
                (self.state.project,),
            ).rowcount

            rows = db.execute(
                """SELECT run_id, turn_id, task_id, kind, status, resumable, idempotent,
                          side_effect_committed, checkpoint
                   FROM workflow_runs
                   WHERE project=? AND status IN ('running', 'awaiting_approval')
                   ORDER BY rowid""",
                (self.state.project,),
            ).fetchall()

            for row in rows:
                is_resumable = bool(row["resumable"])
                is_idempotent = bool(row["idempotent"])
                has_side_effect = bool(row["side_effect_committed"])
                task_id = row["task_id"]
                checkpoint = json.loads(row["checkpoint"]) if row["checkpoint"] else {}

                if has_side_effect:
                    can_resume = False
                    reason = (
                        "Non-idempotent side effect may have already started or committed; "
                        "manual inspection required before retrying."
                    )
                elif not is_idempotent:
                    can_resume = False
                    reason = "Workflow is non-idempotent and cannot be automatically resumed."
                elif task_id is not None and task_id in uncertain_task_ids:
                    can_resume = False
                    reason = "Task has an uncertain write intent (outcome unknown); inspect target before retrying."
                elif not is_resumable:
                    can_resume = False
                    reason = "Interrupted run was not marked as resumable."
                else:
                    can_resume = True
                    reason = "Interrupted in an explicitly resumable, idempotent state."

                db.execute(
                    """UPDATE workflow_runs
                       SET status='interrupted',
                           resumable=?,
                           error_code='interrupted_run',
                           error_message=?,
                           updated_at=CURRENT_TIMESTAMP,
                           finished_at=CURRENT_TIMESTAMP
                       WHERE run_id=? AND project=?""",
                    (int(can_resume), reason, row["run_id"], self.state.project),
                )

                recovered = RecoveredRun(
                    run_id=row["run_id"],
                    turn_id=row["turn_id"],
                    kind=row["kind"],
                    task_id=task_id,
                    previous_status=row["status"],
                    resumable=is_resumable,
                    idempotent=is_idempotent,
                    side_effect_committed=has_side_effect,
                    can_resume=can_resume,
                    reason=reason,
                    checkpoint=checkpoint,
                )
                interrupted.append(recovered)
                if can_resume:
                    resumable.append(recovered)
                else:
                    non_resumable.append(recovered)

        return RecoveryReport(
            project=self.state.project,
            interrupted_runs=tuple(interrupted),
            resumable_runs=tuple(resumable),
            non_resumable_runs=tuple(non_resumable),
            uncertain_writes=uncertain_writes,
            canceled_permissions=canceled_permissions,
        )

    def resume_run(self, run_id: str, executor: Callable[[RecoveredRun], Any]) -> Any:
        """Explicitly resume a single interrupted run if and only if it is safely resumable."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(
                """SELECT run_id, turn_id, task_id, kind, status, resumable, idempotent,
                          side_effect_committed, checkpoint
                   FROM workflow_runs
                   WHERE run_id=? AND project=?""",
                (run_id, self.state.project),
            ).fetchone()
            if row is None:
                raise RecoveryError("run_not_found", f"Interrupted run {run_id} was not found.")
            if row["status"] != "interrupted":
                raise RecoveryError(
                    "run_not_resumable",
                    f"Run {run_id} is in state '{row['status']}' and cannot be resumed.",
                )
            if bool(row["side_effect_committed"]) or not bool(row["idempotent"]):
                raise RecoveryError(
                    "non_resumable_side_effect",
                    "Cannot auto-resume a workflow that performs non-idempotent side effects.",
                    recoverable=False,
                )
            if not bool(row["resumable"]):
                raise RecoveryError(
                    "run_not_resumable",
                    "This interrupted run is not marked as resumable.",
                )
            if row["task_id"] is not None:
                uncertain = db.execute(
                    "SELECT 1 FROM tool_writes WHERE task_id=? AND receipt IS NULL LIMIT 1",
                    (row["task_id"],),
                ).fetchone()
                if uncertain is not None:
                    raise RecoveryError(
                        "non_resumable_side_effect",
                        "Task has an uncertain prior write intent; inspect the target before retrying.",
                        recoverable=False,
                    )

            db.execute(
                "UPDATE workflow_runs SET status='resumed', updated_at=CURRENT_TIMESTAMP WHERE run_id=? AND project=?",
                (run_id, self.state.project),
            )
            recovered = RecoveredRun(
                run_id=row["run_id"],
                turn_id=row["turn_id"],
                kind=row["kind"],
                task_id=row["task_id"],
                previous_status="interrupted",
                resumable=True,
                idempotent=True,
                side_effect_committed=False,
                can_resume=True,
                reason="Explicitly resumed.",
                checkpoint=json.loads(row["checkpoint"]) if row["checkpoint"] else {},
            )

        return executor(recovered)

    def resume_all_safe(
        self,
        report: RecoveryReport,
        executor: Callable[[RecoveredRun], Any],
    ) -> list[tuple[str, Any]]:
        """Resume only explicitly resumable idempotent runs from a RecoveryReport."""
        results: list[tuple[str, Any]] = []
        for run in report.resumable_runs:
            results.append((run.run_id, self.resume_run(run.run_id, executor)))
        return results
