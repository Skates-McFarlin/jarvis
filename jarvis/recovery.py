"""Crash recovery journal for interrupted turns and multi-step workflows.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

from .errors import RecoveryError
from .run_store import owner_alive, process_owner, prune_runs
from .state import State

RUN_COLUMNS = ("run_id, turn_id, task_id, kind, status, resumable, idempotent, side_effect_committed, checkpoint, "
               "error_message, owner, durable")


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
    durable: bool = False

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
        durable: bool = False,
    ) -> None:
        """Record that this process is running a run.

        A durable run stores its finished steps and its approvals, so it can continue after a crash even though
        it writes: each write has its own intent in tool_writes, which is never run twice.
        """
        payload = json.dumps(checkpoint or {}, ensure_ascii=False)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO workflow_runs(
                       run_id, turn_id, project, task_id, kind, status,
                       resumable, idempotent, side_effect_committed, checkpoint, owner, durable
                   ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, 0, ?, ?, ?)
                   ON CONFLICT(run_id) DO UPDATE SET
                       status='running',
                       resumable=excluded.resumable,
                       idempotent=excluded.idempotent,
                       checkpoint=excluded.checkpoint,
                       owner=excluded.owner,
                       durable=excluded.durable,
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
                    process_owner(),
                    int(bool(durable)),
                ),
            )

    def set_task(self, run_id: str, task_id: int) -> None:
        """Link a run to the task it created, so deleting the task removes the run's records too."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute("UPDATE workflow_runs SET task_id=? WHERE run_id=? AND project=?",
                       (task_id, run_id, self.state.project))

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
        db: Any = None,
    ) -> None:
        """End a run. With db, as part of the caller's open transaction."""
        if status not in {"completed", "canceled", "failed", "interrupted"}:
            status = "failed"
        with self.state.writing(db) as db:
            row = db.execute(
                "SELECT checkpoint, durable FROM workflow_runs WHERE run_id=? AND project=?",
                (run_id, self.state.project),
            ).fetchone()
            if row is None:
                return
            current_checkpoint = json.loads(row["checkpoint"]) if row["checkpoint"] else {}
            if checkpoint:
                current_checkpoint.update(checkpoint)
            if row["durable"] and status in {"completed", "canceled"}:
                # The chat keeps the result. The request, steps and approval text are only needed to resume.
                current_checkpoint.pop("request", None)
                self._drop_resume_data(db, run_id)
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

    def _drop_resume_data(self, db: Any, run_id: str) -> None:
        db.execute("DELETE FROM run_steps WHERE run_id=?", (run_id,))
        db.execute("UPDATE permission_records SET details='', artifact=NULL, changes=NULL WHERE run_id=? AND project=?",
                   (run_id, self.state.project))
        db.execute("""UPDATE permission_records SET decision='canceled', reason='The run ended.',
                      resolved_at=CURRENT_TIMESTAMP WHERE run_id=? AND project=? AND decision='pending'""",
                   (run_id, self.state.project))

    def interrupt_run(self, run_id: str, *, force: bool = False) -> bool:
        """Keep a durable run for later because Jarvis is closing. Its open approval stays open.

        Returns False when the run has not finished any step, so there is nothing worth keeping.
        """
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            started = db.execute("SELECT 1 FROM run_steps WHERE run_id=? LIMIT 1", (run_id,)).fetchone()
            if started is None and not force:
                return False
            waiting = db.execute("SELECT 1 FROM permission_records WHERE run_id=? AND decision='pending'",
                                 (run_id,)).fetchone()
            return bool(db.execute(
                """UPDATE workflow_runs SET status=?, owner=NULL, error_code='interrupted_run',
                   error_message='Jarvis closed before this finished.', updated_at=CURRENT_TIMESTAMP
                   WHERE run_id=? AND project=? AND durable=1 AND resumable=1""",
                ("awaiting_approval" if waiting else "interrupted", run_id, self.state.project)).rowcount)

    def record_permission_requested(
        self,
        *,
        request_id: str,
        run_id: str,
        tool: str,
        summary: str,
        task_id: int | None = None,
        idempotency_key: str | None = None,
        details: str = "",
        fingerprint: str | None = None,
        parked: bool = False,
        artifact: dict[str, Any] | None = None,
    ) -> None:
        """Store a request before anyone is asked. A parked run gives up its owner and waits for a decision."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT OR REPLACE INTO permission_records(
                       request_id, project, task_id, run_id, tool, summary, decision, reason, idempotency_key,
                       details, fingerprint, artifact
                   ) VALUES (?, ?, ?, ?, ?, ?, 'pending', '', ?, ?, ?, ?)""",
                (request_id, self.state.project, task_id, run_id, tool, summary, idempotency_key, details,
                 fingerprint, json.dumps(artifact, ensure_ascii=False) if artifact is not None else None),
            )
            db.execute("""UPDATE workflow_runs SET status='awaiting_approval', updated_at=CURRENT_TIMESTAMP,
                          owner=CASE WHEN ? THEN NULL ELSE owner END
                          WHERE run_id=? AND project=? AND status IN ('running', 'awaiting_approval')""",
                       (int(parked), run_id, self.state.project))

    def record_permission_resolved(self, request_id: str, decision: str, reason: str = "",
                                   changes: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Record the first decision for a request. Return the request, or None when it was already decided."""
        if decision not in {"approved", "denied", "canceled"}:
            decision = "canceled"
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            changed = db.execute(
                """UPDATE permission_records
                   SET decision=?, reason=?, changes=?, resolved_at=CURRENT_TIMESTAMP
                   WHERE request_id=? AND project=? AND decision='pending'""",
                (decision, reason, json.dumps(changes, ensure_ascii=False) if changes else None, request_id,
                 self.state.project),
            ).rowcount
            row = db.execute("SELECT * FROM permission_records WHERE request_id=? AND project=?",
                             (request_id, self.state.project)).fetchone()
            return dict(row) if changed else None

    def find_permission(self, run_id: str, fingerprint: str) -> dict[str, Any] | None:
        """The newest answered or open request in this run for exactly this content."""
        with self.state.transaction("BEGIN") as db:
            row = db.execute("""SELECT * FROM permission_records WHERE run_id=? AND project=? AND fingerprint=?
                                AND decision<>'canceled' ORDER BY rowid DESC LIMIT 1""",
                             (run_id, self.state.project, fingerprint)).fetchone()
            return dict(row) if row is not None else None

    def waiting_permissions(self) -> list[dict[str, Any]]:
        """Open requests whose run is saved and not running anywhere."""
        with self.state.transaction("BEGIN") as db:
            rows = db.execute("""SELECT p.*, r.turn_id, r.kind, r.owner FROM permission_records p
                                 JOIN workflow_runs r ON r.run_id=p.run_id
                                 WHERE p.project=? AND p.decision='pending' AND r.durable=1
                                 AND r.status='awaiting_approval' ORDER BY p.rowid""",
                              (self.state.project,)).fetchall()
        return [dict(row) for row in rows if not owner_alive(row["owner"])]

    def run(self, run_id: str) -> dict[str, Any] | None:
        """One run. A prefix is enough when it matches a single run."""
        with self.state.transaction("BEGIN") as db:
            rows = db.execute("SELECT * FROM workflow_runs WHERE project=? AND substr(run_id, 1, length(?))=? LIMIT 2",
                              (self.state.project, run_id, run_id)).fetchall()
        if not run_id or len(rows) != 1:
            return None
        return dict(rows[0]) | {"checkpoint": json.loads(rows[0]["checkpoint"] or "{}")}

    def interrupted_runs(self) -> list[RecoveredRun]:
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(f"""SELECT {RUN_COLUMNS} FROM workflow_runs WHERE project=? AND status='interrupted'
                                  AND dismissed=0 ORDER BY rowid""", (self.state.project,)).fetchall()
        return [self._recovered(row, bool(row["resumable"]), row["error_message"] or "") for row in rows]

    def dismiss_run(self, run_id: str) -> None:
        """Give up on an interrupted or waiting run. Work it already saved stays."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute("SELECT status, owner, durable FROM workflow_runs WHERE run_id=? AND project=?",
                             (run_id, self.state.project)).fetchone()
            if row is None:
                return
            if row["status"] in {"running", "awaiting_approval"} and owner_alive(row["owner"]):
                raise RecoveryError("run_active", "This run is still running. Stop it where it is running.")
            if row["durable"]:
                self._drop_resume_data(db, run_id)
            db.execute("""UPDATE workflow_runs SET dismissed=1, resumable=0, owner=NULL,
                          checkpoint=CASE WHEN durable THEN json_remove(checkpoint, '$.request') ELSE checkpoint END,
                          status=CASE WHEN durable THEN 'canceled' ELSE status END, updated_at=CURRENT_TIMESTAMP
                          WHERE run_id=? AND project=?""", (run_id, self.state.project))

    @staticmethod
    def _recovered(row: Any, can_resume: bool, reason: str, **changes: Any) -> RecoveredRun:
        values = dict(
            run_id=row["run_id"], turn_id=row["turn_id"], kind=row["kind"], task_id=row["task_id"],
            previous_status=row["status"], resumable=bool(row["resumable"]), idempotent=bool(row["idempotent"]),
            side_effect_committed=bool(row["side_effect_committed"]), can_resume=can_resume, reason=reason,
            checkpoint=json.loads(row["checkpoint"]) if row["checkpoint"] else {}, durable=bool(row["durable"]),
        )
        return RecoveredRun(**(values | changes))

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

            pending = {row["run_id"] for row in db.execute(
                "SELECT run_id FROM permission_records WHERE project=? AND decision='pending'",
                (self.state.project,))}
            rows, kept = [], set()
            for row in db.execute(
                f"""SELECT {RUN_COLUMNS} FROM workflow_runs
                    WHERE project=? AND status IN ('running', 'awaiting_approval')
                    ORDER BY rowid""",
                (self.state.project,),
            ).fetchall():
                if row["owner"] != process_owner() and owner_alive(row["owner"]):
                    kept.add(row["run_id"])  # The window and jarvis exec can run at the same time.
                elif row["durable"] and row["status"] == "awaiting_approval" and row["run_id"] in pending:
                    # The request can still be answered, and the run continues from there.
                    kept.add(row["run_id"])
                    db.execute("UPDATE workflow_runs SET owner=NULL WHERE run_id=?", (row["run_id"],))
                else:
                    rows.append(row)

            marks = ",".join("?" for _ in kept)
            canceled_permissions = db.execute(
                f"""UPDATE permission_records
                    SET decision='canceled',
                        reason='Interrupted by prior shutdown or crash.',
                        resolved_at=CURRENT_TIMESTAMP
                    WHERE project=? AND decision='pending' AND run_id NOT IN ({marks})""",
                (self.state.project, *kept),
            ).rowcount
            # Earlier interruptions that cannot be resumed were already reported once.
            db.execute("UPDATE workflow_runs SET dismissed=1 WHERE project=? AND status='interrupted' AND resumable=0",
                       (self.state.project,))
            prune_runs(db, self.state.project)

            for row in rows:
                is_resumable = bool(row["resumable"])
                is_idempotent = bool(row["idempotent"])
                has_side_effect = bool(row["side_effect_committed"])
                task_id = row["task_id"]

                if row["durable"]:
                    can_resume = is_resumable
                    reason = ("Saved steps will not run again." if is_resumable
                              else "This request used attached content that is not stored, so it cannot be resumed.")
                elif has_side_effect:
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

                recovered = self._recovered(row, can_resume, reason)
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
        return executor(self.claim_run(run_id))

    def claim_run(self, run_id: str) -> RecoveredRun:
        """Take over a stopped run. Only one process can hold a run, so only one caller succeeds."""
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            row = db.execute(f"SELECT {RUN_COLUMNS} FROM workflow_runs WHERE run_id=? AND project=?",
                             (run_id, self.state.project)).fetchone()
            if row is None:
                raise RecoveryError("run_not_found", f"Interrupted run {run_id} was not found.")
            if row["durable"]:
                if row["status"] in {"running", "awaiting_approval"} and owner_alive(row["owner"]):
                    raise RecoveryError("run_active", "This run is already running.")
                if row["status"] not in {"running", "awaiting_approval", "interrupted", "failed"}:
                    raise RecoveryError("run_not_resumable", f"This run is already {row['status']}.")
                if not row["resumable"]:
                    raise RecoveryError("run_not_resumable", "This run cannot be resumed. Send the request again.")
                db.execute("""UPDATE workflow_runs SET status='running', owner=?, error_code=NULL, error_message=NULL,
                              finished_at=NULL, dismissed=0, updated_at=CURRENT_TIMESTAMP
                              WHERE run_id=? AND project=?""", (process_owner(), run_id, self.state.project))
                return self._recovered(row, True, "Explicitly resumed.")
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
            return self._recovered(row, True, "Explicitly resumed.")
