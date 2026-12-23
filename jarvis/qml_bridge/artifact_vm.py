"""Artifacts pane view-model: review, edit and approve diffs, email drafts and CSV rows as structured objects."""

from __future__ import annotations

from difflib import unified_diff
import hashlib
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QAbstractListModel, QModelIndex, QObject, Qt, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from .. import artifacts
from ..app_context import ShellContext
from ..config import JarvisError
from ..lists import read_table, write_table
from ..session_state import draft_root
from ..tool_flow import Receipt
from ..tool_schema import ToolError

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1

TAB = "artifacts"
# Tools that save a CSV in the drafts folder.
TABLE_TOOLS = {"list_gather", "list_compare", "list_write_emails", "batch_run"}


def diff_text(item: dict[str, str], after: str) -> str:
    """The unified diff of one file, recomputed so it always shows what approving writes."""
    lines = []
    for line in unified_diff(item["before"].splitlines(keepends=True), after.splitlines(keepends=True),
                             f"a/{item['path']}", f"b/{item['path']}"):
        lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(lines).rstrip("\n")


def as_shown(text: str) -> str:
    """Text the way a Qt editor returns it, so opening a file with such characters does not count as an edit."""
    return text.replace("\u00a0", " ").replace("\u2028", "\n").replace("\u2029", "\n")


class ArtifactItemsModel(QAbstractListModel):
    """The files, emails or rows of the open artifact, with the user's changes applied."""

    ROLES = ("included", "edited", "fields", "path", "change", "stats", "diffText", "editing")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._roles = {int(Qt.ItemDataRole.UserRole) + 1 + i: name for i, name in enumerate(self.ROLES)}
        self._by_name = {name: role for role, name in self._roles.items()}
        self.artifact: dict[str, Any] = {"kind": "", "items": []}
        self.left_out: set[int] = set()
        self.edits: dict[int, dict[str, str]] = {}
        self.editing: set[int] = set()
        self._diffs: dict[int, tuple[str, str]] = {}

    def show(self, artifact: dict[str, Any] | None, draft: dict[str, Any]) -> None:
        self.beginResetModel()
        self.artifact = artifact or {"kind": "", "items": []}
        self.left_out, self.edits, self.editing = draft["left_out"], draft["edits"], set()
        self._diffs = {}
        self.endResetModel()

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {role: name.encode() for role, name in self._roles.items()}

    def rowCount(self, parent: Any = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.artifact["items"])

    def fields(self, row: int) -> dict[str, str]:
        return {**self.artifact["items"][row], **self.edits.get(row, {})}

    def _diff(self, row: int) -> str:
        item, after = self.artifact["items"][row], self.fields(row)["after"]
        if self._diffs.get(row, (None,))[0] != after:
            self._diffs[row] = (after, diff_text(item, after))
        return self._diffs[row][1]

    def data(self, index: Any, role: int = 0) -> Any:
        row, name = index.row(), self._roles.get(role)
        if not index.isValid() or name is None or not 0 <= row < len(self.artifact["items"]):
            return None
        if name == "included":
            return row not in self.left_out
        if name == "edited":
            return row in self.edits
        if name == "editing":
            return row in self.editing
        if name == "fields":
            return self.fields(row)
        if self.artifact["kind"] != "diff":
            return ""
        if name in ("path", "change"):
            return self.artifact["items"][row][name]
        diff = self._diff(row)
        if name == "diffText":
            return diff
        lines = diff.splitlines()[2:]
        return f"+{sum(line[:1] == '+' for line in lines)} −{sum(line[:1] == '-' for line in lines)}"

    def changed(self, row: int, *names: str) -> None:
        self.dataChanged.emit(self.index(row), self.index(row), [self._by_name[name] for name in names])

    def all_changed(self) -> None:
        if self.rowCount():
            self.dataChanged.emit(self.index(0), self.index(self.rowCount() - 1), list(self._roles))


@QmlElement
@QmlSingleton
class ArtifactVM(QObject):
    """Holds the open artifact and the user's changes until they approve it, reject it or save it."""

    entriesChanged = Signal()
    currentChanged = Signal()
    selectionChanged = Signal()

    def __init__(self, context: ShellContext | None = None, app_state: Any | None = None, chat_vm: Any | None = None,
                 workspace_vm: Any | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._context, self._app_state = context, app_state
        self._chat_vm, self._workspace_vm = chat_vm, workspace_vm
        self._items = ArtifactItemsModel(self)
        self._current: dict[str, Any] | None = None
        # Changes by entry id. They outlive closing the pane and end with the request.
        self._drafts: dict[str, dict[str, Any]] = {}
        # CSV names saved in this session, newest first.
        self._files: list[str] = []
        self._code_active = False
        if workspace_vm is not None:
            workspace_vm.approvalsChanged.connect(self._on_approvals_changed)
            workspace_vm.requestArrived.connect(self._on_request_arrived)
            workspace_vm.codeEditChanged.connect(self._on_code_edit_changed)
        if context is not None:
            context.adapter.run_completed.connect(self._on_run_completed)

    # -- Properties --------------------------------------------------------

    @Property("QVariantList", notify=entriesChanged)
    def entries(self) -> list[dict[str, Any]]:
        rows = [{"id": item["requestId"], "title": item["title"], "status": item["status"],
                 "detail": self._describe(self._artifact(item["requestId"]))} for item in self._requests()]
        return rows + [{"id": f"file:{name}", "title": name, "status": "saved", "detail": "CSV in the drafts folder"}
                       for name in self._files]

    @Property("QVariantMap", notify=currentChanged)
    def current(self) -> dict[str, Any]:
        item = self._current
        if item is None:
            return {}
        artifact = item["artifact"] or {}
        return {"id": item["id"], "title": item["title"], "status": item["status"], "kind": artifact.get("kind", "text"),
                "name": artifact.get("name", ""), "details": item["details"], "columns": item["columns"],
                "canEdit": self._can_edit(), "canEditText": self._can_edit() and bool(
                    artifacts.editable_fields(artifact)), "isRequest": item["source"] == "request",
                "alwaysLabel": item.get("always", "")}

    @Property(bool, notify=currentChanged)
    def isOpen(self) -> bool:
        return self._current is not None

    @Property(QObject, constant=True)
    def items(self) -> ArtifactItemsModel:
        return self._items

    @Property(str, notify=selectionChanged)
    def selectionLabel(self) -> str:
        artifact = self._current["artifact"] if self._current is not None else None
        if not artifact or not artifact["items"]:
            return ""
        total = len(artifact["items"])
        kept = total - len(self._items.left_out)
        edited = len(set(self._items.edits) - self._items.left_out)
        label = artifacts.unit(artifact, total) if kept == total else f"{kept} of {artifacts.unit(artifact, total)}"
        return label + (f" · {edited} edited" if edited else "")

    @Property(bool, notify=selectionChanged)
    def hasChanges(self) -> bool:
        return bool(self._changes())

    @Property(bool, notify=selectionChanged)
    def allIncluded(self) -> bool:
        return not self._items.left_out

    # -- Opening -----------------------------------------------------------

    @Slot(str)
    def open(self, entry_id: str) -> None:
        if entry_id.startswith("file:"):
            self._open_file(entry_id.removeprefix("file:"))
            return
        request = next((item for item in self._requests() if item["requestId"] == entry_id), None)
        if request is not None:
            artifact = self._artifact(entry_id)
            self._show({"id": entry_id, "title": request["title"], "status": request["status"], "source": "request",
                        "details": self._notes(request["details"], artifact), "artifact": artifact,
                        "tool": request["tool"], "always": request.get("alwaysLabel", "")})

    @Slot(str, str)
    def openText(self, title: str, text: str) -> None:
        """Show text that needs no answer, such as the diff a finished code edit applied."""
        self._show({"id": "text", "title": title, "status": "", "source": "text", "details": text, "artifact": None,
                    "tool": ""})

    @Slot()
    def close(self) -> None:
        self._current = None
        self._items.show(None, {"left_out": set(), "edits": {}})
        self.currentChanged.emit()
        self.selectionChanged.emit()

    def _show(self, item: dict[str, Any]) -> None:
        artifact = item["artifact"]
        item["columns"] = self._columns(artifact) if artifact and artifact["kind"] == "table" else []
        self._current = item
        self._items.show(artifact, self._drafts.setdefault(item["id"], {"left_out": set(), "edits": {}}))
        self.currentChanged.emit()
        self.selectionChanged.emit()
        if self._app_state is not None:
            self._app_state.showWorkspaceTab(TAB)

    def _open_file(self, name: str) -> None:
        try:
            data = (self._drafts_folder / name).read_bytes()
            table = read_table(self._drafts_folder, name)
        except (JarvisError, ToolError, OSError) as exc:
            self._banner(str(exc), "warning")
            self._files = [item for item in self._files if item != name]
            self.entriesChanged.emit()
            return
        # Two columns with one name cannot be told apart, so saving such a file would lose one.
        unique = len(set(table.header)) == len(table.header)
        self._drafts.pop(f"file:{name}", None)
        self._show({"id": f"file:{name}", "title": name, "status": "saved" if unique else "read only",
                    "source": "file", "details": "", "tool": "", "digest": hashlib.sha256(data).hexdigest(),
                    "artifact": artifacts.table(name, table.header, table.rows, editable=unique)})

    @property
    def _drafts_folder(self) -> Path:
        return Path(draft_root(self._context.config))

    # -- Changing ----------------------------------------------------------

    @Slot(int, bool)
    def setIncluded(self, row: int, included: bool) -> None:
        if not self._can_edit() or not 0 <= row < self._items.rowCount():
            return
        (self._items.left_out.discard if included else self._items.left_out.add)(row)
        self._items.changed(row, "included")
        self.selectionChanged.emit()

    @Slot(bool)
    def setAllIncluded(self, included: bool) -> None:
        if self._can_edit():
            self._items.left_out.clear()
            if not included:
                self._items.left_out.update(range(self._items.rowCount()))
            self._items.all_changed()
            self.selectionChanged.emit()

    @Slot(int, str, str)
    def editField(self, row: int, field: str, value: str) -> None:
        if not self._can_edit() or not 0 <= row < self._items.rowCount():
            return
        artifact = self._current["artifact"]
        if field not in artifacts.editable_fields(artifact):
            return
        edits = self._items.edits.setdefault(row, {})
        if value == as_shown(artifact["items"][row][field]):
            edits.pop(field, None)
        else:
            edits[field] = value
        if not edits:
            del self._items.edits[row]
        # The editor already shows the new text, so the fields role stays quiet and the cursor stays put.
        self._items.changed(row, "edited", "diffText", "stats")
        self.selectionChanged.emit()

    @Slot(int, bool)
    def setEditing(self, row: int, editing: bool) -> None:
        if 0 <= row < self._items.rowCount():
            (self._items.editing.add if editing else self._items.editing.discard)(row)
            self._items.changed(row, "editing", "fields", "diffText", "stats")

    @Slot()
    def reset(self) -> None:
        self._items.left_out.clear()
        self._items.edits.clear()
        self._items.all_changed()
        self.selectionChanged.emit()

    def _changes(self) -> dict[str, Any] | None:
        left_out = self._items.left_out
        edits = {str(row): dict(fields) for row, fields in self._items.edits.items() if row not in left_out}
        return {"left_out": sorted(left_out), "edits": edits} if left_out or edits else None

    def _can_edit(self) -> bool:
        item = self._current
        if item is None or item["artifact"] is None:
            return False
        return item["status"] == ("pending" if item["source"] == "request" else "saved")

    # -- Answering ---------------------------------------------------------

    @Slot()
    def approve(self) -> None:
        item, changes = self._current, self._changes()
        if item is None or item["source"] != "request" or item["status"] != "pending":
            return
        if item["artifact"] is not None:
            try:
                artifacts.revise(item["artifact"], changes)
            except ToolError as exc:
                self._banner(str(exc), "warning")
                return
        self._workspace_vm.answer_request(item["id"], True, changes)

    @Slot()
    def approveAlways(self) -> None:
        """Approve, and let the coding agent do the same kind of action for the rest of its session."""
        item = self._current
        if item is not None and item.get("always") and item["status"] == "pending":
            self._workspace_vm.answer_request(item["id"], True, {"always": True})

    @Slot()
    def reject(self) -> None:
        if self._current is not None and self._current["source"] == "request":
            self._workspace_vm.answer_request(self._current["id"], False)

    @Slot()
    def saveFile(self) -> None:
        item, changes = self._current, self._changes()
        if item is None or item["source"] != "file" or not changes:
            return
        artifact = item["artifact"]
        try:
            rows = artifacts.revise_rows(artifact, artifact["items"], changes)
            data = (self._drafts_folder / item["title"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != item["digest"]:
                raise ToolError("stale", f"{item['title']} changed since you opened it. Open it again to edit it.")
            write_table(self._drafts_folder, item["title"], artifact["columns"], rows, overwrite=True)
        except (JarvisError, ToolError, OSError) as exc:
            self._banner(str(exc), "warning")
            return
        self._banner(f"Saved {item['title']}", "info")
        self._open_file(item["title"])

    # -- Following the rest of the window ----------------------------------

    def _requests(self) -> list[dict[str, Any]]:
        return self._workspace_vm.approvals if self._workspace_vm is not None else []

    def _artifact(self, request_id: str) -> dict[str, Any] | None:
        return self._workspace_vm.request_artifacts.get(request_id)

    def _on_approvals_changed(self) -> None:
        known = {item["requestId"]: item["status"] for item in self._requests()}
        self._drafts = {key: value for key, value in self._drafts.items() if key in known or key.startswith("file:")}
        if self._current is not None and self._current["source"] == "request":
            status = known.get(self._current["id"])
            if status is None:
                self.close()
            elif status != self._current["status"]:
                self._current["status"] = status
                self._items.editing.clear()
                self._items.all_changed()
                self.currentChanged.emit()
        self.entriesChanged.emit()

    def _on_request_arrived(self, request_id: str, turn_id: str) -> None:
        """Open a new request, unless the user is still working on another one."""
        shown_in_chat = self._chat_vm is not None and self._chat_vm.transcriptModel.row_for_turn(turn_id) >= 0
        if self._artifact(request_id) is None and shown_in_chat:
            return  # The chat card has everything needed to answer it.
        if self._current is not None and (self._current["status"] == "pending" or self._current["source"] == "file"
                                          and self._changes()):
            return
        self.open(request_id)

    def _on_code_edit_changed(self) -> None:
        active = self._workspace_vm.codeEditActive
        if self._code_active and not active and self._current is not None \
                and self._current["tool"] == "workspace_apply" and self._current["status"] != "pending":
            self.close()  # The result is on the first page.
        self._code_active = active

    @Slot(object)
    def _on_run_completed(self, event: Any) -> None:
        receipt = getattr(event, "result", None)
        if not isinstance(receipt, Receipt) or receipt.tool not in TABLE_TOOLS or not receipt.target:
            return
        name = Path(receipt.target).name
        if Path(name).suffix.lower() != ".csv" or not (self._drafts_folder / name).is_file():
            return
        self._files = [name, *(item for item in self._files if item != name)][:20]
        self.entriesChanged.emit()
        if self._current is None or self._current["source"] != "file" and self._current["status"] != "pending":
            self._open_file(name)

    # -- Helpers -----------------------------------------------------------

    @staticmethod
    def _describe(artifact: dict[str, Any] | None) -> str:
        return artifacts.unit(artifact, len(artifact["items"])) if artifact else ""

    @staticmethod
    def _notes(details: str, artifact: dict[str, Any] | None) -> str:
        """All of a request's text, or with an artifact only what that does not show, such as why approval is needed."""
        if artifact is None:
            return details
        return artifact.get("note") or details.partition("\n\n")[0].strip()

    @staticmethod
    def _columns(artifact: dict[str, Any]) -> list[dict[str, Any]]:
        """Column names with a width that fits the first rows."""
        sample = artifact["items"][:100]
        return [{"name": column, "width": max(70, min(280, 26 + 7 * max(
            [len(column), *(len(row[column]) for row in sample)])))} for column in artifact["columns"]]

    def _banner(self, text: str, tone: str) -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, tone)
