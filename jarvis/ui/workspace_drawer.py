"""Context-sensitive secondary workspace drawer backed by QStackedWidget.

Provides clean placeholder panels for the six workbench slots (sources,
artifacts, tasks, diffs, knowledge, diagnostics) that Prompts 5-9 replace via
`set_panel(tab_key, widget)` without rewriting the shell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from PySide6.QtCore import QSize, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .icons import make_themed_icon
from .layout_state import MIN_WORKSPACE_WIDTH, WORKSPACE_TAB_KEYS
from .primitives import IconButton, JarvisEmptyState, JarvisLabel, JarvisTextEdit
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens
from .turn_elements import ArtifactCard, CitationItem, ImageAttachment, ProposedFileChange


@dataclass(frozen=True)
class WorkspaceTabSpec:
    key: str
    label: str
    icon_name: str
    empty_title: str
    empty_description: str


WORKSPACE_TAB_SPECS: tuple[WorkspaceTabSpec, ...] = (
    WorkspaceTabSpec(
        key="sources",
        label="Sources",
        icon_name="sources",
        empty_title="No sources attached",
        empty_description="Citations, web references, and grounded document passages for the active conversation will appear here.",
    ),
    WorkspaceTabSpec(
        key="artifacts",
        label="Artifacts",
        icon_name="artifacts",
        empty_title="No artifacts yet",
        empty_description="Generated files, exported specifications, and saved outputs from this project will appear here.",
    ),
    WorkspaceTabSpec(
        key="tasks",
        label="Tasks",
        icon_name="tasks",
        empty_title="No task details loaded",
        empty_description="Objective state, constraints, and sprint progress for the active conversation will appear here.",
    ),
    WorkspaceTabSpec(
        key="diffs",
        label="Diffs",
        icon_name="diffs",
        empty_title="No workspace diffs",
        empty_description="Proposed code edits, unified diffs, and verification results will appear here.",
    ),
    WorkspaceTabSpec(
        key="knowledge",
        label="Knowledge",
        icon_name="knowledge",
        empty_title="Knowledge panel ready",
        empty_description="Indexed local folders, sync status, and searchable project notes will appear here.",
    ),
    WorkspaceTabSpec(
        key="diagnostics",
        label="Diagnostics",
        icon_name="diagnostics",
        empty_title="Diagnostics ready",
        empty_description="Runtime status, tool receipts, and structured error records will appear here.",
    ),
)

_SPEC_BY_KEY: dict[str, WorkspaceTabSpec] = {spec.key: spec for spec in WORKSPACE_TAB_SPECS}


class WorkspaceTabButton(QPushButton):
    """Tab button inside SecondaryWorkspaceDrawer exposed as UIA PageTab."""


class SecondaryWorkspaceDrawer(QFrame):
    """Context-sensitive right-hand workbench drawer with a QStackedWidget."""

    tab_changed = Signal(str)
    close_requested = Signal()

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        initial_tab: str = WORKSPACE_TAB_KEYS[0],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._active_tab = initial_tab if initial_tab in _SPEC_BY_KEY else WORKSPACE_TAB_KEYS[0]
        self._tab_buttons: dict[str, QPushButton] = {}
        self._panels: dict[str, QWidget] = {}
        self._inspectors: dict[str, tuple[JarvisLabel, JarvisLabel, JarvisTextEdit]] = {}
        self._current_artifact: ArtifactCard | None = None
        self._current_source: CitationItem | None = None
        self._current_diff_text: str = ""

        self.setProperty("shellSurface", "workspace")
        self.setMinimumWidth(MIN_WORKSPACE_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Secondary workspace drawer")
        self.setAccessibleDescription(
            "Context-sensitive workspace with tabs for sources, artifacts, tasks, diffs, knowledge, and diagnostics."
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header row: active tab title + close button.
        header = QWidget(self)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 10, 8, 8)
        header_layout.setSpacing(8)

        self.title_label = JarvisLabel(
            _SPEC_BY_KEY[self._active_tab].label,
            role="section",
            accessible_name="Workspace panel title",
            parent=header,
        )
        header_layout.addWidget(self.title_label, 1)

        self.close_button = IconButton(
            "close",
            accessible_name="Close workspace drawer",
            accessible_description="Hide the secondary workspace drawer",
            tooltip="Close workspace drawer (Ctrl+E)",
            theme_manager=theme_manager,
            parent=header,
        )
        self.close_button.clicked.connect(self.close_requested.emit)
        header_layout.addWidget(self.close_button)
        root.addWidget(header)

        # Horizontally scrollable tab strip so all 6 tabs stay accessible even at narrow widths / 150% DPI.
        self._tab_scroll = QScrollArea(self)
        self._tab_scroll.setWidgetResizable(True)
        self._tab_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._tab_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._tab_scroll.setMinimumHeight(40)
        self._tab_scroll.setMaximumHeight(54)
        self._tab_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tab_scroll = self._tab_scroll

        tab_strip = QWidget(tab_scroll)
        tab_layout = QHBoxLayout(tab_strip)
        tab_layout.setContentsMargins(10, 2, 10, 6)
        tab_layout.setSpacing(4)

        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self.stack = QStackedWidget(self)
        self.stack.setAccessibleName("Workspace panels")

        for spec in WORKSPACE_TAB_SPECS:
            btn = WorkspaceTabButton(spec.label, tab_strip)
            btn.setProperty("jarvisRole", "tabButton")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setIconSize(QSize(14, 14))
            btn.setAccessibleName(f"{spec.label} tab")
            btn.setAccessibleDescription(f"Show the {spec.label.lower()} workspace panel")
            btn.clicked.connect(lambda _checked=False, k=spec.key: self.set_active_tab(k))
            self._tab_group.addButton(btn)
            self._tab_buttons[spec.key] = btn
            tab_layout.addWidget(btn)

            placeholder = self._build_placeholder(spec)
            self._panels[spec.key] = placeholder
            self.stack.addWidget(placeholder)

        tab_layout.addStretch(1)
        tab_scroll.setWidget(tab_strip)
        root.addWidget(tab_scroll)

        divider = QFrame(self)
        divider.setProperty("divider", "horizontal")
        root.addWidget(divider)

        root.addWidget(self.stack, 1)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(self._theme_manager.tokens if self._theme_manager else LIGHT_THEME)

        self.set_active_tab(self._active_tab, emit_signal=False)
        repolish(self)

    def _build_placeholder(self, spec: WorkspaceTabSpec) -> QWidget:
        container = QWidget(self.stack)
        container.setObjectName(f"workspace_placeholder_{spec.key}")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        empty = JarvisEmptyState(
            spec.empty_title,
            spec.empty_description,
            icon_name=spec.icon_name,
            theme_manager=self._theme_manager,
            accessible_name=f"{spec.label} placeholder",
            parent=container,
        )
        layout.addWidget(empty, 1)
        return container

    def tab_keys(self) -> tuple[str, ...]:
        return WORKSPACE_TAB_KEYS

    def active_tab(self) -> str:
        return self._active_tab

    def panel_for(self, tab_key: str) -> QWidget:
        if tab_key not in self._panels:
            raise KeyError(f"Unknown workspace tab: {tab_key!r}")
        return self._panels[tab_key]

    def set_panel(self, tab_key: str, widget: QWidget) -> None:
        """Replace the widget inside a named workbench slot (used by Prompts 5-9)."""
        if tab_key not in self._panels:
            raise KeyError(f"Unknown workspace tab: {tab_key!r}")
        old = self._panels[tab_key]
        idx = self.stack.indexOf(old)
        self.stack.removeWidget(old)
        old.deleteLater()
        self.stack.insertWidget(idx, widget)
        self._panels[tab_key] = widget
        if self._active_tab == tab_key:
            self.stack.setCurrentWidget(widget)

    @Slot(str)
    def set_active_tab(self, tab_key: str, *, emit_signal: bool = True) -> None:
        if tab_key not in self._panels:
            raise KeyError(f"Unknown workspace tab: {tab_key!r}")
        changed = tab_key != self._active_tab
        self._active_tab = tab_key
        spec = _SPEC_BY_KEY[tab_key]
        self.title_label.setText(spec.label)
        btn = self._tab_buttons[tab_key]
        btn.setChecked(True)
        self._tab_scroll.ensureWidgetVisible(btn)
        self.stack.setCurrentWidget(self._panels[tab_key])
        if changed and emit_signal:
            self.tab_changed.emit(tab_key)

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        for spec in WORKSPACE_TAB_SPECS:
            btn = self._tab_buttons[spec.key]
            btn.setIcon(make_themed_icon(spec.icon_name, tokens, role="default"))

    # ------------------------------------------------------------------
    # Rich turn element inspection helpers (Step 5B)
    # ------------------------------------------------------------------
    def _ensure_inspector(self, tab_key: str, *, mono: bool = False) -> tuple[JarvisLabel, JarvisLabel, JarvisTextEdit]:
        if tab_key in self._inspectors:
            return self._inspectors[tab_key]
        container = QWidget(self.stack)
        container.setObjectName(f"workspace_inspector_{tab_key}")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        title = JarvisLabel("", role="section", parent=container)
        meta = JarvisLabel("", role="caption", parent=container)
        body = JarvisTextEdit(
            role="mono" if mono else "prose",
            placeholder="",
            accessible_name=f"{tab_key} inspector content",
            theme_manager=self._theme_manager,
            parent=container,
        )
        body.setReadOnly(True)
        layout.addWidget(title)
        layout.addWidget(meta)
        layout.addWidget(body, 1)

        self.set_panel(tab_key, container)
        widgets = (title, meta, body)
        self._inspectors[tab_key] = widgets
        return widgets

    @property
    def current_artifact(self) -> ArtifactCard | None:
        return self._current_artifact

    @property
    def current_source(self) -> CitationItem | None:
        return self._current_source

    @property
    def current_diff_text(self) -> str:
        return self._current_diff_text

    def show_artifact(
        self,
        artifact: ArtifactCard,
        *,
        turn_id: str = "",
        tool_source: str = "conversation",
        task_id: int | None = None,
        project: str = "",
    ) -> None:
        self._current_artifact = artifact
        tab_key = artifact.tab_key if artifact.tab_key in self._panels else "artifacts"
        panel = self._panels.get(tab_key)
        if panel is not None and hasattr(panel, "open_artifact_card"):
            panel.open_artifact_card(
                artifact,
                turn_id=turn_id,
                tool_source=tool_source,
                task_id=task_id,
                project=project,
            )
            self.set_active_tab(tab_key)
            return
        title, meta, body = self._ensure_inspector(tab_key, mono=(artifact.kind in ("code", "diff", "screen_audit")))
        title.setText(artifact.title)
        meta_parts = [p for p in (artifact.kind, artifact.path, artifact.summary) if p]
        meta.setText(" · ".join(meta_parts))
        content = artifact.content
        if not content and artifact.path:
            p = Path(artifact.path)
            if p.is_file():
                try:
                    content = p.read_text(encoding="utf-8", errors="replace")[:65536]
                except OSError:
                    content = ""
        body.setPlainText(content or artifact.summary or artifact.path or "Artifact ready.")
        self.set_active_tab(tab_key)

    def show_source(self, citation: CitationItem) -> None:
        self._current_source = citation
        title, meta, body = self._ensure_inspector("sources", mono=False)
        title.setText(citation.label)
        kind = "Local document" if citation.is_local else "Web source"
        meta.setText(f"{kind} · {citation.location}" if citation.location else kind)
        lines = [f"Target: {citation.target}"]
        if citation.location:
            lines.append(f"Location: {citation.location}")
        body.setPlainText("\n".join(lines))
        self.set_active_tab("sources")

    def show_image(
        self,
        attachment: ImageAttachment,
        *,
        turn_id: str = "",
        tool_source: str = "screen_review",
        task_id: int | None = None,
        project: str = "",
    ) -> None:
        panel = self._panels.get("artifacts")
        if panel is not None and hasattr(panel, "open_image"):
            panel.open_image(
                attachment,
                turn_id=turn_id,
                tool_source=tool_source,
                task_id=task_id,
                project=project,
            )
            self.set_active_tab("artifacts")
            return
        title, meta, body = self._ensure_inspector("artifacts", mono=False)
        title.setText(attachment.title or "Image attachment")
        parts = []
        if attachment.is_screenshot:
            parts.append("Screenshot")
        if attachment.width > 0 and attachment.height > 0:
            parts.append(f"{attachment.width} × {attachment.height} px")
        if attachment.caption:
            parts.append(attachment.caption)
        meta.setText(" · ".join(parts))
        details = [p for p in (attachment.path, attachment.regions_summary, attachment.caption) if p]
        body.setPlainText("\n".join(details) or "Image attachment preview.")
        self.set_active_tab("artifacts")

    def show_diff(
        self,
        payload: Sequence[ProposedFileChange] | str,
        title_text: str = "Proposed File Changes",
        *,
        before: str = "",
        after: str = "",
    ) -> None:
        if isinstance(payload, str):
            diff_text = payload
            meta_text = "Unified diff"
        else:
            changes = list(payload)
            diff_text = "\n\n".join(ch.diff_text for ch in changes if ch.diff_text)
            total_add = sum(ch.added_lines for ch in changes)
            total_del = sum(ch.removed_lines for ch in changes)
            noun = "file" if len(changes) == 1 else "files"
            meta_text = f"{len(changes)} {noun} · +{total_add} -{total_del}"
        self._current_diff_text = diff_text

        panel = self._panels.get("diffs")
        if panel is not None and hasattr(panel, "set_unified_diff"):
            if before or after:
                panel.set_texts(before, after, title=title_text)
            else:
                panel.set_unified_diff(diff_text, title=title_text)
            self.set_active_tab("diffs")
            return

        title, meta, body = self._ensure_inspector("diffs", mono=True)
        title.setText(title_text)
        meta.setText(meta_text)
        body.setPlainText(diff_text or "No diff details available.")
        self.set_active_tab("diffs")

    def show_task(self, task: dict[str, Any]) -> None:
        title, meta, body = self._ensure_inspector("tasks", mono=False)
        goal = str(task.get("goal") or "Task")
        role = str(task.get("role") or "admin")
        status = str(task.get("status") or "active")
        title.setText(goal)
        meta.setText(f"Role: {role} · Status: {status}")
        state = task.get("state") or {}
        lines: list[str] = []
        for heading, field in (
            ("Constraints", "constraints"),
            ("Facts", "facts"),
            ("Artifacts", "artifacts"),
            ("Pending questions", "pending_questions"),
        ):
            values = state.get(field) or []
            if values:
                lines.append(f"{heading}:")
                lines.extend(f"  • {val}" for val in values)
                lines.append("")
        pending_action = state.get("pending_action")
        if pending_action:
            lines.append(f"Pending action: {pending_action}")
        body.setPlainText("\n".join(lines).strip() or "No recorded task state yet.")
        self.set_active_tab("tasks")

    def show_knowledge_passage(self, hit: dict[str, Any]) -> None:
        panel = self._panels.get("knowledge")
        if panel is not None and hasattr(panel, "show_knowledge_passage"):
            panel.show_knowledge_passage(hit)
            self.set_active_tab("knowledge")
            return
        title, meta, body = self._ensure_inspector("knowledge", mono=False)
        path = str(hit.get("path") or "")
        heading = str(hit.get("heading") or Path(path).stem or "Knowledge Passage")
        location = hit.get("location") or f"lines {hit.get('first_line', 1)}–{hit.get('last_line', 1)}"
        title.setText(heading)
        meta.setText(f"{path} · {location}" if path else str(location))
        body.setPlainText(str(hit.get("body") or "No passage content."))
        self.set_active_tab("knowledge")
