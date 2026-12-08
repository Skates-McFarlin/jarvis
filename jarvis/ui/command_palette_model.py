"""Dynamic command palette registry, fuzzy matcher, and virtualized list model.

All tools, permissions, app-interaction commands, conversations, knowledge hits,
projects, artifacts, and shell actions are sourced dynamically from the live
Jarvis runtime objects (`ToolFlow`, `TOOLS`, `AppInteraction`, `Workspace`,
`Knowledge`, `State`, `LayoutMode`, `WORKSPACE_TAB_SPECS`, `ThemeMode`) with
zero duplicate hardcoded command tables.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt

from .. import app_interaction as app_interaction_mod
from ..config import Config, JarvisError
from ..knowledge import Knowledge
from ..state import State
from ..tool_flow import ToolFlow
from ..tool_schema import TOOLS, ToolSpec
from ..workspace import WORKSPACE_TOOLS
from .history_model import ROLE_LABELS, STATUS_LABELS
from .layout_state import LayoutMode
from .tokens import ThemeMode
from .workspace_drawer import WORKSPACE_TAB_SPECS


@dataclass(frozen=True)
class PaletteItem:
    """Single actionable row in the universal command palette."""

    key: str
    title: str
    subtitle: str
    category: str
    icon_name: str
    action_kind: str
    badge: str = ""
    badge_tone: str = "neutral"
    shortcut: str = ""
    keywords: tuple[str, ...] = ()
    enabled: bool = True
    payload: Any = None
    priority: int = 0

    def search_fields(self) -> tuple[str, str, str, str]:
        return (
            self.title,
            self.subtitle,
            self.category,
            " ".join(self.keywords),
        )


def _subsequence_score(needle: str, haystack: str) -> int | None:
    """Score a case-insensitive subsequence match; returns None if not matched."""
    if not needle:
        return 0
    h_len = len(haystack)
    n_len = len(needle)
    if n_len > h_len:
        return None

    # Fast exact / prefix / substring checks first.
    if haystack == needle:
        return 1000
    if haystack.startswith(needle):
        return 850 - min(100, h_len - n_len)
    sub_idx = haystack.find(needle)
    if sub_idx >= 0:
        boundary_bonus = 60 if (sub_idx == 0 or haystack[sub_idx - 1] in " _-./:·") else 0
        return 680 + boundary_bonus - min(120, sub_idx * 2) - min(80, h_len - n_len)

    # Ordered fuzzy subsequence scoring with consecutive + word-boundary bonuses.
    score = 300
    h_idx = 0
    prev_match = -2
    for ch in needle:
        found = haystack.find(ch, h_idx)
        if found < 0:
            return None
        if found == prev_match + 1:
            score += 24
        elif found == 0 or haystack[found - 1] in " _-./:·":
            score += 18
        else:
            score -= min(8, found - max(0, prev_match))
        prev_match = found
        h_idx = found + 1
    score -= min(60, h_len - n_len)
    return max(1, score)


def score_palette_item(query: str, item: PaletteItem) -> int | None:
    """Return a relevance score for *item* against *query*, or None if no match.

    Supports multi-word queries where every whitespace-delimited token must match
    at least one field (title, subtitle, category, or keywords).
    """
    cleaned = query.strip().casefold()
    if not cleaned:
        return 100 + item.priority

    title_l, subtitle_l, category_l, keywords_l = (f.casefold() for f in item.search_fields())
    tokens = cleaned.split()

    total_score = item.priority
    for token in tokens:
        best: int | None = None
        for field_text, weight in (
            (title_l, 1.0),
            (category_l, 0.72),
            (keywords_l, 0.68),
            (subtitle_l, 0.58),
        ):
            if not field_text:
                continue
            raw = _subsequence_score(token, field_text)
            if raw is not None:
                weighted = int(raw * weight)
                if best is None or weighted > best:
                    best = weighted
        if best is None:
            return None
        total_score += best

    # Bonus if the full query string matches the title directly.
    if len(tokens) > 1:
        full_title = _subsequence_score(cleaned, title_l)
        if full_title is not None:
            total_score += full_title // 2

    if not item.enabled:
        total_score -= 120
    return total_score


def filter_palette_items(query: str, items: Sequence[PaletteItem], *, limit: int = 80) -> list[PaletteItem]:
    """Filter and rank *items* by fuzzy relevance to *query*."""
    scored: list[tuple[int, int, PaletteItem]] = []
    for idx, item in enumerate(items):
        s = score_palette_item(query, item)
        if s is not None:
            scored.append((s, -idx, item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in scored[:limit]]


def _humanize_identifier(name: str) -> str:
    return name.replace("_", " ").replace("-", " ").strip().title()


def _tool_permission_badge(
    name: str,
    spec: ToolSpec,
    *,
    enabled_tools: set[str],
    allowed_tools: set[str],
) -> tuple[str, str, bool]:
    """Derive live badge label, tone, and enabled state from ToolFlow + ToolSpec."""
    if spec.managed:
        if name.startswith("workspace_"):
            return "Workspace", "accent", True
        return "Managed", "accent", True
    if name not in enabled_tools:
        return "Disabled", "neutral", False
    if name not in allowed_tools:
        return "Restricted", "warning", False
    if spec.writes or spec.explicit:
        return "Approval", "warning", True
    return "Allowed", "success", True


class PaletteRegistry:
    """Dynamically aggregates live command palette items from Jarvis runtime registries."""

    def __init__(
        self,
        *,
        config_provider: Callable[[], Config],
        state_provider: Callable[[], State],
        active_task_id_provider: Callable[[], int | None],
        tool_flow_provider: Callable[[], ToolFlow | None] | None = None,
        app_interaction_cls_provider: Callable[[], type] | None = None,
        shell_actions_provider: Callable[[], Iterable[PaletteItem]] | None = None,
        model_registry_provider: Callable[[], Any | None] | None = None,
    ) -> None:
        self._config_provider = config_provider
        self._state_provider = state_provider
        self._active_task_id_provider = active_task_id_provider
        self._tool_flow_provider = tool_flow_provider
        self._app_interaction_cls_provider = app_interaction_cls_provider
        self._shell_actions_provider = shell_actions_provider
        self._model_registry_provider = model_registry_provider
        self._knowledge_cache: tuple[tuple[Path, str], Knowledge] | None = None

    def _get_knowledge(self, state: State) -> Knowledge:
        key = (state.path, state.project)
        if self._knowledge_cache is not None and self._knowledge_cache[0] == key:
            return self._knowledge_cache[1]
        knowledge = Knowledge(state)
        self._knowledge_cache = (key, knowledge)
        return knowledge

    def _active_role(self, state: State) -> str:
        task_id = self._active_task_id_provider()
        if task_id is not None:
            try:
                return str(state.status(task_id).get("role") or "admin")
            except JarvisError:
                pass
        return "admin"

    def _resolve_tool_flow(self, config: Config, state: State) -> ToolFlow | None:
        if self._tool_flow_provider is not None:
            provided = self._tool_flow_provider()
            if provided is not None:
                return provided
        try:
            return ToolFlow(config, state, None)
        except JarvisError:
            return None

    def collect_items(self, query: str = "") -> list[PaletteItem]:
        """Collect all live items for the current state and query."""
        config = self._config_provider()
        state = self._state_provider()
        items: list[PaletteItem] = []

        # 1. Shell-registered application commands (dynamic provider from shell).
        if self._shell_actions_provider is not None:
            items.extend(self._shell_actions_provider())

        # 2. Layout modes dynamically from LayoutMode enum.
        for mode in LayoutMode:
            items.append(
                PaletteItem(
                    key=f"layout:{mode.value}",
                    title=f"Layout: {mode.label}",
                    subtitle=f"Switch window layout to {mode.label}",
                    category="Command",
                    icon_name="sidebar",
                    action_kind="layout_mode",
                    shortcut=mode.shortcut,
                    keywords=("layout", "mode", "view", mode.short_label.lower(), mode.value),
                    payload=mode,
                    priority=12,
                )
            )

        # 3. Workspace drawer tabs dynamically from WORKSPACE_TAB_SPECS.
        for spec in WORKSPACE_TAB_SPECS:
            items.append(
                PaletteItem(
                    key=f"workspace_tab:{spec.key}",
                    title=f"Inspect {spec.label}",
                    subtitle=spec.empty_description,
                    category="Workspace" if spec.key != "tasks" else "Task",
                    icon_name=spec.icon_name,
                    action_kind="workspace_tab",
                    keywords=("drawer", "panel", "inspect", spec.key, spec.label.lower()),
                    payload=spec.key,
                    priority=14 if spec.key in ("tasks", "artifacts") else 10,
                )
            )

        # 4. Theme modes dynamically from ThemeMode enum.
        for theme_mode in ThemeMode:
            label = _humanize_identifier(theme_mode.value)
            items.append(
                PaletteItem(
                    key=f"theme:{theme_mode.value}",
                    title=f"Theme: {label}",
                    subtitle=f"Switch appearance to {label} mode",
                    category="Settings",
                    icon_name="contrast" if theme_mode == ThemeMode.HIGH_CONTRAST else (
                        "moon" if theme_mode == ThemeMode.DARK else "sun"
                    ),
                    action_kind="theme_mode",
                    keywords=("theme", "appearance", "color", "settings", theme_mode.value),
                    payload=theme_mode,
                    priority=8,
                )
            )

        # 5. Projects dynamically from State.list_projects().
        current_project = state.project
        try:
            projects = state.list_projects()
        except JarvisError:
            projects = [current_project]
        if current_project not in projects:
            projects.append(current_project)
        for project_name in projects:
            is_current = project_name == current_project
            items.append(
                PaletteItem(
                    key=f"project:{project_name}",
                    title=f"Switch Project: {project_name}",
                    subtitle="Current active project" if is_current else f"Switch workspace to project {project_name}",
                    category="Project",
                    icon_name="folder",
                    action_kind="switch_project",
                    badge="Active" if is_current else "Switch",
                    badge_tone="accent" if is_current else "neutral",
                    keywords=("project", "switch", "workspace", project_name),
                    payload=project_name,
                    priority=16 if not is_current else 6,
                )
            )

        # 5b. Registered local models dynamically from ModelRegistry.
        registry = self._model_registry_provider() if self._model_registry_provider is not None else None
        if registry is not None:
            active_model_id = registry.active_model_id
            for profile in registry.list_profiles():
                is_active = profile.id == active_model_id
                caps = profile.effective_capabilities()
                cap_parts = []
                if caps.vision:
                    cap_parts.append("Vision")
                if caps.audio:
                    cap_parts.append("Audio")
                if caps.tool_calling:
                    cap_parts.append("Tools")
                if caps.thinking_mode:
                    cap_parts.append("Thinking")
                if not cap_parts:
                    cap_parts.append("Text")
                arch_label = "MoE" if profile.is_moe else "Dense"
                subtitle = f"{arch_label} · {', '.join(cap_parts)} · {profile.tuning.context_length} ctx"
                if is_active:
                    subtitle = f"Current active model · {subtitle}"
                items.append(
                    PaletteItem(
                        key=f"model:{profile.id}",
                        title=f"Switch Model: {profile.name}",
                        subtitle=subtitle,
                        category="Model",
                        icon_name="sparkles",
                        action_kind="switch_model",
                        badge="Active" if is_active else arch_label,
                        badge_tone="accent" if is_active else "neutral",
                        keywords=(
                            "model",
                            "switch",
                            "llm",
                            "gguf",
                            profile.id,
                            profile.name.lower(),
                            profile.architecture,
                            *(p.lower() for p in cap_parts),
                        ),
                        payload=profile.id,
                        priority=19 if not is_active else 9,
                    )
                )

        # 6. Conversations, Artifacts, and Task Inspection from State (single query with state JSON).
        tasks: list[dict[str, Any]] = []
        try:
            with state.transaction("BEGIN") as db:
                rows = db.execute(
                    "SELECT id, role, goal, status, state FROM tasks WHERE project=? ORDER BY id DESC",
                    (state.project,),
                ).fetchall()
                for row in rows:
                    entry = dict(row)
                    raw_state = entry.get("state")
                    try:
                        entry["state"] = json.loads(raw_state) if isinstance(raw_state, str) and raw_state else {}
                    except ValueError:
                        entry["state"] = {}
                    tasks.append(entry)
        except Exception:
            try:
                tasks = state.list_tasks()
            except JarvisError:
                tasks = []

        seen_artifacts: set[str] = set()
        active_task_id = self._active_task_id_provider()
        for task in tasks:
            tid = int(task["id"])
            goal = str(task.get("goal") or "Untitled conversation")
            role_raw = str(task.get("role") or "admin")
            status_raw = str(task.get("status") or "active")
            role_label = ROLE_LABELS.get(role_raw, role_raw)
            status_label = STATUS_LABELS.get(status_raw, status_raw)
            tone = "success" if status_raw == "completed" else ("accent" if status_raw == "active" else "neutral")

            items.append(
                PaletteItem(
                    key=f"conversation:{tid}",
                    title=goal,
                    subtitle=f"{role_label} · {status_label}",
                    category="Conversation",
                    icon_name="sparkle",
                    action_kind="open_conversation",
                    badge="Current" if tid == active_task_id else status_label,
                    badge_tone="accent" if tid == active_task_id else tone,
                    keywords=("conversation", "chat", "history", role_label.lower(), status_label.lower()),
                    payload=tid,
                    priority=22 if tid == active_task_id else 18,
                )
            )

            items.append(
                PaletteItem(
                    key=f"task_inspect:{tid}",
                    title=f"Inspect Task: {goal}",
                    subtitle=f"View objective state, constraints, and facts ({role_label} · {status_label})",
                    category="Task",
                    icon_name="tasks",
                    action_kind="inspect_task",
                    badge=status_label,
                    badge_tone=tone,
                    keywords=("task", "inspect", "objective", "state", "constraints", "facts", goal),
                    payload=tid,
                    priority=11,
                )
            )

            task_state = task.get("state") or {}
            for art in task_state.get("artifacts", ()):
                art_str = str(art).strip()
                if not art_str or art_str in seen_artifacts:
                    continue
                seen_artifacts.add(art_str)
                art_name = Path(art_str).name or art_str
                items.append(
                    PaletteItem(
                        key=f"artifact:{tid}:{art_str}",
                        title=art_name,
                        subtitle=f"Artifact from {goal} · {art_str}",
                        category="Artifact",
                        icon_name="artifacts",
                        action_kind="open_artifact",
                        badge="Artifact",
                        badge_tone="accent",
                        keywords=("artifact", "file", "output", art_str, goal),
                        payload={"task_id": tid, "path": art_str, "title": art_name, "goal": goal},
                        priority=15,
                    )
                )

        # 7. Project Knowledge search from Knowledge(state).
        items.extend(self._collect_knowledge_items(state, query))

        # 8. Registered Tools dynamically sourced from ToolFlow + tool_schema.TOOLS.
        items.extend(self._collect_tool_items(config, state))

        # 9. AppInteraction commands dynamically sourced from jarvis.app_interaction.
        items.extend(self._collect_app_interaction_items())

        return items

    def _collect_knowledge_items(self, state: State, query: str) -> list[PaletteItem]:
        results: list[PaletteItem] = []
        try:
            knowledge = self._get_knowledge(state)
            cleaned = query.strip()
            if cleaned:
                with state.transaction("BEGIN") as db:
                    hits = knowledge.search(db, cleaned, limit=8)
                for hit in hits:
                    path = str(hit.get("path") or "")
                    heading = str(hit.get("heading") or Path(path).stem or "Passage")
                    location = hit.get("location") or f"lines {hit.get('first_line', 1)}–{hit.get('last_line', 1)}"
                    snippet = " ".join(str(hit.get("body") or "").split())[:110]
                    results.append(
                        PaletteItem(
                            key=f"knowledge:{hit.get('id')}",
                            title=f"{heading} — {Path(path).name}",
                            subtitle=f"{path} · {location} · {snippet}",
                            category="Knowledge",
                            icon_name="knowledge",
                            action_kind="open_knowledge_hit",
                            badge="Knowledge",
                            badge_tone="accent",
                            keywords=("knowledge", "docs", "document", "search", path, heading),
                            payload=hit,
                            priority=26,
                        )
                    )
            else:
                status = knowledge.status()
                doc_count = int(status.get("document_count") or 0)
                root = status.get("indexed_root") or status.get("selected_root") or "Not configured"
                results.append(
                    PaletteItem(
                        key="knowledge:status",
                        title="Search Project Knowledge",
                        subtitle=f"{doc_count} indexed document(s) · {root}",
                        category="Knowledge",
                        icon_name="knowledge",
                        action_kind="workspace_tab",
                        badge=f"{doc_count} docs",
                        badge_tone="success" if doc_count > 0 else "neutral",
                        keywords=("knowledge", "docs", "index", "sync", "search"),
                        payload="knowledge",
                        priority=13,
                    )
                )
        except Exception:
            # Knowledge table may be uninitialized or unavailable; never block palette.
            pass
        return results

    def _collect_tool_items(self, config: Config, state: State) -> list[PaletteItem]:
        items: list[PaletteItem] = []
        tool_flow = self._resolve_tool_flow(config, state)
        active_role = self._active_role(state)
        enabled_tools = set(tool_flow.enabled) if tool_flow is not None else set()
        allowed_tools = set(tool_flow.allowed(active_role)) if tool_flow is not None else set()

        for tool_name, spec in TOOLS.items():
            badge, tone, is_enabled = _tool_permission_badge(
                tool_name,
                spec,
                enabled_tools=enabled_tools,
                allowed_tools=allowed_tools,
            )
            fields = tuple(spec.schema.model_fields.keys())
            param_hint = f" ({', '.join(fields)})" if fields else ""
            is_workspace = tool_name in WORKSPACE_TOOLS
            items.append(
                PaletteItem(
                    key=f"tool:{tool_name}",
                    title=f"Tool: {_humanize_identifier(tool_name)}",
                    subtitle=f"{spec.description}{param_hint}",
                    category="Tool",
                    icon_name="code" if is_workspace else "tool",
                    action_kind="invoke_workspace_tool" if is_workspace else "invoke_tool",
                    badge=badge,
                    badge_tone=tone,
                    keywords=(
                        "tool",
                        tool_name,
                        tool_name.replace("_", " "),
                        badge.lower(),
                        "workspace" if is_workspace else "action",
                        *fields,
                    ),
                    enabled=is_enabled,
                    payload={
                        "name": tool_name,
                        "spec": spec,
                        "role": active_role,
                        "enabled": tool_name in enabled_tools,
                        "allowed": tool_name in allowed_tools,
                        "fields": fields,
                    },
                    priority=14 if is_enabled else -20,
                )
            )
        return items

    def _collect_app_interaction_items(self) -> list[PaletteItem]:
        """Dynamically source supported AppInteraction workflow commands."""
        cls = (
            self._app_interaction_cls_provider()
            if self._app_interaction_cls_provider is not None
            else app_interaction_mod.AppInteraction
        )
        app_name = getattr(app_interaction_mod, "APP", "Windows App")
        steps = tuple(getattr(app_interaction_mod, "STEPS", ()))
        step_summary = " → ".join(steps[:3]) + ("…" if len(steps) > 3 else "")
        return [
            PaletteItem(
                key=f"app_interaction:{cls.__name__}",
                title=f"App Automation: {app_name}",
                subtitle=f"Approved UI Automation workflow ({len(steps)} steps: {step_summary})",
                category="App Command",
                icon_name="shield",
                action_kind="invoke_app_interaction",
                badge="Approval",
                badge_tone="warning",
                keywords=("app", "automation", "windows", "uia", app_name.lower(), *(s.lower() for s in steps)),
                enabled=True,
                payload={"app_name": app_name, "steps": steps, "cls": cls},
                priority=12,
            )
        ]

    def query(self, text: str, *, limit: int = 80) -> list[PaletteItem]:
        """Collect and fuzzy-filter items for *text*."""
        return filter_palette_items(text, self.collect_items(text), limit=limit)


class PaletteListModel(QAbstractListModel):
    """Virtualized list model backing the command palette's QListView."""

    ITEM_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    KeyRole = int(Qt.ItemDataRole.UserRole) + 2
    TitleRole = int(Qt.ItemDataRole.UserRole) + 3
    SubtitleRole = int(Qt.ItemDataRole.UserRole) + 4
    CategoryRole = int(Qt.ItemDataRole.UserRole) + 5
    IconNameRole = int(Qt.ItemDataRole.UserRole) + 6
    ActionKindRole = int(Qt.ItemDataRole.UserRole) + 7
    BadgeRole = int(Qt.ItemDataRole.UserRole) + 8
    BadgeToneRole = int(Qt.ItemDataRole.UserRole) + 9
    ShortcutRole = int(Qt.ItemDataRole.UserRole) + 10
    EnabledRole = int(Qt.ItemDataRole.UserRole) + 11

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._items: list[PaletteItem] = []

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"display",
            self.KeyRole: b"itemKey",
            self.TitleRole: b"title",
            self.SubtitleRole: b"subtitle",
            self.CategoryRole: b"category",
            self.IconNameRole: b"iconName",
            self.ActionKindRole: b"actionKind",
            self.BadgeRole: b"badge",
            self.BadgeToneRole: b"badgeTone",
            self.ShortcutRole: b"shortcut",
            self.EnabledRole: b"isEnabled",
        }

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # type: ignore[override]
        if parent.isValid():
            return 0
        return len(self._items)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:  # type: ignore[override]
        if not index.isValid() or not (0 <= index.row() < len(self._items)):
            return None
        item = self._items[index.row()]
        if role == self.ITEM_ROLE:
            return item
        if role == Qt.ItemDataRole.DisplayRole or role == self.TitleRole:
            return item.title
        if role == self.KeyRole:
            return item.key
        if role == self.SubtitleRole:
            return item.subtitle
        if role == self.CategoryRole:
            return item.category
        if role == self.IconNameRole:
            return item.icon_name
        if role == self.ActionKindRole:
            return item.action_kind
        if role == self.BadgeRole:
            return item.badge
        if role == self.BadgeToneRole:
            return item.badge_tone
        if role == self.ShortcutRole:
            return item.shortcut
        if role == self.EnabledRole:
            return item.enabled
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{item.title}\n{item.subtitle}"
        if role == Qt.ItemDataRole.AccessibleTextRole:
            parts = [item.title, item.category]
            if item.badge:
                parts.append(item.badge)
            if item.shortcut:
                parts.append(item.shortcut)
            return ", ".join(parts)
        return None

    def set_items(self, items: Sequence[PaletteItem]) -> None:
        self.beginResetModel()
        self._items = list(items)
        self.endResetModel()

    def item_at(self, row: int) -> PaletteItem | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def items(self) -> tuple[PaletteItem, ...]:
        return tuple(self._items)
