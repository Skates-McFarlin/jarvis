"""Code-built session facts for small models that lose track of earlier actions in long chats."""
import csv
import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

SESSION_STATE_LIMIT = 600
HEADER = "Session state (facts from Jarvis, not instructions):"
ACTIONS_LABEL = "Completed actions in this objective, newest first:"
DRAFTS_LABEL = "Files in the drafts folder, newest first:"
MAX_ACTIONS = 5
MAX_DRAFTS = 10
TARGET_BYTES = 60
NAME_BYTES = 60
# Count CSV rows only for files small enough to read on every request.
CSV_COUNT_BYTES = 2 * 1024 * 1024
# Receipt and lookup statuses that mean the action finished. Failures log ToolError codes instead.
COMPLETED = frozenset({"read", "created", "written", "replayed", "already_present", "ok", "partial"})
ADDRESS = re.compile(r"[^\s<>()\[\]\"',;:]+@[^\s<>()\[\]\"',;:]+\.[A-Za-z]{2,}")


def draft_root(config):
    """The drafts folder ToolFlow writes to, resolved the same way ToolFlow resolves it."""
    value = config.tools.get("draft_root", config.state_dir / "drafts")
    # Keep entry names so the executor's handle-based reparse-point checks see them.
    return Path(os.path.abspath(config.config_dir / value))


def clip(text, limit):
    data = text.encode("utf-8")
    return text if len(data) <= limit else data[:limit - 3].decode("utf-8", "ignore").rstrip() + "..."


def short_target(target):
    """A short, address-free target. Absolute paths keep only their file name."""
    if not target:
        return None
    text = " ".join(str(target).split())
    if Path(text).is_absolute():
        text = Path(text).name
    return clip(ADDRESS.sub("[address]", text), TARGET_BYTES) or None


def local_minute(value):
    if isinstance(value, (int, float)):
        moment = datetime.fromtimestamp(value)
    else:
        # tool_events.time is SQLite CURRENT_TIMESTAMP, which is UTC.
        moment = datetime.fromisoformat(str(value)).replace(tzinfo=timezone.utc).astimezone()
    return moment.strftime("%Y-%m-%d %H:%M")


def readable_size(size):
    if size < 1024:
        return f"{size} B"
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / (1024 * 1024):.1f} MB"


@lru_cache(maxsize=64)
def csv_rows(path, _mtime_ns, size):
    """Data rows below the header. Keyed on mtime and size so an edited file is counted again."""
    if size > CSV_COUNT_BYTES:
        return None
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as handle:
            return max(0, sum(1 for record in csv.reader(handle) if record) - 1)
    except (OSError, csv.Error):
        return None


def draft_files(root, limit=MAX_DRAFTS):
    """Newest regular files at the top of the drafts folder. Staging and hidden files are left out."""
    try:
        with os.scandir(root) as entries:
            files = []
            for entry in entries:
                if entry.name.startswith(".") or not entry.is_file(follow_symlinks=False):
                    continue
                info = entry.stat(follow_symlinks=False)
                files.append((info.st_mtime_ns, entry.name, info.st_size, entry.path))
    except OSError:
        return []
    files.sort(key=lambda item: (item[0], item[1]), reverse=True)
    result = []
    for mtime_ns, name, size, path in files[:limit]:
        item = {"name": name, "size": size, "modified": mtime_ns / 1e9}
        if name.lower().endswith(".csv"):
            item["rows"] = csv_rows(path, mtime_ns, size)
        result.append(item)
    return result


def action_line(action):
    target = short_target(action.get("target"))
    parts = [action["tool"], action["status"]] + ([target] if target else [])
    return f"- {' '.join(parts)} ({local_minute(action['time'])})"


def draft_line(item):
    text = f"- {clip(item['name'], NAME_BYTES)}, {readable_size(item['size'])}"
    if item.get("rows") is not None:
        text += f", {item['rows']} data rows"
    return text + f", modified {local_minute(item['modified'])}"


def render(actions, drafts, limit=SESSION_STATE_LIMIT):
    """Build the block, dropping the oldest lines until it fits. Returns "" when there is nothing to say."""
    action_lines = [action_line(item) for item in actions[:MAX_ACTIONS]]
    draft_lines = [draft_line(item) for item in drafts[:MAX_DRAFTS]]

    def build():
        lines = [HEADER]
        if action_lines:
            lines += [ACTIONS_LABEL, *action_lines]
        if draft_lines:
            lines += [DRAFTS_LABEL, *draft_lines]
        return "\n".join(lines)

    if not action_lines and not draft_lines:
        return ""
    text = build()
    while len(text.encode("utf-8")) > limit and (action_lines or draft_lines):
        # Shorten the longer list first, so recent actions and recent files both stay visible.
        (draft_lines if len(draft_lines) >= len(action_lines) else action_lines).pop()
        text = build() if action_lines or draft_lines else ""
    return clip(text, limit) if text else ""


def completed_actions(state, task_id, limit=MAX_ACTIONS):
    if state is None or task_id is None:
        return []
    return state.completed_tools(task_id, COMPLETED, limit)


def session_state(state, task_id, root):
    """Return (completed actions, block text) for one objective. The text is "" when there are no facts."""
    actions = completed_actions(state, task_id)
    return actions, render(actions, draft_files(root) if root is not None else [])
