"""Skills and folder rules: the user's own Markdown instructions, read only for a request that needs them.

A skill is <skills root>/<name>.md or <skills root>/<name>/SKILL.md, and starts with a short header:

    ---
    name: clinic-outreach
    description: Intro emails to clinics
    triggers: clinic list, physio outreach
    ---

Typing /clinic-outreach or a trigger phrase in the first line loads it. Folder rules are the AGENTS.md and CLAUDE.md
files in the folders Jarvis works in. None of this enters the system message, which stays the same from turn to turn
so the model server can reuse it. It goes next to the request it applies to, and is not saved in the chat.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .config import JarvisError
from .session_state import draft_root
from .tool_io import decode_text, pinned_directory, win_open
from .tool_schema import ToolError

# Read in this order. Together they share RULES_BYTES for each folder.
RULES_FILES = ("AGENTS.md", "CLAUDE.md")
SKILL_BYTES = 6144
RULES_BYTES = 4096
MAX_SKILLS = 100
# Skills loaded for one request.
MAX_LOADED = 2
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
COMMAND = re.compile(r"\s*/([a-z0-9][a-z0-9-]{0,39})(?=\s|$)[ \t]*", re.I)
RESERVED = {"screenshot"}


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    triggers: tuple[str, ...]
    path: Path
    problem: str = ""


def skills_root(config):
    root = (config.config_dir / config.skills.get("root", config.state_dir / "skills")).absolute()
    if root.is_relative_to(draft_root(config)):
        raise JarvisError("Set [skills] root to a folder outside the drafts folder, because Jarvis saves files there.")
    return root


def split_header(text):
    """Return ({key: value}, body). A file without a header has no keys."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = next((index for index, line in enumerate(lines[1:], 1) if line.strip() == "---"), None)
    if end is None:
        return {}, text
    pairs = (line.partition(":") for line in lines[1:end])
    return {key.strip().lower(): value.strip().strip("\"'") for key, colon, value in pairs if colon}, "\n".join(
        lines[end + 1:])


def read_text(path, limit):
    with pinned_directory(path.parent), win_open(path) as handle:
        return decode_text(handle.read(limit + 1), limit)


@lru_cache(maxsize=256)
def _skill(path, name, _mtime_ns, _size):
    """One skill's header. Keyed on time and size, so an edited file is read again."""
    try:
        header, body = split_header(read_text(path, SKILL_BYTES))
    except (ToolError, OSError) as exc:
        reason = f"it is larger than {SKILL_BYTES} bytes" if getattr(exc, "code", None) == "size_limit" else str(exc)
        return Skill(name, "", (), path, f"The skill {name} cannot be used: {reason}")
    name = header.get("name", name).lower()
    triggers = tuple(part for part in (" ".join(item.split()) for item in header.get("triggers", "").split(",")) if part)
    problem = ("its name needs lowercase letters, digits and hyphens" if not NAME.fullmatch(name)
               else "that name belongs to a Jarvis command" if name in RESERVED
               else "it has no instructions" if not body.strip() else "")
    return Skill(name, header.get("description", ""), triggers, path,
                 f"The skill {name} cannot be used: {problem}." if problem else "")


def list_skills(config):
    """Every skill in the skills folder, by name. Only headers are kept."""
    root, found = skills_root(config), {}
    try:
        entries = sorted(root.iterdir())[:MAX_SKILLS]
    except OSError:
        return []
    for entry in entries:
        path = entry / "SKILL.md" if entry.is_dir() else entry
        try:
            info = path.stat()
        except OSError:
            continue
        if path.suffix.lower() == ".md":
            skill = _skill(path, (entry.name if entry.is_dir() else entry.stem).lower(), info.st_mtime_ns, info.st_size)
            found.setdefault(skill.name, skill)
    return sorted(found.values(), key=lambda skill: skill.name)


def select_skills(config, text):
    """Return (the request without a leading /name, the skills it needs)."""
    skills = list_skills(config)
    if not skills:
        return text, []
    chosen, command = [], COMMAND.match(text)
    if command:
        chosen = [skill for skill in skills if skill.name == command[1].lower()]
        if chosen and text[command.end():].strip():
            text = text[command.end():].lstrip()
    first = " ".join(text.strip().partition("\n")[0].split())
    for skill in skills:
        if skill not in chosen and not skill.problem and any(
                re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", first, re.I) for trigger in skill.triggers):
            chosen.append(skill)
    return text, chosen[:MAX_LOADED]


def skill_text(skills):
    """The instructions of the chosen skills."""
    parts = []
    for skill in skills:
        if skill.problem:
            raise JarvisError(skill.problem)
        try:
            body = split_header(read_text(skill.path, SKILL_BYTES))[1].strip()
        except (ToolError, OSError) as exc:
            raise JarvisError(f"The skill {skill.name} could not be read: {exc}") from None
        parts.append(f"The user's saved instructions for this kind of request ({skill.name}):\n{body}")
    return "\n\n".join(parts)


def folder_rules(root, parts=()):
    """The rules files from root down to the folder named by parts, outermost first, as (folder, text).

    Each folder gives one entry: its AGENTS.md, then its CLAUDE.md, within RULES_BYTES together.
    """
    found, folder = [], Path(root)
    for index in range(len(parts) + 1):
        folder = folder / parts[index - 1] if index else folder
        texts, budget, clipped = [], RULES_BYTES, False
        try:
            with pinned_directory(folder):
                for name in RULES_FILES:
                    try:
                        with win_open(folder / name) as handle:
                            data = handle.read(budget + 1)
                    except (ToolError, OSError):
                        continue
                    if len(data) > budget:
                        data, clipped = data[:budget], True
                    text = data.decode("utf-8-sig", "ignore").replace("\0", "").strip()
                    if text:
                        texts.append((name, text))
                        budget -= len(data)
                    if clipped:
                        break
        except (ToolError, OSError):
            continue
        if texts:
            text = texts[0][1] if len(texts) == 1 else "\n\n".join(f"{name}:\n{text}" for name, text in texts)
            found.append(("/".join(parts[:index]) or ".", text + ("\n[The rest is not shown.]" if clipped else "")))
    return found


def rules_text(rules):
    return "\n\n".join(f"The user's rules for files in this folder ({folder}/):\n{text}" if folder != "."
                       else f"The user's rules for files in this folder:\n{text}" for folder, text in rules)
