"""Find, read, move, copy, rename and delete the user's own files.

Reading stays inside the folders the user allows. Every change is worked out in full first, shown to the user as a
list, and made only after they approve that list. Nothing is overwritten. A deleted file goes to the Recycle Bin, and
the last set of moves, renames and copies can be undone.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import ctypes as ct
import fnmatch
import json
import os
import re
import shutil
import stat
import sys
import time
import uuid
from ctypes import wintypes as w
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .attachments import read_text
from .cancellation import check_turn
from .config import JarvisError
from .tool_schema import ToolError
from .workspace_files import HIDDEN_DIRS, HIDDEN_SUFFIXES

_KNOWN_FOLDERS = {
    "Desktop": "B4BFCC3A-DB2C-424C-B029-7FE99A87C641", "Documents": "FDD39AD0-238F-46AF-ADB4-6C85480369C7",
    "Downloads": "374DE290-123F-4565-9164-39C4925E467B", "Pictures": "33E28130-4E1E-4676-835A-98395C3BC3BB",
    "Music": "4BD8D571-6D19-48D3-BE97-422220080E43", "Videos": "18989B1D-99B5-455B-841C-AB7C74E4DDFC",
}
KINDS = {
    "image": "jpg jpeg png gif webp bmp tif tiff heic heif svg raw cr2 nef arw dng",
    "video": "mp4 mov avi mkv wmv webm m4v mpg mpeg",
    "audio": "mp3 wav flac m4a aac ogg wma opus",
    "document": "pdf doc docx odt rtf txt md xls xlsx ods csv ppt pptx odp epub",
    "archive": "zip 7z rar tar gz bz2 xz iso",
    "installer": "exe msi msix appx msixbundle",
}
KINDS = {name: frozenset(f".{suffix}" for suffix in listed.split()) for name, listed in KINDS.items()}
ACTIONS = ("move", "copy", "rename", "delete", "create_folder", "create_file")
TEXT_TYPES = (".txt", ".md", ".csv")
MAX_TEXT = 100_000
MAX_CHANGES = 300
MAX_FOUND = 60
WALK_ENTRIES, WALK_SECONDS = 150_000, 8.0
PART_CHARS = 9000
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?", re.I)
_LINK_TAGS = {getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C), getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)}
_HIDDEN = getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 2) | getattr(stat, "FILE_ATTRIBUTE_SYSTEM", 4)


def known_folder(name: str) -> Path | None:
    """Where Windows keeps this folder now, which may be inside OneDrive."""
    if sys.platform != "win32":
        found = Path.home() / name
        return found if found.is_dir() else None
    value = ct.c_wchar_p()
    guid = ct.create_string_buffer(uuid.UUID(_KNOWN_FOLDERS[name]).bytes_le, 16)
    try:
        if ct.windll.shell32.SHGetKnownFolderPath(guid, 0, None, ct.byref(value)) != 0 or not value.value:
            return None
        found = Path(value.value)
    finally:
        ct.windll.ole32.CoTaskMemFree(value)
    return found if found.is_dir() else None


def recycle(path: Path) -> None:
    """Send one file or folder to the Recycle Bin. Windows itself asks before it would delete it for good."""

    class Operation(ct.Structure):
        _fields_ = [("hwnd", w.HWND), ("func", w.UINT), ("source", ct.c_wchar_p), ("target", ct.c_wchar_p),
                    ("flags", ct.c_uint16), ("aborted", w.BOOL), ("names", ct.c_void_p), ("title", ct.c_wchar_p)]

    # ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI | WANTNUKEWARNING
    operation = Operation(None, 3, f"{path}\0", None, 0x0040 | 0x0010 | 0x0004 | 0x0400 | 0x4000, False, None, None)
    code = ct.windll.shell32.SHFileOperationW(ct.byref(operation))
    if code or operation.aborted or os.path.lexists(path):
        raise OSError(f"Windows did not move it to the Recycle Bin (code {code}).")


def size_text(size: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024
    return ""


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) in _LINK_TAGS


def _hidden(name: str, info: os.stat_result) -> bool:
    return name.startswith((".", "~$")) or bool(getattr(info, "st_file_attributes", 0) & _HIDDEN)


@dataclass(frozen=True)
class Step:
    """One change, worked out in full. size and modified identify the file that the user approved."""

    action: str
    source: str = ""
    target: str = ""
    size: int = 0
    modified: int = 0
    folder: bool = False
    content: str = ""  # Only for a new text file.


class PcFiles:
    def __init__(self, config: Any) -> None:
        settings = config.files
        self.enabled = bool(settings.get("enabled", True))
        self.roots: dict[str, Path] = {}
        for entry in settings.get("folders", list(_KNOWN_FOLDERS)):
            path = known_folder(entry) if entry in _KNOWN_FOLDERS else Path(os.path.expandvars(entry)).expanduser()
            if path is not None and path.is_absolute() and path.is_dir():
                self.roots[path.name if entry not in _KNOWN_FOLDERS else entry] = Path(os.path.abspath(path))
        # Jarvis's own program and data are never listed, read or changed here.
        self.own = tuple({Path(os.path.abspath(config.config_dir)), Path(os.path.abspath(config.state_dir))})
        self.journal = Path(config.state_dir) / "file-changes.jsonl"
        # Photos and videos of the last plan that are named after their file date, because they record no other.
        self.undated = 0

    # -- Names and limits --------------------------------------------------------------------------------------------

    @staticmethod
    def _inside(path: Path, root: Path) -> bool:
        a, b = os.path.normcase(path), os.path.normcase(root)
        return a == b or a.startswith(b.rstrip("\\/") + os.sep)

    def shown(self, path: Path | str) -> str:
        """A path as the user and the model see it, such as Downloads/photos/a.jpg."""
        path = Path(path)
        for label, root in sorted(self.roots.items(), key=lambda item: -len(str(item[1]))):
            if self._inside(path, root):
                rest = os.path.relpath(path, root)
                return label if rest == "." else f"{label}/{rest.replace(os.sep, '/')}"
        return str(path)

    def resolve(self, text: Any, *, changing: bool = False) -> Path:
        """The real path of what the model named, or an error when it is outside the allowed folders."""
        raw = str(text or "").strip().strip("\"'").replace("/", os.sep)
        if not raw or "\0" in raw or len(raw) > 1000:
            raise ToolError("invalid_arguments", "Name a file or folder, such as Downloads/report.pdf.")
        path = Path(raw).expanduser()
        if ".." in path.parts:
            raise ToolError("path_denied", "A path cannot contain '..'.")
        labels = {label.casefold(): root for label, root in self.roots.items()}
        if not path.is_absolute():
            first, *rest = path.parts
            root = labels.get(first.casefold())
            if root is None:
                raise ToolError("path_denied", f"Start the path with one of these folders: {', '.join(self.roots)}.")
            path = root.joinpath(*rest)
        else:
            home = Path.home()
            parts = path.relative_to(home).parts if self._inside(path, home) and path != home else ()
            # C:\\Users\\name\\Desktop, when Windows keeps the Desktop somewhere else.
            if parts and parts[0].casefold() in labels and not any(self._inside(path, r) for r in self.roots.values()):
                path = labels[parts[0].casefold()].joinpath(*parts[1:])
        path = Path(os.path.abspath(path))
        root = next((root for root in self.roots.values() if self._inside(path, root)), None)
        if root is None:
            raise ToolError("path_denied", f"Jarvis may only use files in: {', '.join(self.roots)}.")
        self._check(path, root, changing)
        return path

    def _check(self, path: Path, root: Path, changing: bool) -> None:
        """Refuse Jarvis's own files, hidden and system entries, and links that could lead somewhere else."""
        if any(self._inside(path, own) for own in self.own) or changing and any(
                self._inside(own, path) for own in self.own):
            raise ToolError("path_denied", "Jarvis's own folder is off limits.")
        if changing and path in self.roots.values():
            raise ToolError("path_denied", f"{self.shown(path)} itself cannot be changed, only what is in it.")
        current = root
        for part in Path(os.path.relpath(path, root)).parts:
            if part == ".":
                break
            current = current / part
            try:
                info = os.lstat(current)
            except FileNotFoundError:
                if part.startswith("."):
                    raise ToolError("path_denied", "Hidden files are off limits.") from None
                continue
            except OSError as exc:
                raise ToolError("path_denied", f"Windows does not let Jarvis open {self.shown(current)}.") from exc
            if _linked(info):
                raise ToolError("path_denied", f"{self.shown(current)} is a link to another place, so it is off limits.")
            if _hidden(part, info):
                raise ToolError("path_denied", f"{self.shown(current)} is hidden or belongs to Windows, so it is off limits.")

    @staticmethod
    def _good_name(name: str) -> str:
        name = " ".join(str(name).split()).rstrip(". ")
        if (not name or len(name) > 200 or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or _RESERVED.fullmatch(name)
                or name.startswith(".")):
            raise ToolError("invalid_arguments", f"Windows cannot use this name: {name[:80] or '(empty)'}")
        return name

    # -- Finding and reading -----------------------------------------------------------------------------------------

    def _walk(self, folder: Path, cancel: Any, deep: bool = True):
        """Yield (path, stat) of visible files and folders. The last item is None when the walk stopped early."""
        pending, seen, deadline = [folder], 0, time.monotonic() + WALK_SECONDS
        while pending:
            check_turn(cancel)
            current = pending.pop(0)
            try:
                entries = sorted(os.scandir(current), key=lambda entry: entry.name.casefold())
            except OSError:
                continue
            for entry in entries:
                seen += 1
                if seen > WALK_ENTRIES or time.monotonic() > deadline:
                    yield None
                    return
                try:
                    info = os.lstat(entry.path)
                except OSError:
                    continue
                path = Path(entry.path)
                if _linked(info) or _hidden(entry.name, info) or any(self._inside(path, own) for own in self.own):
                    continue
                is_folder = stat.S_ISDIR(info.st_mode)
                if is_folder and entry.name.lower() in HIDDEN_DIRS:
                    continue
                yield path, info
                if is_folder and deep:
                    pending.append(path)

    def find(self, *, folder: str = "", name: str = "", kind: str = "", changed_within_days: int = 0,
             older_than_days: int = 0, larger_than_mb: float = 0, sort: str = "newest", subfolders: bool = True,
             limit: int = 30, cancel: Any = None) -> dict[str, Any]:
        folders = [self.resolve(folder)] if folder else list(self.roots.values())
        for item in folders:
            if not item.is_dir():
                raise ToolError("not_found", f"There is no folder {self.shown(item)}.")
        if kind and kind != "folder" and kind not in KINDS:
            raise ToolError("invalid_arguments", f"kind is one of: folder, {', '.join(KINDS)}.")
        pattern = name.strip().casefold()
        wanted = re.findall(r"[^\W_]+", pattern) if not re.search(r"[*?]", pattern) else []
        now, found, complete = time.time(), [], True
        for root in folders:
            for item in self._walk(root, cancel, subfolders):
                if item is None:
                    complete = False
                    break
                path, info = item
                is_folder = stat.S_ISDIR(info.st_mode)
                if is_folder != (kind == "folder"):
                    continue
                if kind and not is_folder and path.suffix.lower() not in KINDS[kind]:
                    continue
                lowered = path.name.casefold()
                if wanted and not all(word in lowered for word in wanted) or not wanted and pattern and not (
                        fnmatch.fnmatch(lowered, pattern)):
                    continue
                age = (now - info.st_mtime) / 86400
                if changed_within_days and age > changed_within_days or older_than_days and age < older_than_days:
                    continue
                if larger_than_mb and info.st_size < larger_than_mb * 1024 ** 2:
                    continue
                found.append((path, info))
        order = {"newest": lambda x: -x[1].st_mtime, "oldest": lambda x: x[1].st_mtime,
                 "largest": lambda x: -x[1].st_size, "name": lambda x: x[0].name.casefold()}
        if sort not in order:
            raise ToolError("invalid_arguments", f"sort is one of: {', '.join(order)}.")
        found.sort(key=order[sort])
        result: dict[str, Any] = {
            "searched": [self.shown(item) for item in folders], "matches": len(found),
            "total_size": size_text(sum(info.st_size for _, info in found)),
            "files": [{"path": self.shown(path), "changed": f"{datetime.fromtimestamp(info.st_mtime):%Y-%m-%d %H:%M}",
                       **({} if stat.S_ISDIR(info.st_mode) else {"size": size_text(info.st_size)})}
                      for path, info in found[:max(1, min(MAX_FOUND, limit))]]}
        if len(found) > len(result["files"]):
            result["not_listed"] = len(found) - len(result["files"])
        if not complete:
            result["note"] = "The search stopped early, so files may be missing. Search a smaller folder."
        return result

    def read(self, path: str, part: int = 1) -> dict[str, Any]:
        found = self.resolve(path)
        if found.suffix.lower() in HIDDEN_SUFFIXES or re.search(r"(?i)passwords?|credentials?|secrets?|recovery.?(?:key|code)",
                                                                found.stem):
            raise ToolError("path_denied", "Jarvis does not open files that look like keys or passwords.")
        if not found.is_file():
            raise ToolError("not_found", f"There is no file {self.shown(found)}.")
        try:
            text = read_text(found)
        except JarvisError as exc:
            raise ToolError("source_unavailable", str(exc)) from None
        parts = max(1, -(-len(text) // PART_CHARS))
        part = max(1, min(parts, part))
        return {"path": self.shown(found), "part": part, "parts": parts,
                "source": text[(part - 1) * PART_CHARS:part * PART_CHARS]}

    # -- Working out changes -----------------------------------------------------------------------------------------

    def _sources(self, path: Any, kind: str) -> list[Path]:
        """The files one change names: a single path, or the files directly in a folder that fit a pattern or kind."""
        text = str(path or "").strip().strip("\"'").replace("\\", "/")
        head, _, last = text.rpartition("/")
        pattern = last if re.search(r"[*?]", last) else ""
        if not pattern and not kind:
            return [self.resolve(text, changing=True)]
        folder = self.resolve(head if pattern else text)
        if kind and kind not in KINDS:
            raise ToolError("invalid_arguments", f"kind is one of: {', '.join(KINDS)}.")
        if not folder.is_dir():
            raise ToolError("not_found", f"There is no folder {self.shown(folder)}.")
        found = [path for path, info in filter(None, self._walk(folder, None, deep=False))
                 if not stat.S_ISDIR(info.st_mode) and (not kind or path.suffix.lower() in KINDS[kind])
                 and (not pattern or fnmatch.fnmatch(path.name.casefold(), pattern.casefold()))]
        if not found:
            raise ToolError("not_found", f"No file in {self.shown(folder)} matches.")
        return found

    @staticmethod
    def _taken(path: Path, planned: set[str], freed: set[str]) -> bool:
        key = os.path.normcase(path)
        return key in planned or os.path.lexists(path) and key not in freed

    def _free(self, path: Path, planned: set[str], freed: set[str]) -> Path:
        """This path, or the same name with a number when something is already there."""
        candidate, number = path, 2
        while self._taken(candidate, planned, freed):
            candidate = path.with_name(f"{path.stem} ({number}){path.suffix}")
            number += 1
        planned.add(os.path.normcase(candidate))
        return candidate

    def _taken_at(self, path: Path, info: os.stat_result) -> datetime:
        """When a photo was taken, or else when the file last changed."""
        if path.suffix.lower() in {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp"}:
            try:
                from PIL import Image

                with Image.open(path) as image:
                    exif = image.getexif()
                    value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
                return datetime.strptime(str(value).strip("\0 "), "%Y:%m:%d %H:%M:%S")
            except Exception:
                pass
        if path.suffix.lower() in KINDS["image"] | KINDS["video"]:
            self.undated += 1
        return datetime.fromtimestamp(info.st_mtime)

    def _new_name(self, source: Path, info: os.stat_result, template: str, number: int, many: bool) -> str:
        template = str(template or "").strip().replace("\\", "/").rpartition("/")[2]
        if many and not re.search(r"\{(?:name|date|time|number)\}", template):
            template += " {number}"
        # Opening a photo can download it from OneDrive, so look only when the name needs its date.
        taken = self._taken_at(source, info) if re.search(r"\{(?:date|time)\}", template) else datetime.min
        values = {"name": source.stem, "date": f"{taken:%Y-%m-%d}" if taken.year > 1 else "",
                  "time": f"{taken:%H.%M.%S}", "number": f"{number:03d}",
                  "ext": ""}
        name = re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), template).rstrip(". ")
        if stat.S_ISDIR(info.st_mode):
            return self._good_name(name)
        suffix = source.suffix
        given = Path(name).suffix
        if suffix and given.lower() == suffix.lower():
            name = name[:-len(given)]
        elif given and given.lower() in frozenset().union(*KINDS.values(), {".bat", ".cmd", ".ps1", ".js", ".vbs", ".lnk"}):
            raise ToolError("invalid_arguments", f"Renaming cannot change the file type of {source.name}.")
        return self._good_name(name + suffix)

    def plan(self, changes: Any) -> list[Step]:
        """Work out every single change. Raises ToolError when one of them is not allowed or not possible."""
        if not isinstance(changes, list) or not changes:
            raise ToolError("invalid_arguments", "Give at least one change.")
        self.undated = 0
        steps: list[Step] = []
        planned: set[str] = set()  # Where something will be.
        freed: set[str] = set()  # What will have moved away.
        used: set[str] = set()  # Each file changes once.
        new_folders: set[str] = set()

        def need_folder(folder: Path) -> None:
            missing = []
            while not folder.exists() and os.path.normcase(folder) not in new_folders:
                missing.append(folder)
                folder = folder.parent
            if folder.exists() and not folder.is_dir():
                raise ToolError("invalid_arguments", f"{self.shown(folder)} is a file, not a folder.")
            for item in reversed(missing):
                self._good_name(item.name)
                new_folders.add(os.path.normcase(item))
                steps.append(Step("create_folder", target=str(item), folder=True))

        for change in changes:
            if not isinstance(change, dict) or change.get("action") not in ACTIONS:
                raise ToolError("invalid_arguments", f"action is one of: {', '.join(ACTIONS)}.")
            action, kind = change["action"], str(change.get("kind") or "")
            if action == "create_folder":
                folder = self.resolve(change.get("path") or change.get("to"), changing=True)
                if folder.exists():
                    raise ToolError("already_exists", f"{self.shown(folder)} already exists.")
                need_folder(folder)
                continue
            if action == "create_file":
                target = self.resolve(change.get("path") or change.get("to"), changing=True)
                content = str(change.get("content") or "")
                if target.suffix.lower() not in TEXT_TYPES:
                    if target.suffix:
                        raise ToolError("invalid_arguments", f"A new file can be one of: {', '.join(TEXT_TYPES)}.")
                    target = target.with_name(f"{target.name}.txt")
                if not content.strip() or len(content) > MAX_TEXT or "\0" in content:
                    raise ToolError("invalid_arguments", "A new file needs text in 'content', up to 100,000 characters.")
                self._good_name(target.name)
                need_folder(target.parent)
                steps.append(Step(action, target=str(self._free(target, planned, freed)), content=content))
                continue
            sources = self._sources(change.get("path"), kind)
            if len(steps) + len(sources) > MAX_CHANGES:
                raise ToolError("too_many", f"That is more than {MAX_CHANGES} changes. Do it in smaller parts.")
            for number, source in enumerate(sources, 1):
                try:
                    info = os.lstat(source)
                except FileNotFoundError:
                    raise ToolError("not_found", f"There is no {self.shown(source)}.") from None
                key, is_folder = os.path.normcase(source), stat.S_ISDIR(info.st_mode)
                if key in used:
                    raise ToolError("invalid_arguments", f"{self.shown(source)} is named in two changes.")
                used.add(key)
                facts = {"source": str(source), "size": info.st_size, "modified": info.st_mtime_ns, "folder": is_folder}
                if action == "delete":
                    freed.add(key)
                    steps.append(Step("delete", **facts))
                    continue
                if not change.get("to"):
                    raise ToolError("invalid_arguments", f"{action} needs 'to'.")
                if action == "rename":
                    wanted = source.with_name(self._new_name(source, info, change["to"], number, len(sources) > 1))
                    if wanted.name == source.name:
                        continue
                    freed.add(key)
                else:
                    target = self.resolve(change["to"])
                    # "to" is a folder. Models also give the full new path of a single file.
                    whole = (len(sources) == 1 and not is_folder and not target.is_dir() and target.suffix
                             and target.suffix.lower() == source.suffix.lower())
                    wanted = target if whole else target / source.name
                    if wanted == source:
                        continue
                    if is_folder and self._inside(wanted, source):
                        raise ToolError("invalid_arguments", f"{self.shown(source)} cannot go inside itself.")
                    self.resolve(str(wanted), changing=True)
                    self._good_name(wanted.name)
                    need_folder(wanted.parent)
                    if action == "move":
                        if is_folder and source.drive.casefold() != wanted.drive.casefold():
                            raise ToolError("invalid_arguments", "Jarvis does not move whole folders to another drive.")
                        freed.add(key)
                steps.append(Step(action, target=str(self._free(wanted, planned, freed)), **facts))
        if not steps:
            raise ToolError("nothing_to_do", "Everything already is where and how you asked, so there is nothing to change.")
        return steps

    def describe(self, steps: list[Step]) -> tuple[str, str]:
        """The summary and the complete list for the approval card."""
        verbs = {"move": "Move", "copy": "Copy", "rename": "Rename", "delete": "Delete", "create_folder": "Create",
                 "create_file": "Write"}
        counts = {action: sum(step.action == action for step in steps) for action in ACTIONS}
        parts = []
        for action, count in counts.items():
            if count:
                word = "folder" if action == "create_folder" or count == 1 and next(
                    s for s in steps if s.action == action).folder else "file"
                parts.append(f"{verbs[action].lower() if parts else verbs[action]} {count} {word}{'' if count == 1 else 's'}")
        lines = []
        for step in steps:
            if step.action == "create_folder":
                lines.append(f"New folder  {self.shown(step.target)}")
            elif step.action == "create_file":
                lines.append(f"New file  {self.shown(step.target)}" + "".join(
                    f"\n    | {line}" for line in step.content.splitlines()))
            elif step.action == "delete":
                lines.append(f"Recycle Bin  {self.shown(step.source)}  ({self._weight(step)})")
            else:
                lines.append(f"{verbs[step.action]}  {self.shown(step.source)}  →  {self.shown(step.target)}")
        return " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts), "\n".join(lines)

    def _weight(self, step: Step) -> str:
        if not step.folder:
            return size_text(step.size)
        files = [info for item in self._walk(Path(step.source), None) if item for info in [item[1]]
                 if not stat.S_ISDIR(info.st_mode)]
        return f"folder with {len(files)} files, {size_text(sum(info.st_size for info in files))}"

    # -- Making changes ----------------------------------------------------------------------------------------------

    def _same(self, path: str, step: Step) -> bool:
        try:
            info = os.lstat(path)
        except OSError:
            return False
        if stat.S_ISDIR(info.st_mode) != step.folder or _linked(info):
            return False
        return step.folder or (info.st_size, info.st_mtime_ns) == (step.size, step.modified)

    def _log(self, entry: dict[str, Any]) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with open(self.journal, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _make(self, step: Step) -> Step:
        """Make one change. Returns it as it was made, for the record."""
        target = Path(step.target) if step.target else None
        # The folders may have changed since the user approved, so every limit is checked again.
        if target is not None:
            self.resolve(str(target), changing=True)
        if step.action == "create_folder":
            target.mkdir()
            return step
        if step.action == "create_file":
            with open(target, "x", encoding="utf-8", newline="") as handle:  # "x" fails when the file exists.
                handle.write(step.content)
            info = os.lstat(target)
            return replace(step, content="", size=info.st_size, modified=info.st_mtime_ns)
        self.resolve(step.source, changing=True)
        if not self._same(step.source, step):
            raise OSError("It changed or moved after you approved, so it was left alone.")
        if step.action == "delete":
            recycle(Path(step.source))
        elif step.action == "copy":
            if os.path.lexists(target):
                raise FileExistsError("Something with that name is already there.")
            if step.folder:
                shutil.copytree(step.source, target, symlinks=True)
            else:
                self._copy(Path(step.source), target)
        elif Path(step.source).drive.casefold() == target.drive.casefold():
            if sys.platform != "win32" and os.path.lexists(target):
                raise FileExistsError("Something with that name is already there.")
            os.rename(step.source, target)  # Windows refuses when the target exists.
        else:
            self._copy(Path(step.source), target)
            recycle(Path(step.source))
        return step

    @staticmethod
    def _copy(source: Path, target: Path) -> None:
        """Copy to a temporary name first, so a stopped copy never looks like a finished file."""
        partial = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.partial")
        try:
            shutil.copy2(source, partial)
            if partial.stat().st_size != source.stat().st_size:
                raise OSError("The copy is incomplete.")
            os.rename(partial, target)
        finally:
            partial.unlink(missing_ok=True)

    def apply(self, steps: list[Step], batch: str, *, cancel: Any = None,
              progress: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Make the approved changes one by one. One failure does not stop the others."""
        self._log({"batch": batch, "time": datetime.now().isoformat(timespec="seconds"), "count": len(steps)})
        done, failed, stopped = [], [], False
        for index, step in enumerate(steps):
            if cancel is not None and cancel.is_set():
                stopped = True
                break
            if progress is not None and index % 10 == 0 and len(steps) > 10:
                progress(f"{index} of {len(steps)}")
            try:
                step = self._make(step)
            except (OSError, ToolError, shutil.Error) as exc:
                failed.append({"path": self.shown(step.source or step.target), "reason": str(exc)[:200]})
                continue
            done.append(step)
            self._log({"batch": batch, "done": asdict(step)})
        return self.report(done, failed, len(steps) - len(done) - len(failed), stopped)

    def report(self, done: list[Step], failed: list[dict[str, str]], left: int, stopped: bool) -> dict[str, Any]:
        result: dict[str, Any] = {"done": len(done), "failed": failed[:20]}
        if done:
            summary, details = self.describe(done)
            result |= {"what": summary, "changes": details.splitlines()[:40]}
        if len(failed) > 20:
            result["more_failed"] = len(failed) - 20
        if stopped:
            result["stopped_before"] = left
        return result

    # -- Undo --------------------------------------------------------------------------------------------------------

    def _batches(self) -> list[dict[str, Any]]:
        """The finished sets of changes, oldest first, without the ones already undone."""
        found: dict[str, dict[str, Any]] = {}
        try:
            lines = self.journal.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        for line in lines:
            try:
                entry = json.loads(line)
                item = found.setdefault(entry["batch"], {"batch": entry["batch"], "time": "", "steps": [], "undone": False})
                item["time"] = entry.get("time", item["time"])
                item["undone"] = item["undone"] or bool(entry.get("undone"))
                if "done" in entry:
                    item["steps"].append(Step(**entry["done"]))
            except (ValueError, KeyError, TypeError):
                continue  # A line cut off by a crash.
        return [item for item in found.values() if item["steps"] and not item["undone"]]

    def recorded(self, batch: str) -> list[Step] | None:
        """What a set of changes finished before Jarvis stopped, or None when it never started."""
        try:
            started = f'"batch": "{batch}"' in self.journal.read_text(encoding="utf-8")
        except OSError:
            return None
        return next((item["steps"] for item in self._batches() if item["batch"] == batch), []) if started else None

    def plan_undo(self) -> tuple[dict[str, Any], list[Step], list[str]]:
        """The last set of changes, the steps that take it back, and what cannot be taken back."""
        batches = self._batches()
        if not batches:
            raise ToolError("nothing_to_do", "There are no file changes to undo.")
        batch, back, kept = batches[-1], [], []
        for step in reversed(batch["steps"]):
            name = self.shown(step.target or step.source)
            if step.action == "delete":
                kept.append(f"{self.shown(step.source)} is in the Recycle Bin. Restore it from there.")
            elif step.action == "create_folder":
                back.append(Step("remove_empty_folder", source=step.target, folder=True))
            elif not self._same(step.target, step):
                kept.append(f"{name} has changed or moved since, so it stays.")
            elif step.action in {"copy", "create_file"}:
                back.append(Step("delete", source=step.target, size=step.size, modified=step.modified, folder=step.folder))
            elif os.path.lexists(step.source):
                kept.append(f"{name} stays, because something else is now at {self.shown(step.source)}.")
            else:
                back.append(Step("move", source=step.target, target=step.source, size=step.size,
                                 modified=step.modified, folder=step.folder))
        if not any(step.action != "remove_empty_folder" for step in back) and kept:
            raise ToolError("nothing_to_do", "Nothing can be undone. " + " ".join(kept[:5]))
        return batch, back, kept

    def undo(self, batch: dict[str, Any], back: list[Step], kept: list[str], *, cancel: Any = None) -> dict[str, Any]:
        done, failed, removed = [], [], []
        for step in back:
            if cancel is not None and cancel.is_set():
                break
            try:
                if step.action == "remove_empty_folder":
                    self.resolve(step.source, changing=True)
                    try:
                        os.rmdir(step.source)
                        removed.append(f"Removed the empty folder {self.shown(step.source)}.")
                    except OSError:
                        kept = [*kept, f"The folder {self.shown(step.source)} stays, because it is not empty."]
                    continue
                Path(step.target or step.source).parent.mkdir(parents=True, exist_ok=True)
                self._make(step)
                done.append(step)
            except (OSError, ToolError) as exc:
                failed.append({"path": self.shown(step.source), "reason": str(exc)[:200]})
        self._log({"batch": batch["batch"], "undone": True})
        return (self.report(done, failed, 0, False) | ({"folders": removed[:20]} if removed else {})
                | ({"not_undone": kept[:20]} if kept else {}))
