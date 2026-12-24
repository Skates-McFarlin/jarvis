"""Problems that an edit adds to code, beyond its syntax.

After each edit, pyflakes looks at the Python file by itself, which takes milliseconds. A project's own type checker
is slower and needs the whole project, so it runs once before a message's first edit and once after its last. Only
what is new counts, because many projects have errors that nobody asked to fix.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from .stop_hooks import has_section
from .tool_schema import ToolError
from .workspace_preview import _installed_program
from .workspace_process import capture_process, readable_output

PYTHON = (".py", ".pyw", ".pyi")
SCRIPT = (".ts", ".tsx", ".mts", ".cts")
TYPE_CHECK_SECONDS = 90
MAX_PROBLEMS = 20
# What breaks when the code runs. Unused imports and names are often one edit away from being used.
_SERIOUS = frozenset({
    "UndefinedName", "UndefinedLocal", "UndefinedExport", "ReturnOutsideFunction", "YieldOutsideFunction",
    "ContinueOutsideLoop", "BreakOutsideLoop", "DuplicateArgument", "TooManyExpressionsInStarredAssignment",
    "TwoStarredExpressions", "PercentFormatMissingArgument", "PercentFormatPositionalCountMismatch",
    "PercentFormatInvalidFormat", "StringDotFormatMissingArgument", "StringDotFormatInvalidFormat",
})
_REPORT = {
    # path, line, message
    "mypy": re.compile(r"^(?P<path>.+?):(?P<line>\d+)(?::\d+)?: error: (?P<text>.+)$", re.M),
    "pyright": re.compile(r"^\s*(?P<path>.+?):(?P<line>\d+):\d+ - error: (?P<text>.+)$", re.M),
    "tsc": re.compile(r"^(?P<path>.+?)\((?P<line>\d+),\d+\): error (?P<text>.+)$", re.M),
}


def _python_problems(path: str, text: str) -> list[tuple[int, str]]:
    try:
        from pyflakes import checker
    except ImportError:
        return []
    try:
        found = checker.Checker(ast.parse(text), filename=path).messages
    except (SyntaxError, ValueError, RecursionError):
        return []  # The syntax check reports these.
    return [(item.lineno, item.message % item.message_args) for item in found if type(item).__name__ in _SERIOUS]


def new_problems(path: str, before: str, after: str) -> list[dict[str, Any]]:
    """Mistakes such as an undefined name that this version of a Python file has and the earlier one had not."""
    if not path.lower().endswith(PYTHON):
        return []
    found = _python_problems(path, after)
    if not found:
        return []
    known = Counter(message for _, message in _python_problems(path, before))
    result = []
    for line, message in found:
        if known[message] > 0:
            known[message] -= 1
        else:
            result.append({"line": line, "message": message})
    return result[:MAX_PROBLEMS]


def _project_program(root: Path, name: str) -> str | None:
    """The project's own copy of a Python tool, or the installed one."""
    for folder in (".venv", "venv"):
        candidate = root / folder / ("Scripts" if os.name == "nt" else "bin") / (f"{name}.exe" if os.name == "nt" else name)
        if candidate.is_file():
            return str(candidate)
    return _installed_program(name) if os.name == "nt" else shutil.which(name)


def type_checkers(root: Path) -> dict[str, tuple[str, list[str]]]:
    """The type checkers this project sets up and has installed, by the kind of file they check."""
    root = Path(root)
    project = root / "pyproject.toml"
    result: dict[str, tuple[str, list[str]]] = {}
    if any((root / name).is_file() for name in ("mypy.ini", ".mypy.ini")) or has_section(project, "tool.mypy") \
            or has_section(root / "setup.cfg", "mypy"):
        if program := _project_program(root, "mypy"):
            result["python"] = ("mypy", [program, "--no-error-summary", "--hide-error-context", "--no-pretty",
                                         "--no-color-output", *([] if _names_files(root) else ["."])])
    elif (root / "pyrightconfig.json").is_file() or has_section(project, "tool.pyright"):
        if program := _project_program(root, "pyright"):
            result["python"] = ("pyright", [program])
    compiler = root / "node_modules" / "typescript" / "bin" / "tsc"
    node = shutil.which("node", path=os.pathsep.join(p for p in os.get_exec_path() if os.path.isabs(p)))
    if (root / "tsconfig.json").is_file() and compiler.is_file() and node:
        result["script"] = ("tsc", [node, str(compiler), "--noEmit", "--pretty", "false"])
    return result


def _names_files(root: Path) -> bool:
    """True when the mypy settings list what to check. A folder on the command line would replace that list."""
    for name in ("mypy.ini", ".mypy.ini", "pyproject.toml", "setup.cfg"):
        try:
            text = (root / name).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
        section = re.search(r"^\s*\[(?:tool\.)?mypy\]\s*$(.*?)(?=^\s*\[|\Z)", text, re.M | re.S)
        if section:
            return bool(re.search(r"^\s*(?:files|packages|modules)\s*=", section[1], re.M))
    return False


def kind_of(path: str) -> str:
    suffix = PurePosixPath(path).suffix.lower()
    return "python" if suffix in PYTHON else "script" if suffix in SCRIPT else ""


class TypeCheck:
    """Compares a project's type errors before and after the edits of one message."""

    def __init__(self, root: Path | str, cancel=None) -> None:
        self.root, self.cancel = Path(root).resolve(), cancel
        self.checkers = type_checkers(self.root)
        self.before: dict[str, Counter | str] = {}

    def run(self, kind: str) -> list[tuple[str, int, str]]:
        name, command = self.checkers[kind]
        result = capture_process(command, self.cancel, cwd=self.root, timeout=TYPE_CHECK_SECONDS, limit=1024 * 1024,
                                 allowed_exit=None, clip=True)
        output = readable_output(result.output)
        found = [(self._relative(item["path"]), int(item["line"]), item["text"].strip())
                 for item in _REPORT[name].finditer(output)]
        if result.exit_code != 0 and not found:
            raise ToolError("check_failed", f"{name} stopped with exit code {result.exit_code}: {output.strip()[-300:]}")
        return found

    def _relative(self, path: str) -> str:
        try:
            return (self.root / path.strip()).resolve().relative_to(self.root.resolve()).as_posix()
        except (ValueError, OSError):
            return path.strip().replace("\\", "/")

    def prepare(self, path: str) -> None:
        """Record the errors a project has before its first edit to this kind of file."""
        kind = kind_of(path)
        if kind not in self.checkers or kind in self.before:
            return
        try:
            self.before[kind] = Counter((file, text) for file, _, text in self.run(kind))
        except (ToolError, OSError) as exc:
            if getattr(exc, "code", None) == "canceled":
                raise
            self.before[kind] = str(exc)

    def results(self) -> list[dict[str, Any]]:
        """One entry for each checker whose files changed: passed, failed with the new errors, or skipped."""
        entries = []
        for kind, known in self.before.items():
            name = self.checkers[kind][0]
            entry: dict[str, Any] = {"name": f"{name} (new type errors)"}
            entries.append(entry)
            if isinstance(known, str):
                entry.update(status="skipped", output=known)
                continue
            try:
                found = self.run(kind)
            except (ToolError, OSError) as exc:
                if getattr(exc, "code", None) == "canceled":
                    raise
                entry.update(status="skipped", output=str(exc))
                continue
            left, added = Counter(known), []
            for file, line, text in found:
                if left[(file, text)] > 0:
                    left[(file, text)] -= 1
                else:
                    added.append(f"{file}:{line}: {text}")
            more = f"\n[{len(added) - MAX_PROBLEMS} more]" if len(added) > MAX_PROBLEMS else ""
            entry.update(status="failed" if added else "passed", exit_code=int(bool(added)),
                         output="\n".join(added[:MAX_PROBLEMS]) + more)
        return entries
