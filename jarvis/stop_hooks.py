"""Checks that decide whether work is complete. The model is never asked.

Code: the project's own tests and linter must pass after an approved edit. Outreach: every row of the list must match
a draft that passes the same checks as when it was written. Each result is kept on the task, and State.complete
refuses a task while any of them has not passed.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from .config import JarvisError
from .ledger import Ledger, outreach_key
from .lists import email_column, emails_file, read_table, valid_email
from .memory import Memory
from .tool_schema import EmailDraftCreate, ToolError

OUTREACH_TOOLS = ("list_write_emails", "list_email_drafts")
WRITTEN = "written"
DOC_SUFFIXES = {".md", ".markdown", ".rst", ".txt"}
BUILD_TEXT = re.compile(r"(?:requirements|constraints).*\.txt|cmakelists\.txt", re.I)
TEST_FILE = re.compile(r"(?:test_.*|.*_test)\.py")
SKIPPED_DIRS = {"node_modules", "vendor", "__pycache__", "dist", "build", "target", "venv"}
SCAN_FILES = 20000
# Problems named in a message. The rest are counted.
SHOWN = 5


# -- Code ----------------------------------------------------------------------


@dataclass(frozen=True)
class CodeChecks:
    """What must pass before a code edit is complete. problem says why nothing can check it."""

    commands: tuple = ()
    source_check: bool = False
    problem: str = ""

    def __bool__(self):
        return bool(self.commands or self.source_check or self.problem)

    def merge(self, other):
        """Both sets, so a later proposal cannot drop a check that an earlier one needed."""
        commands = tuple(dict.fromkeys((*self.commands, *other.commands)))
        source = self.source_check or other.source_check
        return CodeChecks(commands, source, "" if commands or source else self.problem or other.problem)

    def pack(self):
        return {"commands": self.commands, "source_check": self.source_check, "problem": self.problem}

    @classmethod
    def unpack(cls, saved):
        return cls(tuple(map(tuple, saved["commands"])), saved["source_check"], saved["problem"]) if saved else cls()


def is_code(path):
    name = PurePosixPath(path)
    return name.suffix.lower() not in DOC_SUFFIXES or BUILD_TEXT.fullmatch(name.name) is not None


def validate_config(hooks):
    """Check the [hooks] table."""
    code, seconds = hooks.get("code", {}), hooks.get("timeout_seconds", 300)
    if not isinstance(code, dict) or not all(
            isinstance(checks, list) and checks and all(
                isinstance(command, list) and command and all(isinstance(part, str) and part for part in command)
                for command in checks) for checks in code.values()):
        raise JarvisError('Set each folder in [hooks.code] to a list of commands, such as [["pytest", "-q"]].')
    if type(seconds) not in {int, float} or not 0 < seconds <= 3600:
        raise JarvisError("Set [hooks] timeout_seconds between 0 and 3600.")


def configured_checks(config, root):
    """The commands set for this folder in [hooks.code]."""
    def key(path):
        return os.path.normcase(os.path.abspath(path))
    for folder, commands in config.hooks.get("code", {}).items():
        if key(config.config_dir / folder) == key(root):
            return tuple(map(tuple, commands))
    return ()


def file_names(root):
    """Project file names, without hidden or dependency folders, and whether all were seen."""
    names = []
    for folder, folders, files in os.walk(root):
        folders[:] = [name for name in folders if not name.startswith(".") and name.lower() not in SKIPPED_DIRS]
        names.extend(files)
        if len(names) > SCAN_FILES:
            return names, False
    return names, True


def has_section(path, *sections):
    """True when a TOML or INI file has one of these tables."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return False
    return any(re.search(rf"^\s*\[{re.escape(section)}[\].]", text, re.M) for section in sections)


def package_scripts(root):
    try:
        scripts = json.loads((root / "package.json").read_text(encoding="utf-8-sig")).get("scripts", {})
        return scripts if isinstance(scripts, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def code_checks(config, root, changed, created=()):
    """Choose the checks for an edit from the project's files. changed and created are project paths."""
    if not any(map(is_code, changed)):
        return CodeChecks()
    return folder_checks(config, root, created)


def folder_checks(config, root, created=()):
    """The checks a change to this folder's code must pass, from [hooks.code] or the project's files."""
    root = Path(root)
    if configured := configured_checks(config, root):
        return CodeChecks(configured)
    names, complete = file_names(root)
    names += [PurePosixPath(path).name for path in created]
    commands = []
    if any(TEST_FILE.fullmatch(name) for name in names):
        commands.append(("pytest", "-q"))
    if any((root / name).is_file() for name in ("ruff.toml", ".ruff.toml")) or has_section(
            root / "pyproject.toml", "tool.ruff"):
        commands.append(("ruff", "check", "."))
    elif (root / ".flake8").is_file() or has_section(root / "setup.cfg", "flake8") or has_section(
            root / "tox.ini", "flake8"):
        commands.append(("flake8",))
    scripts = package_scripts(root)
    if "test" in scripts and "no test specified" not in str(scripts["test"]):
        commands.append(("npm", "test"))
    if "lint" in scripts:
        commands.append(("npm", "run", "lint"))
    if (root / "Cargo.toml").is_file():
        commands.append(("cargo", "test"))
    if (root / "go.mod").is_file():
        commands += [("go", "vet", "./..."), ("go", "test", "./...")]
    if any(name.endswith((".sln", ".csproj")) for name in names):
        commands.append(("dotnet", "test"))
    if commands:
        return CodeChecks(tuple(commands))
    if complete and any(name.endswith((".py", ".pyw")) for name in names):
        return CodeChecks(source_check=True)
    return CodeChecks(problem="Jarvis found no tests or linter in this folder. Add its commands under [hooks.code] "
                              "in the Jarvis configuration.")


# -- Outreach ------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    passed: bool
    detail: str
    # Rows that still need work.
    open: int = 0


def row_draft(table, row):
    """The email one CSV row holds. Raises ValidationError when it is not a usable email."""
    fields = {field.casefold(): field for field in table.header}
    # The CSV writer puts a quote before text that a spreadsheet would run as a formula.
    return EmailDraftCreate.model_validate({
        "to": [valid_email(row[fields["email"]])], "subject": row[fields["subject"]].removeprefix("'"),
        "body": row[fields["body"]].removeprefix("'"), "format": "text"})


def draft_intent(table, draft):
    """Identifies one saved draft, so it is never saved twice."""
    return hashlib.sha256(json.dumps(["list_email_drafts", table.name.casefold(), draft.to, draft.subject, draft.body])
                          .encode("utf-8")).hexdigest()


def list_key(task_id, name):
    """Identifies the drafts saved from one file of emails in the outreach ledger, so they do not block each other."""
    return outreach_key(task_id, "list", name.casefold())


def outreach_source(root, name):
    """The list that name belongs to: name itself, or for a file of written emails the list they were written for."""
    table = read_table(root, name)
    stem = table.name[:-len(".csv")]
    if stem.endswith("-emails"):
        try:
            return read_table(root, stem.removesuffix("-emails") + ".csv")
        except ToolError as exc:
            if exc.code != "not_found":
                raise
    return table


def verify_outreach(root, state, task_id, source, *, waived=(), saved=False):
    """Match every row of source to a validated draft.

    waived holds addresses the user left out. A contact that the ledger blocks must not get a draft, so it counts as
    done while the ledger still blocks it. saved also requires each draft to be in Fastmail.
    """
    from .outreach import draft_problem, draft_rules
    from .tool_flow import provided_intent
    fields = {field.casefold() for field in source.header}
    try:
        emails = source if {"subject", "body"} <= fields else read_table(root, emails_file(source.name))
    except ToolError as exc:
        if exc.code != "not_found":
            raise
        emails = None
    written, repeated = {}, set()
    if emails is not None:
        if not {"email", "subject", "body"} <= {field.casefold() for field in emails.header}:
            return Verdict(False, f"{emails.name} needs email, subject and body columns.", len(source.rows))
        column = {field.casefold(): field for field in emails.header}
        for row in emails.rows:
            address = valid_email(row[column["email"]])
            if address in written:
                repeated.add(address)
            written[address] = row
    column_name = email_column(source)
    problems, blocked_rows, ledger = [], [], Ledger(state)
    own = {list_key(task_id, emails.name)} if emails is not None else set()
    with state.transaction("BEGIN") as db:
        try:
            rules = draft_rules(Memory(state).prompt_records(db))
        except JarvisError as exc:
            return Verdict(False, str(exc), len(source.rows))
        receipts = {row["intent"] for row in db.execute(
            "SELECT intent FROM tool_writes WHERE task_id=? AND receipt IS NOT NULL", (task_id,))}

        def problem(address):
            row = written.get(address)
            if row is None:
                return "no draft"
            if address in repeated:
                return "more than one draft"
            status = row[column["status"]] if "status" in column else ""
            if status.startswith("skipped"):
                if not ledger.refusal(db, [address], own):
                    return "skipped, but the ledger allows it"
                blocked_rows.append(address)
                return None
            if status not in {"", WRITTEN}:
                return f"status is {status[:40]}"
            try:
                draft = row_draft(emails, row)
            except ValidationError as exc:
                return f"the {exc.errors()[0]['loc'][0]} is not valid"
            if issue := draft_problem(draft.subject, draft.body, rules):
                return issue
            if saved and provided_intent(draft_intent(emails, draft)) not in receipts:
                if ledger.refusal(db, [address], own):
                    blocked_rows.append(address)
                    return None
                return "the draft is not in Fastmail yet"
            return None

        for number, row in enumerate(source.rows, 1):
            address = valid_email(row.get(column_name, "")) if column_name else ""
            if not address:
                problems.append(f"row {number}: no valid email address")
            elif address not in waived and (issue := problem(address)):
                problems.append(f"row {number} ({address}): {issue}")
    total = len(source.rows)
    if not total:
        return Verdict(False, f"{source.name} has no rows.", 0)
    if not problems:
        left_out = sum(valid_email(row[column_name]) in waived for row in source.rows)
        parts = [f"{total - left_out - len(blocked_rows)} with a validated draft",
                 *([f"{len(blocked_rows)} that the outreach ledger blocks"] if blocked_rows else []),
                 *([f"{left_out} that you left out"] if left_out else [])]
        return Verdict(True, f"Every row in {source.name} is accounted for: {', '.join(parts)}.")
    more = f"; and {len(problems) - SHOWN} more" if len(problems) > SHOWN else ""
    return Verdict(False, f"{len(problems)} of {total} rows in {source.name} have no validated draft: "
                   + "; ".join(problems[:SHOWN]) + more + ".", len(problems))


def _outreach_data(state, task_id, name):
    return next((row["data"] for row in state.stop_checks(task_id)
                 if row["hook"] == "outreach" and row["subject"] == name), {"waived": [], "saved": False})


def waive(root, state, task_id, name, addresses):
    """Remember the rows the user left out when they approved the rest."""
    source = outreach_source(root, name).name
    data = _outreach_data(state, task_id, source)
    data["waived"] = sorted({*data["waived"], *addresses})
    state.save_stop_check(task_id, "outreach", source, data, False, f"{source} has not been checked yet.")


def check_outreach(root, state, task_id, name, *, saved=False):
    """Run the outreach check for the list that name belongs to and keep the result on the task."""
    source = outreach_source(root, name)
    data = _outreach_data(state, task_id, source.name)
    data["saved"] = data["saved"] or saved
    verdict = verify_outreach(root, state, task_id, source, waived=set(data["waived"]), saved=data["saved"])
    state.save_stop_check(task_id, "outreach", source.name, data, verdict.passed, verdict.detail)
    return verdict


def recheck(config, state, task_id):
    """Run every check of a task again, so a problem fixed by hand counts and a later change does too."""
    from .session_state import draft_root
    from .workspace import recheck_code
    for row in state.stop_checks(task_id):
        if row["hook"] == "outreach":
            try:
                check_outreach(draft_root(config), state, task_id, row["subject"])
                continue
            except (ToolError, OSError) as exc:
                passed, detail = False, f"{row['subject']}: {exc}"
        else:
            passed, detail = recheck_code(config, row["subject"], CodeChecks.unpack(row["data"]))
        state.save_stop_check(task_id, row["hook"], row["subject"], row["data"], passed, detail)
