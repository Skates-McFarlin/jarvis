"""CSV lists in the drafts folder: read them, compare two of them, and save results.

The list tools hand results from one message to the next as files, so every step reads and writes a CSV here.
Matching never goes through the model.
"""

import csv
import io
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

from .tool_io import decode_text, pinned_directory, relative_parts, scoped_parts, win_open
from .tool_schema import ToolError

TABLE_BYTES = 2 * 1024 * 1024
MAX_ROWS = 20000
CSV_EXTENSIONS = (".csv",)
EMAIL = re.compile(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
# Second-level endings where the registrable name sits one label further left. An approximation of the
# public suffix list that covers the common country endings; other multi-label suffixes are not recognised.
TWO_LEVEL = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "ltd.uk", "plc.uk", "me.uk", "net.uk", "sch.uk", "nhs.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "asn.au", "id.au", "co.nz", "org.nz", "net.nz", "ac.nz",
    "co.za", "org.za", "com.br", "com.mx", "com.ar", "co.jp", "or.jp", "ne.jp", "co.in", "org.in", "net.in",
    "com.sg", "com.hk", "co.kr", "com.cn", "com.tr", "co.il", "com.my", "com.ph", "co.id", "com.tw", "co.ie",
})
# Mailbox providers anyone can use. Their domain says nothing about which organisation sent or received mail.
FREEMAIL = frozenset({
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "hotmail.co.uk", "live.com", "live.co.uk",
    "msn.com", "yahoo.com", "yahoo.co.uk", "ymail.com", "icloud.com", "me.com", "mac.com", "aol.com",
    "proton.me", "protonmail.com", "pm.me", "gmx.com", "gmx.net", "mail.com", "zoho.com", "fastmail.com",
    "fastmail.fm", "btinternet.com", "sky.com", "virginmedia.com", "comcast.net", "verizon.net", "att.net",
    "web.de", "yandex.com", "hey.com", "tutanota.com",
})
EMAIL_HEADERS = ("email", "e-mail", "email address", "e-mail address", "mail", "address")
DOMAIN_HEADERS = ("domain", "website", "site", "url", "web", "homepage")
NAME_HEADERS = ("organization", "organisation", "company", "business", "name")
NAME_NOISE = frozenset({"the", "ltd", "limited", "inc", "llc", "llp", "plc", "co", "company", "corp", "gmbh"})
SLUG = re.compile(r"[^a-z0-9]+")


@dataclass
class Table:
    name: str
    header: list[str]
    rows: list[dict]


def cell(value):
    """Stop spreadsheet apps from treating a cell as a formula."""
    value = "" if value is None else str(value)
    return "'" + value if value[:1] in {"=", "+", "-", "@", "\t", "\r"} else value


def slug(text, limit=40):
    """A short file-name stem from free text."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return SLUG.sub("-", ascii_text).strip("-")[:limit].strip("-") or "list"


def emails_file(name):
    """The file that holds the emails written for a list."""
    return PureWindowsPath(name).stem[:100] + "-emails.csv"


def list_name(value):
    """Check a drafts-folder CSV name and return its single relative part."""
    return relative_parts(value, draft=True, extensions=CSV_EXTENSIONS)[0]


def read_table(root, value):
    """Read one CSV in the drafts folder. value is a file name, drafts/<name> or an absolute path inside it."""
    parts = scoped_parts(root, value, draft=True, extensions=CSV_EXTENSIONS, strip_root_name=True)
    target = Path(root).joinpath(*parts)
    try:
        with pinned_directory(target.parent), win_open(target) as handle:
            text = decode_text(handle.read(TABLE_BYTES + 1), TABLE_BYTES)
    except FileNotFoundError:
        raise ToolError("not_found", f"There is no {parts[-1]} in the drafts folder.") from None
    try:
        reader = csv.reader(io.StringIO(text, newline=""))
        records = [row for row in reader if any(field.strip() for field in row)]
    except csv.Error:
        raise ToolError("invalid_text", f"{parts[-1]} could not be read as CSV.") from None
    if not records:
        raise ToolError("empty_list", f"{parts[-1]} has no header row.")
    header = [field.strip() for field in records[0]]
    if len(records) - 1 > MAX_ROWS:
        raise ToolError("size_limit", f"{parts[-1]} has more than {MAX_ROWS} rows.")
    rows = [{key: (record[index].strip() if index < len(record) else "") for index, key in enumerate(header)}
            for record in records[1:]]
    return Table(parts[-1], header, rows)


def table_bytes(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([cell(field) for field in header])
    writer.writerows([cell(row.get(field, "")) for field in header] for row in rows)
    return buffer.getvalue().encode("utf-8-sig")


def write_table(root, name, header, rows, *, overwrite=False, claim=None):
    """Save rows as a CSV in the drafts folder and return the file name used.

    Without overwrite an existing file is never replaced: the name gets -2, -3 and so on instead. claim is called with
    each unused name just before the file is saved under it.
    """
    root = Path(root)
    stem, suffix = PureWindowsPath(list_name(name)).stem, ".csv"
    data = table_bytes(header, rows)
    with pinned_directory(root, create=True):
        fd, stage = tempfile.mkstemp(dir=root, prefix=".list-", suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as staged:
                staged.write(data)
                staged.flush()
                os.fsync(staged.fileno())
            if overwrite:
                os.replace(stage, root / (stem + suffix))
                return stem + suffix
            for number in range(1, 100):
                candidate = stem + (f"-{number}" if number > 1 else "") + suffix
                if claim is not None:
                    if (root / candidate).exists():
                        continue
                    claim(candidate)
                try:
                    # Windows rename refuses an existing destination, so a file saved meanwhile is never replaced.
                    os.rename(stage, root / candidate)
                    return candidate
                except FileExistsError:
                    continue
            raise ToolError("draft_conflict", f"Too many files named {stem}. Choose another name.")
        finally:
            Path(stage).unlink(missing_ok=True)


def write_table_once(run, key, root, name, header, rows):
    """Save a new CSV as one step of a run and return the file name used. A resumed run does not save it again.

    The run can stop after the file is saved and before the step is stored. The name is therefore stored first, and
    a resumed run keeps the file under that name if it holds the same rows.
    """
    if key in run:
        return run.get(key)
    claimed = run.get(f"{key}:name")
    if claimed is not None:
        try:
            if (Path(root) / claimed).read_bytes() == table_bytes(header, rows):
                return run.put(key, claimed)
        except OSError:
            pass  # The run stopped before the file was saved, or the file cannot be checked.
    return run.put(key, write_table(root, name, header, rows, claim=lambda candidate: run.put(f"{key}:name", candidate)))


def valid_email(value):
    value = (value or "").strip().strip("<>").lower().removeprefix("mailto:")
    return value if EMAIL.fullmatch(value) else ""


def site_domain(value):
    """The registrable domain of a URL, host name or email address, or "" when there is none."""
    value = (value or "").strip().lower()
    if "@" in value and "/" not in value:
        value = value.rpartition("@")[2]
    elif "//" in value or "/" in value:
        value = urlsplit(value if "//" in value else "//" + value).hostname or ""
    host = value.strip(".").removeprefix("www.")
    labels = host.split(".")
    if len(labels) < 2 or not all(re.fullmatch(r"[a-z0-9-]{1,63}", label) for label in labels):
        return ""
    keep = 3 if ".".join(labels[-2:]) in TWO_LEVEL and len(labels) >= 3 else 2
    return ".".join(labels[-keep:])


def org_name(value):
    words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore")
                       .decode().lower().replace("&", " and "))
    return " ".join(word for word in words if word not in NAME_NOISE)


def column(header, names):
    folded = {field.casefold(): field for field in header}
    return next((folded[name] for name in names if name in folded), None)


def email_column(table):
    """The column holding email addresses: one named for email, or else the one where most values are addresses."""
    named = column(table.header, EMAIL_HEADERS)
    if named is not None:
        return named
    best, best_share = None, 0.5
    for field in table.header:
        values = [row[field] for row in table.rows if row.get(field)]
        share = sum(bool(valid_email(value)) for value in values) / len(values) if values else 0
        if share > best_share:
            best, best_share = field, share
    return best


def name_column(table):
    return column(table.header, NAME_HEADERS)


def row_key(row, on, columns):
    """The comparison key for one row, or "" when the row has none."""
    email = valid_email(row.get(columns["email"], "")) if columns["email"] else ""
    if on == "email":
        return email
    if on == "domain":
        site = row.get(columns["domain"], "") if columns["domain"] else ""
        domain = site_domain(site) or site_domain(email)
        return "" if domain in FREEMAIL else domain
    return org_name(row.get(columns["name"], "")) if columns["name"] else ""


def key_columns(table, on):
    columns = {"email": email_column(table), "domain": column(table.header, DOMAIN_HEADERS),
               "name": name_column(table)}
    needed = {"email": columns["email"], "domain": columns["domain"] or columns["email"], "name": columns["name"]}[on]
    if needed is None:
        wanted = {"email": "an email column", "domain": "a domain, website or email column",
                  "name": "an organization, company or name column"}[on]
        raise ToolError("missing_column", f"{table.name} has no {wanted}. Its columns are: "
                        + (", ".join(table.header) or "none") + ".")
    return columns


def compare(left, right, on, keep):
    """Rows of left that match right on email, domain or name.

    keep is matches, non_matches or all (every row with a matched column). Returns (header, rows, counts).
    """
    right_columns = key_columns(right, on)
    keys = {row_key(row, on, right_columns) for row in right.rows} - {""}
    left_columns = key_columns(left, on)
    header = list(left.header) + (["matched"] if keep == "all" and "matched" not in left.header else [])
    rows, counts = [], {"matched": 0, "unmatched": 0, "no_key": 0}
    for row in left.rows:
        key = row_key(row, on, left_columns)
        found = bool(key) and key in keys
        counts["matched" if found else "unmatched" if key else "no_key"] += 1
        if keep == "all":
            rows.append({**row, "matched": "yes" if found else "no" if key else "unknown"})
        elif found == (keep == "matches"):
            rows.append(row)
    return header, rows, counts
