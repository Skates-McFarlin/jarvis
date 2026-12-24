"""Shared UTC timestamp and formatting helpers."""

from __future__ import annotations

from datetime import datetime, timezone


def utc_iso_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def utc_sqlite_now() -> str:
    """Return the current UTC timestamp in SQLite CURRENT_TIMESTAMP format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def utc_stamp(*, microseconds: bool = False) -> str:
    """Return a compact UTC timestamp suitable for filenames and IDs."""
    fmt = "%Y%m%dT%H%M%S%fZ" if microseconds else "%Y%m%dT%H%M%SZ"
    return datetime.now(timezone.utc).strftime(fmt)


def today_note() -> str:
    """Today's date in local time, for a prompt."""
    return f"Today is {datetime.now():%A %Y-%m-%d}."


def now_note() -> str:
    """The local date and time, for the part of a prompt that changes with every message."""
    return f"Now: {datetime.now():%A %Y-%m-%d %H:%M}."
