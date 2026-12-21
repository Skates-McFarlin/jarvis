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
