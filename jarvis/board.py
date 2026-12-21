"""Spaces, Pinterest-style Board cards, and folded web snapshots stored in Jarvis's SQLite DB.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from .config import JarvisError
from .state import State


VALID_CARD_KINDS = frozenset({"project", "reddit", "web", "brief", "note"})
VALID_EXTRACTOR_KINDS = frozenset({"reddit", "article", "selection", "raw"})
_ACCENT_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ICON_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
MAX_TITLE_CHARS = 240
MAX_SUBTITLE_CHARS = 240
MAX_SUMMARY_CHARS = 16000
MAX_SNAPSHOT_CHARS = 120000
MAX_SELECTION_CHARS = 32000
MAX_URL_CHARS = 2048


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.8 chars/token) for budget badges."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, (len(cleaned) + 3) // 4)


def sanitize_http_url(raw: str, *, allow_empty: bool = True) -> tuple[str, str]:
    """Validate an http(s) URL (blocking javascript:/file:/data: and credentials) and return (url, domain)."""
    value = str(raw or "").strip()
    if not value:
        if allow_empty:
            return "", ""
        raise JarvisError("Provide a valid http:// or https:// URL.")
    if len(value) > MAX_URL_CHARS or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise JarvisError("URL is too long or contains control characters.")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise JarvisError("Only http:// and https:// URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise JarvisError("URLs must not contain embedded credentials.")
    return value, parsed.hostname.lower()


def _clean_text(value: Any, *, limit: int, label: str, required: bool = False) -> str:
    text = str(value or "").replace("\0", "").strip()
    if required and not text:
        raise JarvisError(f"{label} cannot be empty.")
    if len(text) > limit:
        text = text[:limit]
    return text


def _clean_accent(value: Any) -> str:
    accent = str(value or "#3B82F6").strip()
    return accent if _ACCENT_RE.fullmatch(accent) else "#3B82F6"


def _clean_icon(value: Any) -> str:
    icon = str(value or "folder").strip().lower()
    return icon if _ICON_RE.fullmatch(icon) else "folder"


class BoardStore:
    """Manages Spaces, Board cards, and folded web snapshots on top of Jarvis State."""

    def __init__(self, state: State):
        self.state = state

    def ensure_default_space(self) -> dict[str, Any]:
        """Ensure at least one default Space exists for the active project and return it."""
        spaces = self.list_spaces()
        if spaces:
            return spaces[0]
        return self.create_space(name="Home", icon="home", accent="#3B82F6")

    def list_spaces(self) -> list[dict[str, Any]]:
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                """SELECT id, name, icon, accent, sort_order, created_at, updated_at
                   FROM spaces WHERE project=? ORDER BY sort_order ASC, created_at ASC""",
                (self.state.project,),
            ).fetchall()
            folders_by_space: dict[str, list[str]] = {}
            for folder_row in db.execute(
                """SELECT sf.space_id, sf.folder_path
                   FROM space_folders sf
                   JOIN spaces s ON s.id = sf.space_id
                   WHERE s.project=?
                   ORDER BY sf.added_at ASC""",
                (self.state.project,),
            ).fetchall():
                folders_by_space.setdefault(folder_row["space_id"], []).append(folder_row["folder_path"])
            counts_by_space: dict[str, int] = {}
            for count_row in db.execute(
                """SELECT space_id, COUNT(*) AS cnt
                   FROM board_cards
                   WHERE project=? AND archived=0
                   GROUP BY space_id""",
                (self.state.project,),
            ).fetchall():
                counts_by_space[count_row["space_id"]] = int(count_row["cnt"])
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "icon": row["icon"],
                "accent": row["accent"],
                "sort_order": int(row["sort_order"]),
                "folders": folders_by_space.get(row["id"], []),
                "card_count": counts_by_space.get(row["id"], 0),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def get_space(self, space_id: str) -> dict[str, Any] | None:
        for space in self.list_spaces():
            if space["id"] == space_id:
                return space
        return None

    def create_space(
        self,
        *,
        name: str,
        icon: str = "folder",
        accent: str = "#3B82F6",
        folders: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        clean_name = _clean_text(name, limit=64, label="Space name", required=True)
        clean_icon = _clean_icon(icon)
        clean_accent = _clean_accent(accent)
        space_id = f"sp_{uuid4().hex[:12]}"
        clean_folders = self._normalize_folders(folders)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            max_order = db.execute(
                "SELECT COALESCE(MAX(sort_order), -1) FROM spaces WHERE project=?",
                (self.state.project,),
            ).fetchone()[0]
            db.execute(
                """INSERT INTO spaces(id, project, name, icon, accent, sort_order)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (space_id, self.state.project, clean_name, clean_icon, clean_accent, int(max_order) + 1),
            )
            for folder in clean_folders:
                db.execute(
                    "INSERT OR IGNORE INTO space_folders(space_id, folder_path) VALUES (?, ?)",
                    (space_id, folder),
                )
        space = self.get_space(space_id)
        assert space is not None
        return space

    def update_space(
        self,
        space_id: str,
        *,
        name: str | None = None,
        icon: str | None = None,
        accent: str | None = None,
        folders: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        existing = self.get_space(space_id)
        if existing is None:
            raise JarvisError("Space not found.")
        next_name = _clean_text(name, limit=64, label="Space name", required=True) if name is not None else existing["name"]
        next_icon = _clean_icon(icon) if icon is not None else existing["icon"]
        next_accent = _clean_accent(accent) if accent is not None else existing["accent"]
        next_folders = self._normalize_folders(folders) if folders is not None else None
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """UPDATE spaces SET name=?, icon=?, accent=?, updated_at=CURRENT_TIMESTAMP
                   WHERE id=? AND project=?""",
                (next_name, next_icon, next_accent, space_id, self.state.project),
            )
            if next_folders is not None:
                db.execute("DELETE FROM space_folders WHERE space_id=?", (space_id,))
                for folder in next_folders:
                    db.execute(
                        "INSERT OR IGNORE INTO space_folders(space_id, folder_path) VALUES (?, ?)",
                        (space_id, folder),
                    )
        updated = self.get_space(space_id)
        assert updated is not None
        return updated

    def delete_space(self, space_id: str) -> bool:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            cur = db.execute(
                "DELETE FROM spaces WHERE id=? AND project=?",
                (space_id, self.state.project),
            )
            return cur.rowcount > 0

    def create_snapshot(
        self,
        *,
        url: str,
        title: str,
        clean_markdown: str,
        extractor_kind: str = "article",
        selection_text: str = "",
    ) -> dict[str, Any]:
        clean_url, domain = sanitize_http_url(url, allow_empty=False)
        clean_title = _clean_text(title or domain, limit=MAX_TITLE_CHARS, label="Page title", required=True)
        clean_md = _clean_text(clean_markdown, limit=MAX_SNAPSHOT_CHARS, label="Page text", required=True)
        clean_sel = _clean_text(selection_text, limit=MAX_SELECTION_CHARS, label="Selection")
        kind = str(extractor_kind or "article").strip().lower()
        if kind not in VALID_EXTRACTOR_KINDS:
            kind = "article"
        token_est = estimate_tokens(clean_sel or clean_md)
        snap_id = f"sn_{uuid4().hex[:12]}"
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO web_snapshots(
                       id, project, url, title, domain, extractor_kind, clean_markdown, selection_text, token_estimate
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (snap_id, self.state.project, clean_url, clean_title, domain, kind, clean_md, clean_sel, token_est),
            )
        return {
            "id": snap_id,
            "url": clean_url,
            "title": clean_title,
            "domain": domain,
            "extractor_kind": kind,
            "token_estimate": token_est,
        }

    def list_cards(
        self,
        *,
        space_id: str | None = None,
        include_archived: bool = False,
        query: str = "",
        limit: int = 120,
    ) -> list[dict[str, Any]]:
        clauses = ["project=?"]
        params: list[Any] = [self.state.project]
        if space_id and space_id != "all":
            clauses.append("space_id=?")
            params.append(space_id)
        if not include_archived:
            clauses.append("archived=0")
        search = query.strip().lower()
        if search:
            clauses.append("(LOWER(title) LIKE ? OR LOWER(subtitle) LIKE ? OR LOWER(summary_md) LIKE ? OR LOWER(source_domain) LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like, like])
        safe_limit = max(1, min(int(limit), 300))
        params.append(safe_limit)
        with self.state.transaction("BEGIN") as db:
            rows = db.execute(
                f"""SELECT id, space_id, kind, title, subtitle, summary_md, source_url, source_domain,
                           thumbnail_url, snapshot_id, task_id, payload_json, pinned, archived,
                           sort_order, created_at, updated_at
                    FROM board_cards
                    WHERE {' AND '.join(clauses)}
                    ORDER BY pinned DESC, sort_order ASC, updated_at DESC
                    LIMIT ?""",
                params,
            ).fetchall()
        return [self._row_to_card(row) for row in rows]

    def get_card(self, card_id: str) -> dict[str, Any] | None:
        with self.state.transaction("BEGIN") as db:
            row = db.execute(
                """SELECT id, space_id, kind, title, subtitle, summary_md, source_url, source_domain,
                          thumbnail_url, snapshot_id, task_id, payload_json, pinned, archived,
                          sort_order, created_at, updated_at
                   FROM board_cards WHERE id=? AND project=?""",
                (card_id, self.state.project),
            ).fetchone()
        return self._row_to_card(row) if row is not None else None

    def create_card(
        self,
        *,
        space_id: str | None,
        kind: str,
        title: str,
        subtitle: str = "",
        summary_md: str = "",
        source_url: str = "",
        thumbnail_url: str = "",
        snapshot_id: str | None = None,
        task_id: int | None = None,
        payload: dict[str, Any] | None = None,
        pinned: bool = False,
    ) -> dict[str, Any]:
        target_space = self.get_space(space_id) if space_id else None
        if target_space is None:
            target_space = self.ensure_default_space()
        clean_kind = str(kind or "web").strip().lower()
        if clean_kind not in VALID_CARD_KINDS:
            raise JarvisError(f"Unsupported card kind: {kind!r}.")
        clean_title = _clean_text(title, limit=MAX_TITLE_CHARS, label="Card title", required=True)
        clean_subtitle = _clean_text(subtitle, limit=MAX_SUBTITLE_CHARS, label="Subtitle")
        clean_summary = _clean_text(summary_md, limit=MAX_SUMMARY_CHARS, label="Summary")
        clean_url, domain = sanitize_http_url(source_url, allow_empty=True)
        clean_thumb, _ = sanitize_http_url(thumbnail_url, allow_empty=True)
        clean_payload = json.dumps(payload if isinstance(payload, dict) else {}, ensure_ascii=False)
        card_id = f"cd_{uuid4().hex[:12]}"
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """INSERT INTO board_cards(
                       id, project, space_id, kind, title, subtitle, summary_md, source_url, source_domain,
                       thumbnail_url, snapshot_id, task_id, payload_json, pinned
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    card_id,
                    self.state.project,
                    target_space["id"],
                    clean_kind,
                    clean_title,
                    clean_subtitle,
                    clean_summary,
                    clean_url,
                    domain,
                    clean_thumb,
                    snapshot_id,
                    task_id,
                    clean_payload,
                    1 if pinned else 0,
                ),
            )
        card = self.get_card(card_id)
        assert card is not None
        return card

    def update_card(
        self,
        card_id: str,
        *,
        space_id: str | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        summary_md: str | None = None,
        pinned: bool | None = None,
        archived: bool | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        existing = self.get_card(card_id)
        if existing is None:
            raise JarvisError("Card not found.")
        next_space_id = existing["space_id"]
        if space_id is not None:
            if self.get_space(space_id) is None:
                raise JarvisError("Target space not found.")
            next_space_id = space_id
        next_title = _clean_text(title, limit=MAX_TITLE_CHARS, label="Card title", required=True) if title is not None else existing["title"]
        next_subtitle = _clean_text(subtitle, limit=MAX_SUBTITLE_CHARS, label="Subtitle") if subtitle is not None else existing["subtitle"]
        next_summary = _clean_text(summary_md, limit=MAX_SUMMARY_CHARS, label="Summary") if summary_md is not None else existing["summary_md"]
        next_pinned = existing["pinned"] if pinned is None else bool(pinned)
        next_archived = existing["archived"] if archived is None else bool(archived)
        next_payload = json.dumps(payload if isinstance(payload, dict) else existing["payload"], ensure_ascii=False)
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                """UPDATE board_cards
                   SET space_id=?, title=?, subtitle=?, summary_md=?, payload_json=?,
                       pinned=?, archived=?, updated_at=CURRENT_TIMESTAMP
                   WHERE id=? AND project=?""",
                (
                    next_space_id,
                    next_title,
                    next_subtitle,
                    next_summary,
                    next_payload,
                    1 if next_pinned else 0,
                    1 if next_archived else 0,
                    card_id,
                    self.state.project,
                ),
            )
        updated = self.get_card(card_id)
        assert updated is not None
        return updated

    def delete_card(self, card_id: str) -> bool:
        with self.state.transaction("BEGIN IMMEDIATE") as db:
            cur = db.execute(
                "DELETE FROM board_cards WHERE id=? AND project=?",
                (card_id, self.state.project),
            )
            return cur.rowcount > 0

    @staticmethod
    def _normalize_folders(folders: list[str] | tuple[str, ...]) -> list[str]:
        cleaned: list[str] = []
        for item in folders:
            raw = str(item or "").strip()
            if not raw or "\0" in raw or len(raw) > 512:
                continue
            normalized = str(Path(raw))
            if normalized not in cleaned:
                cleaned.append(normalized)
        return cleaned[:16]

    @staticmethod
    def _row_to_card(row: Any) -> dict[str, Any]:
        try:
            payload = json.loads(row["payload_json"] or "{}")
            if not isinstance(payload, dict):
                payload = {}
        except json.JSONDecodeError:
            payload = {}
        return {
            "id": row["id"],
            "space_id": row["space_id"],
            "kind": row["kind"],
            "title": row["title"],
            "subtitle": row["subtitle"],
            "summary_md": row["summary_md"],
            "source_url": row["source_url"],
            "source_domain": row["source_domain"],
            "thumbnail_url": row["thumbnail_url"],
            "snapshot_id": row["snapshot_id"],
            "task_id": row["task_id"],
            "payload": payload,
            "pinned": bool(row["pinned"]),
            "archived": bool(row["archived"]),
            "sort_order": int(row["sort_order"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
