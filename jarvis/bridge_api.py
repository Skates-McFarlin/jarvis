"""Token- and origin-locked localhost HTTP/SSE bridge for the Jarvis Chrome extension.

Security invariants:
- Binds strictly to 127.0.0.1 and validates Host header (blocks DNS rebinding).
- Requires a DPAPI-protected Bearer token compared in constant time.
- Rejects any non-extension Origin header (e.g. http:// or https:// web pages) with 403.
- When extension IDs are paired, only those exact chrome-extension://<id> origins are accepted.
- Runs browser chat turns with tool_mode="off" (strictly read-only) and passes folded web pages
  through Jarvis's untrusted attachment pipeline so taint.py and memory suppression stay enforced.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
import threading
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from .board import BoardStore, estimate_tokens, sanitize_http_url
from .chrome_dev_bridge import ChromeDevBridge, MAX_DEV_RESULT_BYTES
from .config import Config, JarvisError
from .credentials import dpapi
from .desktop_turn import DesktopTurn, serialize_links
from .persistence import atomic_write_bytes
from .runtime_events import (
    EvidenceReadyEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    TokenDeltaEvent,
)
from .state import State
from .tool_schema import ToolError
from .turns import Turns
from .web_memory import WebMemoryIndex


DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 17420
MAX_REQUEST_BYTES = 1024 * 1024
MAX_FOLDED_PAGES = 12
MAX_PAGE_CHARS = 48000
INLINE_FOLD_TOKEN_LIMIT = 3000
MAX_CONSOLE_ERRORS = 20
MAX_CONSOLE_ERROR_CHARS = 500
_EXT_ID_RE = re.compile(r"^[a-p]{32}$")
_EXT_ORIGIN_RE = re.compile(r"^chrome-extension://([a-p]{32})$")


def bridge_enabled(config: Config) -> bool:
    bridge = getattr(config, "bridge", None)
    return bool(isinstance(bridge, dict) and bridge.get("enabled", False))


def bridge_port(config: Config) -> int:
    bridge = getattr(config, "bridge", None)
    if isinstance(bridge, dict) and isinstance(bridge.get("port"), int):
        return int(bridge["port"])
    return DEFAULT_BRIDGE_PORT


def normalize_extension_id(value: str) -> str:
    cleaned = str(value or "").strip().lower()
    if cleaned.startswith("chrome-extension://"):
        cleaned = cleaned.removeprefix("chrome-extension://").rstrip("/")
    if not _EXT_ID_RE.fullmatch(cleaned):
        raise JarvisError("Chrome extension ID must be 32 lowercase letters (a-p).")
    return cleaned


class BridgeAuth:
    """DPAPI-encrypted bearer token and paired Chrome extension IDs stored in .jarvis/."""

    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / "bridge-auth.dpapi"
        self._lock = threading.Lock()

    def load(self) -> dict[str, Any] | None:
        with self._lock:
            return self._read_unlocked()

    def _read_unlocked(self) -> dict[str, Any] | None:
        try:
            raw = dpapi("CryptUnprotectData", self.path.read_bytes()).decode("utf-8")
            data = json.loads(raw)
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or not isinstance(data.get("token"), str) or not data["token"]:
            return None
        ext_ids = [
            item for item in (data.get("extension_ids") or [])
            if isinstance(item, str) and _EXT_ID_RE.fullmatch(item)
        ]
        return {"token": data["token"], "extension_ids": ext_ids}

    def _write_unlocked(self, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            atomic_write_bytes(self.path, dpapi("CryptProtectData", encoded))
        except OSError as exc:
            raise JarvisError(f"Could not save Chrome bridge pairing credentials: {exc}") from exc
        return payload

    def ensure(self, *, rotate: bool = False, extension_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            current = self._read_unlocked() or {"token": secrets.token_urlsafe(32), "extension_ids": []}
            if rotate or not current.get("token"):
                current["token"] = secrets.token_urlsafe(32)
            ext_ids = list(current.get("extension_ids") or [])
            if extension_id is not None:
                norm = normalize_extension_id(extension_id)
                if norm not in ext_ids:
                    ext_ids.append(norm)
            current["extension_ids"] = ext_ids
            return self._write_unlocked(current)

    def verify_token(self, presented: str) -> bool:
        data = self.load()
        if data is None or not presented:
            return False
        return hmac.compare_digest(data["token"], presented)

    def is_origin_allowed(self, origin: str | None) -> bool:
        """Allow only chrome-extension:// origins (and only paired IDs once paired). No web origins ever."""
        if not origin:
            return True
        match = _EXT_ORIGIN_RE.fullmatch(origin.strip())
        if match is None:
            return False
        ext_id = match.group(1)
        data = self.load()
        if data is None:
            return False
        paired = data.get("extension_ids") or []
        return (ext_id in paired) if paired else True


def console_report(body: dict[str, Any]) -> dict[str, Any]:
    """The errors a page on this computer logged, cut to size. Raises JarvisError when it is another site or empty."""
    url, _ = sanitize_http_url(str(body.get("url") or ""), allow_empty=False)
    parts = urlsplit(url)
    if parts.hostname not in ("localhost", "127.0.0.1"):
        raise JarvisError("Console errors can only be sent from a page on localhost.")
    raw = body.get("errors")
    errors: list[str] = []
    for item in raw if isinstance(raw, list) else ():
        text = item.replace("\0", "").strip()[:MAX_CONSOLE_ERROR_CHARS] if isinstance(item, str) else ""
        if text and text not in errors:
            errors.append(text)
    if not errors:
        raise JarvisError("This page has no console errors.")
    # A query string can hold a token, and the errors do not need it.
    return {"url": f"{parts.scheme}://{parts.netloc}{parts.path}", "errors": errors[-MAX_CONSOLE_ERRORS:]}


def _format_folded_attachments(folded_pages: Any) -> list[dict[str, str]]:
    """Validate and convert folded browser pages/selections into Jarvis attachment dicts."""
    if not folded_pages:
        return []
    if not isinstance(folded_pages, list):
        raise JarvisError("folded_pages must be a list.")
    result: list[dict[str, str]] = []
    for item in folded_pages[:MAX_FOLDED_PAGES]:
        if not isinstance(item, dict):
            continue
        raw_url = str(item.get("url") or "").strip()
        url, domain = sanitize_http_url(raw_url, allow_empty=True)
        title = str(item.get("title") or domain or "Web Page").replace("\0", "").strip()[:200]
        kind = str(item.get("kind") or "article").strip().lower()
        selection = str(item.get("selection") or "").replace("\0", "").strip()
        body = selection if selection else str(item.get("text") or "").replace("\0", "").strip()
        if not body:
            continue
        if len(body) > MAX_PAGE_CHARS:
            body = body[:MAX_PAGE_CHARS] + "\n[Truncated for context budget]"
        label_kind = "Selection" if selection else ("Reddit" if kind == "reddit" else "Web Page")
        header = f"[{label_kind}] {title}" + (f"\nURL: {url}" if url else "")
        result.append({
            "name": f"{label_kind}: {title}",
            "text": f"{header}\n\n{body}",
        })
    return result


def _gather_space_knowledge(state: State, prompt: str, space: dict[str, Any] | None) -> list[dict[str, str]]:
    """Attach top matching local Knowledge passages (and Space folder overview if unindexed) alongside folded web pages."""
    if not prompt.strip():
        return []
    passages: list[str] = []
    space_folders = [Path(p).resolve() for p in (space.get("folders") or ()) if p and Path(p).is_dir()] if space else []
    space_name = space["name"] if space else state.project

    # 1. Query Jarvis's indexed Knowledge store (hybrid keyword + vector search)
    try:
        from .knowledge import Knowledge

        kb = Knowledge(state)
        with state.transaction("BEGIN") as db:
            if kb.has_documents(db):
                hits = kb.search(db, prompt, limit=6)
                roots = kb.evidence_roots(db) if hits else {}
                for hit in hits:
                    path_label = str(hit.get("path") or "file")
                    # If the Space has linked folders, prefer hits inside those folders when roots are known.
                    if space_folders and roots:
                        label, _, inner = ("", "", path_label) if "" in roots else path_label.partition("/")
                        root_dir = roots.get(label)
                        if root_dir is not None:
                            resolved_root = Path(root_dir).resolve()
                            if not any(resolved_root == sf or resolved_root.is_relative_to(sf) for sf in space_folders):
                                continue
                    loc = str(hit.get("location") or "")
                    excerpt = str(hit.get("text") or "").strip()[:1400]
                    if excerpt:
                        passages.append(f"### {path_label}" + (f" ({loc})" if loc else "") + f"\n{excerpt}")
                    if len(passages) >= 4:
                        break
    except Exception:
        pass

    # 2. Fallback: if the Space links a local folder that isn't indexed in Knowledge yet,
    # include a concise excerpt of its README/CLAUDE/AGENTS overview so Jarvis still knows the project.
    if not passages and space_folders:
        for folder in space_folders[:2]:
            for doc_name in ("CLAUDE.md", "AGENTS.md", "README.md"):
                doc_path = folder / doc_name
                if doc_path.is_file():
                    try:
                        snippet = doc_path.read_text(encoding="utf-8", errors="replace").strip()[:2200]
                    except OSError:
                        continue
                    if snippet:
                        passages.append(f"### {folder.name}/{doc_name}\n{snippet}")
                        break

    if not passages:
        return []
    return [{
        "name": f"Local Space Context ({space_name})",
        "text": "\n\n".join(passages[:4]),
    }]


class BridgeServer:
    """Thread-safe localhost HTTP/SSE server exposing Jarvis Spaces, Board, and Chat to Chrome."""

    def __init__(
        self,
        config: Config,
        state: State,
        turns_factory: Callable[[], Turns | None],
        *,
        host: str = DEFAULT_BRIDGE_HOST,
        port: int | None = None,
        auth: BridgeAuth | None = None,
    ):
        if host != "127.0.0.1":
            raise JarvisError("Jarvis Chrome bridge may only bind to 127.0.0.1.")
        self.config = config
        self.state = state
        self.board = BoardStore(state)
        self.web_memory = WebMemoryIndex(config.state_dir, config.project)
        self.dev_bridge = ChromeDevBridge()
        self.turns_factory = turns_factory
        # Takes a page's console errors. The window sets it, on any thread.
        self.on_console_report: Callable[[dict[str, Any]], None] | None = None
        self.host = host
        self.port = bridge_port(config) if port is None else int(port)
        self.auth = auth if auth is not None else BridgeAuth(config.state_dir)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def is_running(self) -> bool:
        return self._httpd is not None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def start(self) -> int:
        if self._httpd is not None:
            return self.bound_port
        self.auth.ensure()
        self.board.ensure_default_space()
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return  # Keep stdout/stderr clean in desktop and test runs.

            def _allowed_host(self) -> bool:
                host_header = (self.headers.get("Host") or "").strip().lower()
                port = server_ref.bound_port
                return host_header in {f"127.0.0.1:{port}", f"localhost:{port}"}

            def _origin(self) -> str | None:
                raw = (self.headers.get("Origin") or "").strip()
                return raw or None

            def _cors_headers(self, origin: str | None) -> dict[str, str]:
                if origin and server_ref.auth.is_origin_allowed(origin):
                    return {
                        "Access-Control-Allow-Origin": origin,
                        "Access-Control-Allow-Headers": "Authorization, Content-Type",
                        "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
                        "Vary": "Origin",
                    }
                return {"Vary": "Origin"}

            def _send_json(self, status: int, payload: dict[str, Any], *, origin: str | None = None) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                for key, val in self._cors_headers(origin).items():
                    self.send_header(key, val)
                self.end_headers()
                self.wfile.write(body)

            def _authorize(self) -> tuple[bool, str | None]:
                origin = self._origin()
                if not self._allowed_host():
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_host"})
                    return False, origin
                if not server_ref.auth.is_origin_allowed(origin):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_origin"})
                    return False, origin
                auth_header = (self.headers.get("Authorization") or "").strip()
                token = auth_header.removeprefix("Bearer ").strip() if auth_header.startswith("Bearer ") else ""
                if not server_ref.auth.verify_token(token):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"}, origin=origin)
                    return False, origin
                return True, origin

            def _read_json(self, *, max_bytes: int = MAX_REQUEST_BYTES) -> dict[str, Any]:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    raise JarvisError("Invalid Content-Length.") from None
                if length < 0 or length > max_bytes:
                    raise JarvisError("Request payload is too large.")
                if length == 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise JarvisError("Request body must be valid UTF-8 JSON.") from None
                if not isinstance(data, dict):
                    raise JarvisError("Request JSON must be an object.")
                return data

            def do_OPTIONS(self) -> None:  # noqa: N802
                origin = self._origin()
                if not self._allowed_host() or not server_ref.auth.is_origin_allowed(origin):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_origin"})
                    return
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                for key, val in self._cors_headers(origin).items():
                    self.send_header(key, val)
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                ok, origin = self._authorize()
                if not ok:
                    return
                parsed = urlsplit(self.path)
                path = parsed.path.rstrip("/") or "/"
                query = parse_qs(parsed.query)
                try:
                    if path == "/v1/health":
                        spaces = server_ref.board.list_spaces()
                        default_space = spaces[0]["id"] if spaces else server_ref.board.ensure_default_space()["id"]
                        endpoint = server_ref.config.endpoints.get(server_ref.config.backend)
                        self._send_json(HTTPStatus.OK, {
                            "ok": True,
                            "project": server_ref.config.project,
                            "backend": server_ref.config.backend,
                            "model": endpoint.model if endpoint else "",
                            "context_limit": server_ref.config.context,
                            "space_count": len(spaces),
                            "default_space_id": default_space,
                            "dev_bridge": server_ref.dev_bridge.status(),
                        }, origin=origin)
                        return
                    if path == "/v1/dev/status":
                        self._send_json(HTTPStatus.OK, server_ref.dev_bridge.status(), origin=origin)
                        return
                    if path == "/v1/dev/commands/next":
                        wait_raw = (query.get("wait") or ["15"])[0]
                        try:
                            wait_s = max(0.0, min(25.0, float(wait_raw)))
                        except ValueError:
                            wait_s = 15.0
                        cmd = server_ref.dev_bridge.poll_next(wait_seconds=wait_s)
                        self._send_json(HTTPStatus.OK, {"command": cmd}, origin=origin)
                        return
                    if path == "/v1/spaces":
                        if not server_ref.board.list_spaces():
                            server_ref.board.ensure_default_space()
                        self._send_json(HTTPStatus.OK, {"spaces": server_ref.board.list_spaces()}, origin=origin)
                        return
                    if path == "/v1/cards":
                        space_id = (query.get("space_id") or [None])[0]
                        q = (query.get("q") or [""])[0]
                        include_archived = (query.get("archived") or ["0"])[0] in {"1", "true"}
                        cards = server_ref.board.list_cards(
                            space_id=space_id,
                            include_archived=include_archived,
                            query=q,
                        )
                        self._send_json(HTTPStatus.OK, {"cards": cards}, origin=origin)
                        return
                    if path == "/v1/search/web":
                        q = (query.get("q") or [""])[0].strip()
                        space_id = (query.get("space_id") or [None])[0]
                        limit_raw = (query.get("limit") or ["8"])[0]
                        try:
                            lim = max(1, min(int(limit_raw), 20))
                        except ValueError:
                            lim = 8
                        hits = server_ref.web_memory.search(q, space_id=space_id, limit=lim) if q else []
                        self._send_json(HTTPStatus.OK, {"hits": hits}, origin=origin)
                        return
                    if path == "/v1/conversations":
                        tasks = server_ref.state.list_tasks()[:30]
                        self._send_json(HTTPStatus.OK, {"conversations": [
                            {
                                "id": int(item["id"]),
                                "goal": str(item.get("goal") or ""),
                                "status": str(item.get("status") or "active"),
                                "role": str(item.get("role") or "admin"),
                            }
                            for item in tasks
                        ]}, origin=origin)
                        return
                    conv_match = re.fullmatch(r"/v1/conversations/(\d+)/turns", path)
                    if conv_match:
                        task_id = int(conv_match.group(1))
                        turns_rows = server_ref.state.history(task_id, limit=40)
                        self._send_json(HTTPStatus.OK, {"turns": [
                            {
                                "id": int(row["id"]),
                                "user": str(row.get("user_text") or ""),
                                "assistant": str(row.get("final_text") or ""),
                                "links": row.get("links") or [],
                            }
                            for row in turns_rows
                        ]}, origin=origin)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, origin=origin)
                except JarvisError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, origin=origin)
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"}, origin=origin)

            def do_POST(self) -> None:  # noqa: N802
                ok, origin = self._authorize()
                if not ok:
                    return
                path = urlsplit(self.path).path.rstrip("/") or "/"
                try:
                    dev_result_match = re.fullmatch(r"/v1/dev/commands/([0-9a-f]{32})/result", path)
                    if dev_result_match:
                        body = self._read_json(max_bytes=MAX_DEV_RESULT_BYTES)
                        accepted = server_ref.dev_bridge.submit_result(
                            dev_result_match.group(1),
                            ok=bool(body.get("ok", False)),
                            data=body.get("data") if isinstance(body.get("data"), dict) else {},
                            error=str(body.get("error") or ""),
                        )
                        status_code = HTTPStatus.OK if accepted else HTTPStatus.NOT_FOUND
                        self._send_json(status_code, {"accepted": accepted}, origin=origin)
                        return
                    if path == "/v1/dev/dispatch":
                        # Only local non-browser callers (CLI/Python CodingAgent) may dispatch dev commands.
                        if origin is not None:
                            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_origin"}, origin=origin)
                            return
                        body = self._read_json()
                        action = str(body.get("action") or "").strip()
                        params = body.get("params") if isinstance(body.get("params"), dict) else {}
                        try:
                            timeout_s = float(body.get("timeout", 15.0))
                        except (TypeError, ValueError):
                            timeout_s = 15.0
                        data = server_ref.dev_bridge.dispatch(action, params, timeout=timeout_s)
                        self._send_json(HTTPStatus.OK, {"ok": True, "data": data}, origin=origin)
                        return
                    body = self._read_json()
                    if path == "/v1/spaces":
                        space = server_ref.board.create_space(
                            name=body.get("name", ""),
                            icon=body.get("icon", "folder"),
                            accent=body.get("accent", "#3B82F6"),
                            folders=body.get("folders") or (),
                        )
                        self._send_json(HTTPStatus.CREATED, {"space": space}, origin=origin)
                        return
                    if path == "/v1/cards":
                        snap_id = body.get("snapshot_id")
                        snap_payload = body.get("snapshot")
                        if isinstance(snap_payload, dict) and snap_payload.get("text"):
                            snap = server_ref.board.create_snapshot(
                                url=snap_payload.get("url") or body.get("source_url", ""),
                                title=snap_payload.get("title") or body.get("title", ""),
                                clean_markdown=snap_payload.get("text", ""),
                                extractor_kind=snap_payload.get("kind", "article"),
                                selection_text=snap_payload.get("selection", ""),
                            )
                            snap_id = snap["id"]
                            server_ref.web_memory.index_snapshot(
                                snapshot_id=snap["id"],
                                url=snap["url"],
                                title=snap["title"],
                                domain=snap["domain"],
                                extractor_kind=snap["extractor_kind"],
                                text=snap_payload.get("selection") or snap_payload.get("text", ""),
                                space_id=str(body.get("space_id") or ""),
                                task_id=body.get("task_id") if isinstance(body.get("task_id"), int) else None,
                            )
                        card = server_ref.board.create_card(
                            space_id=body.get("space_id"),
                            kind=body.get("kind", "web"),
                            title=body.get("title", ""),
                            subtitle=body.get("subtitle", ""),
                            summary_md=body.get("summary_md", ""),
                            source_url=body.get("source_url", ""),
                            thumbnail_url=body.get("thumbnail_url", ""),
                            snapshot_id=snap_id,
                            task_id=body.get("task_id"),
                            payload=body.get("payload"),
                            pinned=bool(body.get("pinned", False)),
                        )
                        self._send_json(HTTPStatus.CREATED, {"card": card}, origin=origin)
                        return
                    if path == "/v1/dev/console":
                        report = console_report(body)
                        if server_ref.on_console_report is None:
                            raise JarvisError("Open the Jarvis window to send console errors to it.")
                        server_ref.on_console_report(report)
                        self._send_json(HTTPStatus.OK, {"accepted": len(report["errors"])}, origin=origin)
                        return
                    if path == "/v1/fold/session":
                        self._handle_fold_session(body, origin)
                        return
                    if path == "/v1/chat/stream":
                        self._handle_chat_stream(body, origin)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, origin=origin)
                except (JarvisError, ToolError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, origin=origin)
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"}, origin=origin)

            def do_PATCH(self) -> None:  # noqa: N802
                ok, origin = self._authorize()
                if not ok:
                    return
                path = urlsplit(self.path).path.rstrip("/") or "/"
                try:
                    dev_result_match = re.fullmatch(r"/v1/dev/commands/([0-9a-f]{32})/result", path)
                    if dev_result_match:
                        body = self._read_json(max_bytes=MAX_DEV_RESULT_BYTES)
                        accepted = server_ref.dev_bridge.submit_result(
                            dev_result_match.group(1),
                            ok=bool(body.get("ok", False)),
                            data=body.get("data") if isinstance(body.get("data"), dict) else {},
                            error=str(body.get("error") or ""),
                        )
                        status_code = HTTPStatus.OK if accepted else HTTPStatus.NOT_FOUND
                        self._send_json(status_code, {"accepted": accepted}, origin=origin)
                        return
                    if path == "/v1/dev/dispatch":
                        # Only local non-browser callers (CLI/Python CodingAgent) may dispatch dev commands.
                        if origin is not None:
                            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden_origin"}, origin=origin)
                            return
                        body = self._read_json()
                        action = str(body.get("action") or "").strip()
                        params = body.get("params") if isinstance(body.get("params"), dict) else {}
                        try:
                            timeout_s = float(body.get("timeout", 15.0))
                        except (TypeError, ValueError):
                            timeout_s = 15.0
                        data = server_ref.dev_bridge.dispatch(action, params, timeout=timeout_s)
                        self._send_json(HTTPStatus.OK, {"ok": True, "data": data}, origin=origin)
                        return
                    body = self._read_json()
                    space_match = re.fullmatch(r"/v1/spaces/([A-Za-z0-9_-]+)", path)
                    if space_match:
                        space = server_ref.board.update_space(
                            space_match.group(1),
                            name=body.get("name"),
                            icon=body.get("icon"),
                            accent=body.get("accent"),
                            folders=body.get("folders"),
                        )
                        self._send_json(HTTPStatus.OK, {"space": space}, origin=origin)
                        return
                    card_match = re.fullmatch(r"/v1/cards/([A-Za-z0-9_-]+)", path)
                    if card_match:
                        card = server_ref.board.update_card(
                            card_match.group(1),
                            space_id=body.get("space_id"),
                            title=body.get("title"),
                            subtitle=body.get("subtitle"),
                            summary_md=body.get("summary_md"),
                            pinned=body.get("pinned"),
                            archived=body.get("archived"),
                            payload=body.get("payload"),
                        )
                        self._send_json(HTTPStatus.OK, {"card": card}, origin=origin)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, origin=origin)
                except JarvisError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, origin=origin)
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"}, origin=origin)

            def do_DELETE(self) -> None:  # noqa: N802
                ok, origin = self._authorize()
                if not ok:
                    return
                path = urlsplit(self.path).path.rstrip("/") or "/"
                try:
                    space_match = re.fullmatch(r"/v1/spaces/([A-Za-z0-9_-]+)", path)
                    if space_match:
                        deleted = server_ref.board.delete_space(space_match.group(1))
                        status = HTTPStatus.OK if deleted else HTTPStatus.NOT_FOUND
                        self._send_json(status, {"deleted": deleted}, origin=origin)
                        return
                    card_match = re.fullmatch(r"/v1/cards/([A-Za-z0-9_-]+)", path)
                    if card_match:
                        deleted = server_ref.board.delete_card(card_match.group(1))
                        status = HTTPStatus.OK if deleted else HTTPStatus.NOT_FOUND
                        self._send_json(status, {"deleted": deleted}, origin=origin)
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, origin=origin)
                except JarvisError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, origin=origin)
                except Exception:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"}, origin=origin)

            def _handle_fold_session(self, body: dict[str, Any], origin: str | None) -> None:
                raw_tabs = body.get("tabs")
                if not isinstance(raw_tabs, list) or not raw_tabs:
                    raise JarvisError("Select at least one tab to fold.")
                space_id = body.get("space_id")
                space = server_ref.board.get_space(space_id) if isinstance(space_id, str) and space_id else None
                if space is None:
                    space = server_ref.board.ensure_default_space()
                create_card = bool(body.get("create_card", True))
                start_chat = bool(body.get("start_chat", True))
                index_memory = bool(body.get("index_web_memory", True))

                snapshots: list[dict[str, Any]] = []
                total_tokens = 0
                sources_meta: list[dict[str, str]] = []
                for item in raw_tabs[:MAX_FOLDED_PAGES]:
                    if not isinstance(item, dict):
                        continue
                    text = str(item.get("selection") or item.get("text") or "").strip()
                    if not text:
                        continue
                    snap = server_ref.board.create_snapshot(
                        url=str(item.get("url") or ""),
                        title=str(item.get("title") or ""),
                        clean_markdown=str(item.get("text") or text),
                        extractor_kind=str(item.get("kind") or "article"),
                        selection_text=str(item.get("selection") or ""),
                    )
                    snapshots.append({**snap, "body": text})
                    total_tokens += int(snap["token_estimate"])
                    sources_meta.append({
                        "title": snap["title"],
                        "url": snap["url"],
                        "domain": snap["domain"],
                        "snapshot_id": snap["id"],
                    })

                if not snapshots:
                    raise JarvisError("None of the selected tabs contained readable text.")

                task_id: int | None = None
                if start_chat:
                    first_title = snapshots[0]["title"][:48]
                    goal = f"[{space['name']}] Folded {len(snapshots)} tabs: {first_title}"
                    task_id = server_ref.state.create("admin", goal)

                indexed_chunks = 0
                if index_memory or start_chat:
                    for snap in snapshots:
                        indexed_chunks += server_ref.web_memory.index_snapshot(
                            snapshot_id=snap["id"],
                            url=snap["url"],
                            title=snap["title"],
                            domain=snap["domain"],
                            extractor_kind=snap["extractor_kind"],
                            text=snap["body"],
                            space_id=space["id"] if index_memory else "",
                            task_id=task_id,
                        )

                card = None
                if create_card:
                    bullet_lines = [
                        f"- [{s['title']}]({s['url']}) (`{s['domain']}`)"
                        for s in sources_meta
                    ]
                    card_title = str(body.get("title") or "").strip() or (
                        f"Research Brief · {len(snapshots)} source{'s' if len(snapshots) != 1 else ''}"
                    )
                    card = server_ref.board.create_card(
                        space_id=space["id"],
                        kind="brief",
                        title=card_title,
                        subtitle=f"{len(snapshots)} folded sources · ~{total_tokens} tok",
                        summary_md="\n".join(bullet_lines),
                        source_url=sources_meta[0]["url"],
                        snapshot_id=snapshots[0]["id"],
                        task_id=task_id,
                        payload={"sources": sources_meta, "token_estimate": total_tokens},
                        pinned=False,
                    )

                self._send_json(HTTPStatus.CREATED, {
                    "space_id": space["id"],
                    "task_id": task_id,
                    "card": card,
                    "snapshot_count": len(snapshots),
                    "indexed_chunks": indexed_chunks,
                    "token_estimate": total_tokens,
                    "suggested_prompt": (
                        f"Synthesize these {len(snapshots)} folded tabs for my {space['name']} workspace: "
                        "highlight consensus, disagreements, and concrete takeaways."
                    ),
                }, origin=origin)

            def _handle_chat_stream(self, body: dict[str, Any], origin: str | None) -> None:
                prompt = str(body.get("prompt") or "").replace("\0", "").strip()
                if not prompt:
                    raise JarvisError("Provide a nonempty prompt.")
                turns = server_ref.turns_factory()
                if turns is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "runtime_unavailable"}, origin=origin)
                    return
                mode = str(body.get("mode") or "fast").strip().lower()
                if mode not in {"fast", "thinking"}:
                    mode = "fast"
                online_raw = body.get("online", False)
                online = online_raw if isinstance(online_raw, bool) else None
                space_id = body.get("space_id")
                space = server_ref.board.get_space(space_id) if isinstance(space_id, str) and space_id else None
                raw_folded_input = body.get("folded_pages")
                folded = _format_folded_attachments(raw_folded_input)
                task_id = body.get("task_id")
                if not isinstance(task_id, int) or task_id <= 0:
                    goal_prefix = f"[{space['name']}] " if space else ""
                    task_id = server_ref.state.create("admin", f"{goal_prefix}{prompt[:72]}")

                # Per-chat Web RAG: if folded pages exceed the inline token budget (or >= 2 pages),
                # chunk them into WebMemoryIndex for this task and retrieve top relevant passages.
                folded_tokens = sum(estimate_tokens(item["text"]) for item in folded)
                if folded and (folded_tokens > INLINE_FOLD_TOKEN_LIMIT or len(folded) >= 2):
                    for idx, raw_item in enumerate(raw_folded_input if isinstance(raw_folded_input, list) else ()):
                        if not isinstance(raw_item, dict):
                            continue
                        raw_body = str(raw_item.get("selection") or raw_item.get("text") or "").strip()
                        if not raw_body:
                            continue
                        url, domain = sanitize_http_url(str(raw_item.get("url") or ""), allow_empty=True)
                        server_ref.web_memory.index_snapshot(
                            snapshot_id=f"chat_{task_id}_{idx}",
                            url=url or "https://example.invalid/",
                            title=str(raw_item.get("title") or domain or "Folded Page")[:200],
                            domain=domain or "web",
                            extractor_kind=str(raw_item.get("kind") or "article"),
                            text=raw_body,
                            space_id=space["id"] if space else "",
                            task_id=task_id,
                        )
                    rag_hits = server_ref.web_memory.search(prompt, task_id=task_id, limit=6)
                    if rag_hits:
                        folded = [{
                            "name": f"Folded Web Excerpts ({len(rag_hits)} chunks)",
                            "text": "\n\n".join(
                                f"### {h['title']} ({h['url']})\n{h['text']}" for h in rag_hits
                            ),
                        }]
                elif not folded and server_ref.web_memory.has_task_chunks(task_id):
                    # Follow-up turn in a conversation that has folded web chunks (e.g. from Fold Session).
                    rag_hits = server_ref.web_memory.search(prompt, task_id=task_id, limit=6)
                    if rag_hits:
                        folded = [{
                            "name": f"Folded Session Context ({len(rag_hits)} chunks)",
                            "text": "\n\n".join(
                                f"### {h['title']} ({h['url']})\n{h['text']}" for h in rag_hits
                            ),
                        }]

                if body.get("use_space_knowledge", True):
                    folded.extend(_gather_space_knowledge(server_ref.state, prompt, space))

                events: Queue[tuple[str, dict[str, Any]] | None] = Queue()

                def on_event(event: Any) -> None:
                    if isinstance(event, TokenDeltaEvent):
                        events.put(("delta", {"text": event.text}))
                    elif isinstance(event, PhaseChangedEvent):
                        events.put(("phase", {"phase": event.phase}))
                    elif isinstance(event, EvidenceReadyEvent):
                        events.put(("links", {"links": serialize_links(event.links)}))
                    elif isinstance(event, RunCompletedEvent):
                        events.put(("done", {
                            "status": event.status,
                            "text": event.text,
                            "links": serialize_links(event.links),
                            "untrusted": bool(getattr(turns, "last_turn_untrusted", True)),
                        }))
                        events.put(None)
                    elif isinstance(event, RunCanceledEvent):
                        events.put(("done", {"status": "canceled", "text": event.partial_text}))
                        events.put(None)
                    elif isinstance(event, RunErrorEvent):
                        events.put(("error", {"code": event.code, "message": event.user_message or event.message}))
                        events.put(None)

                turn = DesktopTurn(
                    turns,
                    task_id,
                    prompt,
                    online=online,
                    mode=mode,
                    tool_mode="off",  # Strictly read-only from browser surface.
                    on_event=on_event,
                    attachments=tuple(folded),
                )

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                for key, val in self._cors_headers(origin).items():
                    self.send_header(key, val)
                self.end_headers()

                def send_sse(event_name: str, payload: dict[str, Any]) -> None:
                    frame = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()

                try:
                    send_sse("meta", {
                        "task_id": task_id,
                        "turn_id": turn.turn_id,
                        "folded_count": len(folded),
                        "token_estimate": sum(estimate_tokens(item["text"]) for item in folded),
                    })
                    while True:
                        try:
                            item = events.get(timeout=0.5)
                        except Empty:
                            if turn.done:
                                break
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        if item is None:
                            break
                        send_sse(item[0], item[1])
                except (BrokenPipeError, ConnectionResetError, OSError):
                    turn.cancel.set()

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="jarvis-bridge-api", daemon=True)
        self._thread.start()
        return self.bound_port

    def stop(self, timeout: float = 2.0) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
