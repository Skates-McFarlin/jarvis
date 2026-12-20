"""Hardened browser MCP policy: URL/SSRF validation, tool-split guardrails, profile isolation, and forward proxy."""

from __future__ import annotations

import ipaddress
import re
import select
import shutil
import socket
import socketserver
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from .config import JarvisError
from .public_http import HOST_LABEL, denied, public_ip, public_url, resolve_public
from .tool_schema import ToolError


# Canonical Playwright MCP tool separation: read-only navigation/inspection vs mutating actions.
BROWSER_READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "browser_navigate",
    "browser_navigate_back",
    "browser_snapshot",
    "browser_wait_for",
    "browser_console_messages",
    "browser_network_requests",
    "browser_close",
})

BROWSER_MUTATING_TOOLS: frozenset[str] = frozenset({
    "browser_click",
    "browser_type",
    "browser_fill_form",
    "browser_select_option",
    "browser_press_key",
    "browser_drag",
    "browser_hover",
    "browser_handle_dialog",
    "browser_file_upload",
    "browser_evaluate",
    "browser_run_code",
    "browser_install",
    "browser_tabs",
})

# Default recommended mutating allowlist excludes arbitrary JS/code execution and local file upload.
DEFAULT_BROWSER_MUTATING_TOOLS: tuple[str, ...] = (
    "browser_click",
    "browser_type",
    "browser_fill_form",
    "browser_select_option",
    "browser_press_key",
    "browser_drag",
    "browser_handle_dialog",
)

DEFAULT_BROWSER_READ_ONLY_TOOLS: tuple[str, ...] = (
    "browser_navigate",
    "browser_navigate_back",
    "browser_snapshot",
    "browser_wait_for",
    "browser_console_messages",
    "browser_network_requests",
    "browser_close",
)

_MUTATING_TOOL_RE = re.compile(
    r"(?:^|[_.:-])(click|type|fill|submit|press|key|drag|drop|hover|upload|download|"
    r"dialog|alert|confirm|prompt|eval|evaluate|exec|execute|run_code|script|"
    r"cookie|storage|install|write|delete|remove|clear|post|put|patch|mutate|send|tabs?)(?:$|[_.:-])",
    re.I,
)

# Flags that would attach to or load state from the user's daily browser profile.
FORBIDDEN_PROFILE_FLAGS: frozenset[str] = frozenset({
    "--user-data-dir",
    "--profile-directory",
    "--cdp-endpoint",
    "--connect-over-cdp",
    "--extension",
    "--storage-state",
    "--save-session",
    "--save-storage",
})

_PLAYWRIGHT_MARKERS = ("@playwright/mcp", "playwright-mcp", "mcp-server-playwright")

# Argument keys in browser MCP calls that carry navigation or target URLs.
_URL_ARG_KEYS: frozenset[str] = frozenset({
    "url",
    "uri",
    "href",
    "src",
    "target_url",
    "page_url",
    "start_url",
    "redirect_url",
    "endpoint",
    "origin",
    "location",
})

_NAVIGATE_TOOL_RE = re.compile(r"(?:^|[_.:-])(navigate|goto|open|visit|load)(?:$|[_.:-])", re.I)

_PROXY_HEADER_LIMIT = 16384
_PROXY_SOCKET_TIMEOUT = 5.0


@dataclass(frozen=True)
class AllowedOrigin:
    """An operator-allowlisted HTTP(S) origin (exact scheme, host, and port)."""

    scheme: str
    host: str
    port: int

    def format(self) -> str:
        rendered_host = f"[{self.host}]" if ":" in self.host else self.host
        default_port = 443 if self.scheme == "https" else 80
        suffix = "" if self.port == default_port else f":{self.port}"
        return f"{self.scheme}://{rendered_host}{suffix}"


def _normalize_host(raw_host: str) -> tuple[str, bool]:
    """Return (normalized_host, is_ip) or raise ValueError."""
    trimmed = raw_host.strip()
    if trimmed.startswith("[") and trimmed.endswith("]"):
        trimmed = trimmed[1:-1]
    if not trimmed:
        raise ValueError("Empty host")
    if ":" in trimmed or re.fullmatch(r"[0-9.]+", trimmed):
        ip = ipaddress.ip_address(trimmed)
        if getattr(ip, "scope_id", None) is not None:
            raise ValueError("Scoped IP not allowed")
        return ip.compressed, True
    host = trimmed.rstrip(".").encode("idna").decode("ascii").lower()
    if not host or len(host) > 253 or not all(HOST_LABEL.fullmatch(part) for part in host.split(".")):
        raise ValueError("Invalid hostname")
    return host, False


def parse_allowed_origin(value: Any, label: str = "allowed_origins") -> AllowedOrigin:
    """Validate and normalize one operator-configured browser origin allowlist entry."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 512
        or "\\" in value
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise JarvisError(f"Set each entry in {label} to a valid http:// or https:// origin.")
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            raise ValueError("Unsupported scheme")
        if parsed.username is not None or parsed.password is not None or not parsed.hostname:
            raise ValueError("Credentials or missing host")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("Origin must not include path, query, or fragment")
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
        if not (1 <= port <= 65535):
            raise ValueError("Invalid port")
        host, _ = _normalize_host(parsed.hostname)
    except (ValueError, UnicodeError):
        raise JarvisError(
            f"Set each entry in {label} to a strict origin like 'http://127.0.0.1:3000' without path or credentials."
        ) from None
    return AllowedOrigin(scheme=scheme, host=host, port=port)


def parse_allowed_origins(value: Any, label: str) -> tuple[AllowedOrigin, ...]:
    """Validate a list of operator-configured browser origins."""
    if not isinstance(value, list) or len(value) > 32:
        raise JarvisError(f"Set {label} to a list of at most 32 allowed origins.")
    seen: list[AllowedOrigin] = []
    for item in value:
        origin = parse_allowed_origin(item, label)
        if origin not in seen:
            seen.append(origin)
    return tuple(seen)


def is_mutating_browser_tool(tool_name: str) -> bool:
    """Return True if a browser tool name mutates browser/page state or runs arbitrary code."""
    lowered = tool_name.strip().lower()
    if lowered in BROWSER_READ_ONLY_TOOLS:
        return False
    if lowered in BROWSER_MUTATING_TOOLS:
        return True
    return bool(_MUTATING_TOOL_RE.search(lowered))


def validate_browser_tools(
    read_only_tools: frozenset[str],
    write_tools: frozenset[str],
    label: str,
) -> None:
    """Ensure mutating browser tools cannot be misconfigured under read_only_tools."""
    del write_tools
    bad = sorted(name for name in read_only_tools if is_mutating_browser_tool(name))
    if bad:
        raise JarvisError(
            f"Mutating browser tool(s) {', '.join(bad)} cannot be listed under {label}.read_only_tools; "
            f"move them to {label}.tools so they require confirmation."
        )


def validate_browser_command(command: tuple[str, ...], label: str) -> None:
    """Reject flags that would attach to or read from the user's daily browser profile."""
    for arg in command[1:]:
        flag = arg.split("=", 1)[0].strip().lower()
        if flag in FORBIDDEN_PROFILE_FLAGS:
            raise JarvisError(
                f"{label} must not pass '{flag}'; Jarvis keeps browser contexts ephemeral and isolated "
                "from your daily browser profile."
            )


def is_playwright_mcp_command(command: tuple[str, ...] | list[str]) -> bool:
    """Detect whether a configured command launches Playwright MCP."""
    joined = " ".join(command).lower()
    return any(marker in joined for marker in _PLAYWRIGHT_MARKERS)


def is_origin_allowed(
    scheme: str,
    host: str,
    port: int,
    allowed_origins: tuple[AllowedOrigin, ...] = (),
) -> bool:
    """True when (scheme, host, port) exactly matches an operator-allowlisted origin."""
    try:
        normalized_host, _ = _normalize_host(host)
    except (ValueError, UnicodeError):
        return False
    return any(
        origin.scheme == scheme and origin.host == normalized_host and origin.port == port
        for origin in allowed_origins
    )


def validate_browser_destination(
    scheme: str,
    host: str,
    port: int,
    *,
    allowed_origins: tuple[AllowedOrigin, ...] = (),
    resolve_dns: bool = True,
) -> tuple[str, int, list[Any]]:
    """Validate a browser destination host/port and return (normalized_host, port, resolved_addresses)."""
    scheme_low = scheme.lower()
    if scheme_low not in {"http", "https"} or not isinstance(port, int) or not (1 <= port <= 65535):
        raise denied()
    try:
        normalized_host, is_ip = _normalize_host(host)
    except (ValueError, UnicodeError):
        raise denied() from None

    if is_origin_allowed(scheme_low, normalized_host, port, allowed_origins):
        if not resolve_dns:
            return normalized_host, port, []
        try:
            addresses = socket.getaddrinfo(
                normalized_host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
            )
        except OSError:
            raise denied() from None
        if not addresses:
            raise denied()
        return normalized_host, port, addresses

    # Non-allowlisted destinations must satisfy Jarvis's strict public HTTP(S) policy.
    authority = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    default_port = 443 if scheme_low == "https" else 80
    netloc = authority if port == default_port else f"{authority}:{port}"
    public_url(f"{scheme_low}://{netloc}/")
    if is_ip:
        public_ip(normalized_host)
    if not resolve_dns:
        return normalized_host, port, []
    try:
        addresses = resolve_public(normalized_host, port)
    except OSError:
        raise denied() from None
    return normalized_host, port, addresses


def validate_browser_url(
    value: Any,
    *,
    allowed_origins: tuple[AllowedOrigin, ...] = (),
    resolve_dns: bool = True,
) -> str:
    """Validate a browser URL against public_url()/resolve_public() unless explicitly allowlisted."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 2048
        or "\\" in value
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise denied()
    try:
        parsed = urlsplit(value)
    except ValueError:
        raise denied() from None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or parsed.username is not None or parsed.password is not None or not parsed.hostname:
        raise denied()
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError:
        raise denied() from None

    normalized_host, effective_port, _ = validate_browser_destination(
        scheme,
        parsed.hostname,
        port,
        allowed_origins=allowed_origins,
        resolve_dns=resolve_dns,
    )
    if is_origin_allowed(scheme, normalized_host, effective_port, allowed_origins):
        authority = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
        default_port = 443 if scheme == "https" else 80
        netloc = authority if effective_port == default_port else f"{authority}:{effective_port}"
        path = quote(parsed.path or "/", safe="/%:@!$&'*+,;=-._~")
        query = quote(parsed.query, safe="/%?:@!$&'*+,;=-._~")
        return urlunsplit((scheme, netloc, path, query, ""))
    return public_url(value)


def validate_browser_call_arguments(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    allowed_origins: tuple[AllowedOrigin, ...] = (),
    resolve_dns: bool = True,
) -> dict[str, Any]:
    """Validate URL-bearing arguments in a browser MCP tool call and return sanitized arguments."""
    if not isinstance(arguments, dict):
        raise ToolError("invalid_arguments", "Browser tool arguments must be a JSON object.")

    requires_url = bool(_NAVIGATE_TOOL_RE.search(tool_name)) and not tool_name.lower().endswith("_back")
    found_url = False

    def walk(value: Any, *, key: str | None = None) -> Any:
        nonlocal found_url
        if key is not None and key.lower() in _URL_ARG_KEYS:
            found_url = True
            return validate_browser_url(
                value,
                allowed_origins=allowed_origins,
                resolve_dns=resolve_dns,
            )
        if isinstance(value, dict):
            return {k: walk(v, key=k) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    validated = walk(arguments)
    if requires_url and not found_url:
        raise ToolError("invalid_arguments", f"Browser tool '{tool_name}' requires a valid public HTTP(S) url.")
    return validated


def create_ephemeral_profile_dir() -> Path:
    """Create an isolated temporary directory for one browser MCP session."""
    return Path(tempfile.mkdtemp(prefix="jarvis-browser-profile-"))


def remove_ephemeral_profile_dir(path: Path | None) -> None:
    """Remove an ephemeral browser profile directory, retrying briefly for Windows handle release."""
    if path is None:
        return
    for _ in range(5):
        if not path.exists():
            return
        try:
            shutil.rmtree(path)
            return
        except OSError:
            import time
            time.sleep(0.05)
    shutil.rmtree(path, ignore_errors=True)


def augment_browser_launch(
    launch_cmd: list[str],
    *,
    is_cmd_wrapped: bool,
    proxy_url: str | None,
) -> list[str]:
    """Inject isolation and proxy flags into a Playwright MCP launch command safely."""
    if not is_playwright_mcp_command(launch_cmd):
        return list(launch_cmd)
    updated = list(launch_cmd)
    existing_flags = {arg.split("=", 1)[0].strip().lower() for arg in updated}
    if "--isolated" not in existing_flags:
        updated.append("--isolated")
    if proxy_url is not None and "--proxy-server" not in existing_flags:
        updated.append(f"--proxy-server={proxy_url}")
        # Only pass <-loopback> when not wrapped through cmd.exe (where < and > are redirection metacharacters).
        if not is_cmd_wrapped and "--proxy-bypass" not in existing_flags:
            updated.append("--proxy-bypass=<-loopback>")
    return updated


class _ThreadingProxyServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, proxy: BrowserProxy) -> None:
        self.proxy = proxy
        super().__init__(server_address, handler_class)


class _BrowserProxyHandler(socketserver.StreamRequestHandler):
    def _send_error_response(self, status: str) -> None:
        try:
            self.wfile.write(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii"))
            self.wfile.flush()
        except OSError:
            pass

    def _read_request_head(self) -> tuple[str, list[tuple[str, str]]] | None:
        self.connection.settimeout(_PROXY_SOCKET_TIMEOUT)
        raw = bytearray()
        while len(raw) < _PROXY_HEADER_LIMIT:
            line = self.rfile.readline(_PROXY_HEADER_LIMIT - len(raw) + 1)
            if not line:
                return None
            raw.extend(line)
            if line in {b"\r\n", b"\n"}:
                break
        else:
            return None
        lines = raw.decode("iso-8859-1", errors="replace").splitlines()
        if not lines:
            return None
        request_line = lines[0]
        headers: list[tuple[str, str]] = []
        for header_line in lines[1:]:
            if not header_line:
                break
            if ":" not in header_line:
                continue
            name, value = header_line.split(":", 1)
            headers.append((name.strip(), value.strip()))
        return request_line, headers

    def _connect_pinned(self, addresses: list[Any]) -> socket.socket:
        last_error: OSError | None = None
        for family, kind, proto, _, addr in addresses:
            sock = socket.socket(family, kind, proto)
            try:
                sock.settimeout(self.server.proxy.connect_timeout)
                sock.connect(addr)
                self.server.proxy._register_socket(sock)
                return sock
            except OSError as exc:
                last_error = exc
                sock.close()
        raise last_error or OSError("Failed to connect to upstream")

    def _relay(self, upstream: socket.socket) -> None:
        client = self.connection
        client.setblocking(False)
        upstream.setblocking(False)
        sockets = [client, upstream]
        while not self.server.proxy._closing.is_set():
            try:
                readable, _, exceptional = select.select(sockets, [], sockets, 0.25)
            except (OSError, ValueError):
                break
            if exceptional:
                break
            for src in readable:
                dst = upstream if src is client else client
                try:
                    chunk = src.recv(16384)
                except BlockingIOError:
                    continue
                except OSError:
                    return
                if not chunk:
                    return
                try:
                    dst.setblocking(True)
                    dst.settimeout(self.server.proxy.connect_timeout)
                    dst.sendall(chunk)
                    dst.setblocking(False)
                except OSError:
                    return

    def _handle_connect(self, target: str) -> None:
        if target.startswith("["):
            bracket = target.find("]")
            if bracket < 0 or bracket + 1 >= len(target) or target[bracket + 1] != ":":
                self._send_error_response("400 Bad Request")
                return
            host = target[1:bracket]
            port_str = target[bracket + 2:]
        else:
            if ":" not in target:
                self._send_error_response("400 Bad Request")
                return
            host, port_str = target.rsplit(":", 1)
        try:
            port = int(port_str)
        except ValueError:
            self._send_error_response("400 Bad Request")
            return
        try:
            _, _, addresses = validate_browser_destination(
                "https",
                host,
                port,
                allowed_origins=self.server.proxy.allowed_origins,
                resolve_dns=self.server.proxy.resolve_dns,
            )
        except ToolError:
            self._send_error_response("403 Forbidden")
            return
        if not addresses:
            self._send_error_response("403 Forbidden")
            return
        upstream = None
        try:
            upstream = self._connect_pinned(addresses)
            self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self.wfile.flush()
            self._relay(upstream)
        except OSError:
            self._send_error_response("502 Bad Gateway")
        finally:
            if upstream is not None:
                self.server.proxy._unregister_socket(upstream)

    def _handle_http(self, method: str, target: str, version: str, headers: list[tuple[str, str]]) -> None:
        try:
            parsed = urlsplit(target)
        except ValueError:
            self._send_error_response("400 Bad Request")
            return
        if parsed.scheme.lower() != "http":
            self._send_error_response("403 Forbidden")
            return
        try:
            normalized = validate_browser_url(
                target,
                allowed_origins=self.server.proxy.allowed_origins,
                resolve_dns=self.server.proxy.resolve_dns,
            )
            norm_parsed = urlsplit(normalized)
            port = norm_parsed.port if norm_parsed.port is not None else 80
            _, _, addresses = validate_browser_destination(
                "http",
                norm_parsed.hostname or "",
                port,
                allowed_origins=self.server.proxy.allowed_origins,
                resolve_dns=self.server.proxy.resolve_dns,
            )
        except ToolError:
            self._send_error_response("403 Forbidden")
            return
        if not addresses:
            self._send_error_response("403 Forbidden")
            return

        content_length = 0
        out_headers: list[tuple[str, str]] = []
        has_host = False
        for name, value in headers:
            low = name.lower()
            if low in {"proxy-connection", "proxy-authorization", "connection", "keep-alive"}:
                continue
            if low == "host":
                has_host = True
            if low == "content-length":
                try:
                    content_length = int(value)
                except ValueError:
                    self._send_error_response("400 Bad Request")
                    return
                if content_length < 0 or content_length > 2 * 1024 * 1024:
                    self._send_error_response("413 Content Too Large")
                    return
            out_headers.append((name, value))
        if not has_host:
            out_headers.append(("Host", norm_parsed.netloc))
        out_headers.append(("Connection", "close"))

        body = b""
        if content_length > 0:
            body = self.rfile.read(content_length)
            if len(body) != content_length:
                self._send_error_response("400 Bad Request")
                return

        origin_path = urlunsplit(("", "", norm_parsed.path or "/", norm_parsed.query, ""))
        head_lines = [f"{method} {origin_path} {version}"]
        head_lines.extend(f"{name}: {value}" for name, value in out_headers)
        wire_request = ("\r\n".join(head_lines) + "\r\n\r\n").encode("iso-8859-1", errors="replace") + body

        upstream = None
        try:
            upstream = self._connect_pinned(addresses)
            upstream.settimeout(self.server.proxy.connect_timeout)
            upstream.sendall(wire_request)
            while not self.server.proxy._closing.is_set():
                chunk = upstream.recv(16384)
                if not chunk:
                    break
                self.wfile.write(chunk)
            self.wfile.flush()
        except OSError:
            self._send_error_response("502 Bad Gateway")
        finally:
            if upstream is not None:
                self.server.proxy._unregister_socket(upstream)

    def handle(self) -> None:
        head = self._read_request_head()
        if head is None:
            return
        request_line, headers = head
        parts = request_line.split(" ", 2)
        if len(parts) != 3:
            self._send_error_response("400 Bad Request")
            return
        method, target, version = parts
        if method.upper() == "CONNECT":
            self._handle_connect(target)
        else:
            self._handle_http(method, target, version, headers)


class BrowserProxy:
    """Loopback-only validating HTTP(S) forward proxy enforcing Jarvis's public/allowlist URL policy."""

    def __init__(
        self,
        *,
        allowed_origins: tuple[AllowedOrigin, ...] = (),
        resolve_dns: bool = True,
        connect_timeout: float = _PROXY_SOCKET_TIMEOUT,
    ) -> None:
        self.allowed_origins = allowed_origins
        self.resolve_dns = resolve_dns
        self.connect_timeout = connect_timeout
        self._closing = threading.Event()
        self._sock_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._server = _ThreadingProxyServer(("127.0.0.1", 0), _BrowserProxyHandler, self)
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name=f"jarvis-browser-proxy-{self.port}",
            daemon=True,
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _register_socket(self, sock: socket.socket) -> None:
        with self._sock_lock:
            if self._closing.is_set():
                sock.close()
                raise OSError("Proxy is closing")
            self._active_sockets.add(sock)

    def _unregister_socket(self, sock: socket.socket) -> None:
        with self._sock_lock:
            self._active_sockets.discard(sock)
        try:
            sock.close()
        except OSError:
            pass

    def close(self) -> None:
        if self._closing.is_set():
            return
        self._closing.set()
        with self._sock_lock:
            sockets = list(self._active_sockets)
            self._active_sockets.clear()
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            self._server.shutdown()
        except OSError:
            pass
        try:
            self._server.server_close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)
