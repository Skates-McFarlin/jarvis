"""Bounded public HTTP requests, with DNS validation and a pinned connection per hop."""

import http.client
import ipaddress
import queue
import re
import socket
import ssl
import threading
import time
import zlib
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

from .tool_schema import ToolError


TLS = ssl.create_default_context()
HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I)
NON_PUBLIC_SUFFIXES = (".local", ".localhost", ".internal", ".home.arpa", ".onion", ".invalid", ".test")
READ_CHUNK = 16384


def _content_encoding(headers) -> str:
    raw = headers.get_all("Content-Encoding") if hasattr(headers, "get_all") else None
    if not raw:
        value = headers.get("Content-Encoding")
        raw = [value] if value else []
    encodings = [
        part.strip().lower()
        for header in raw
        for part in header.split(",")
        if part.strip()
    ]
    encodings = [enc for enc in encodings if enc != "identity"]
    if not encodings:
        return "identity"
    if len(encodings) == 1:
        enc = encodings[0]
        if enc in {"gzip", "x-gzip"}:
            return "gzip"
        if enc == "deflate":
            return "deflate"
    raise ToolError("unsupported_encoding", "The public server returned an unsupported content encoding.")


def _too_long(data: bytes = b"") -> ToolError:
    """The size-limit error. It keeps what was read, for a caller that can use the start of a page."""
    error = ToolError("response_limit", "The public server exceeded the response size limit.")
    error.partial_body = data
    return error


def _read_body(response, encoding: str, limit: int) -> bytes:
    if encoding == "identity":
        data = response.read(limit + 1)
        if len(data) > limit:
            raise _too_long(data[:limit])
        if response.length not in {None, 0}:
            raise ToolError("network_error", "The public server returned an incomplete body.")
        return data

    # Bound compressed input too so a zero-output compressed stream cannot exhaust time or memory.
    compressed_limit = limit + max(4096, limit // 4)
    if response.length is not None and response.length > compressed_limit:
        raise ToolError("response_limit", "The public server exceeded the response size limit.")

    out = bytearray()
    compressed_read = 0
    if encoding == "gzip":
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        deflate_fallback = False
    else:
        decomp = zlib.decompressobj(zlib.MAX_WBITS)
        deflate_fallback = True
    initial_raw = bytearray()

    def feed(chunk: bytes) -> None:
        nonlocal decomp, deflate_fallback
        if deflate_fallback:
            if len(initial_raw) + len(chunk) <= READ_CHUNK:
                initial_raw.extend(chunk)
            else:
                deflate_fallback = False
                initial_raw.clear()
        pending = chunk
        while pending:
            remaining = (limit + 1) - len(out)
            if remaining <= 0:
                raise ToolError("response_limit", "The public server exceeded the response size limit.")
            try:
                piece = decomp.decompress(pending, remaining)
            except zlib.error:
                if deflate_fallback and not out and initial_raw:
                    deflate_fallback = False
                    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                    pending = bytes(initial_raw)
                    initial_raw.clear()
                    continue
                raise ToolError("network_error", "The public server returned a corrupted compressed body.") from None
            if piece:
                deflate_fallback = False
                initial_raw.clear()
                out.extend(piece)
                if len(out) > limit:
                    raise _too_long(bytes(out[:limit]))
            if decomp.unconsumed_tail:
                if not piece and len(decomp.unconsumed_tail) == len(pending):
                    raise ToolError("network_error", "The public server returned a corrupted compressed body.")
                pending = decomp.unconsumed_tail
            elif decomp.eof and decomp.unused_data:
                if encoding == "gzip":
                    pending = decomp.unused_data
                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    raise ToolError("network_error", "The public server returned trailing data after compressed body.")
            else:
                pending = b""

    while True:
        step = min(READ_CHUNK, (compressed_limit + 1) - compressed_read)
        if step <= 0:
            raise ToolError("response_limit", "The public server exceeded the response size limit.")
        chunk = response.read(step)
        if not chunk:
            break
        compressed_read += len(chunk)
        if compressed_read > compressed_limit:
            raise ToolError("response_limit", "The public server exceeded the response size limit.")
        feed(chunk)

    if response.length not in {None, 0}:
        raise ToolError("network_error", "The public server returned an incomplete body.")
    if compressed_read == 0:
        return b""
    if not decomp.eof:
        raise ToolError("network_error", "The public server returned an incomplete compressed body.")
    try:
        tail = decomp.flush()
    except zlib.error:
        raise ToolError("network_error", "The public server returned a corrupted compressed body.") from None
    if tail:
        if len(out) + len(tail) > limit:
            raise ToolError("response_limit", "The public server exceeded the response size limit.")
        out.extend(tail)
    return bytes(out)


def denied():
    return ToolError("destination_denied", "The destination is outside public HTTP(S) scope.")


def public_ip(value):
    try:
        ip = ipaddress.ip_address(value)
    except ValueError:
        raise denied() from None
    if (not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local
            or getattr(ip, "scope_id", None) is not None
            or (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo
                                    or ip not in ipaddress.IPv6Network("2000::/3")))):
        raise denied()
    return ip


def public_url(value):
    if (not isinstance(value, str) or len(value) > 2048 or "\\" in value
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value)):
        raise denied()
    try:
        parsed = urlsplit(value)
        port = {"http": 80, "https": 443}.get(parsed.scheme)
        if port is None or parsed.username is not None or not parsed.hostname or parsed.port not in {None, port}:
            raise denied()
        host = parsed.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        if ":" in host or re.fullmatch(r"[0-9.]+", host):
            ip = public_ip(host)
            authority = f"[{ip.compressed}]" if ip.version == 6 else str(ip)
        else:
            if (len(host) > 253 or "." not in host or host.endswith(NON_PUBLIC_SUFFIXES)
                    or not all(HOST_LABEL.fullmatch(part) for part in host.split("."))):
                raise denied()
            authority = host
        # Quote delimiters used by Markdown as well as non-ASCII request bytes.
        path = quote(parsed.path or "/", safe="/%:@!$&'*+,;=-._~")
        query = quote(parsed.query, safe="/%?:@!$&'*+,;=-._~")
        return urlunsplit((parsed.scheme, authority, path, query, ""))
    except (ValueError, UnicodeError):
        raise denied() from None


def resolve_public(host, port):
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if not addresses:
        raise denied()
    for _, _, _, _, address in addresses:
        public_ip(address[0])
    return addresses


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ToolError("canceled", "Web lookup canceled.")


class RequestSocket:
    def __init__(self, deadline):
        self.deadline = deadline
        self.lock = threading.Lock()
        self.sock = None
        self.closed = False

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or self.closed:
            raise TimeoutError
        return remaining

    def attach(self, sock):
        with self.lock:
            self.remaining()
            self.sock = sock

    def close(self):
        with self.lock:
            self.closed = True
            if self.sock is not None:
                try:
                    self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self.sock.close()


@dataclass(frozen=True)
class HttpReply:
    status: int
    headers: dict[str, str]
    body: bytes


class PublicHTTP:
    def request(self, url, *, deadline, cancel, limit, method="GET", headers=None, body=None, media=()):
        url = public_url(url)
        result = queue.Queue(maxsize=1)
        gate = RequestSocket(deadline)

        def exchange():
            try:
                result.put(self.exchange(gate, url, method, headers or {}, body, limit, media))
            except ToolError as exc:
                result.put(exc)
            except TimeoutError:
                result.put(ToolError("timeout", "A web request exceeded its deadline."))
            except (OSError, ValueError, http.client.HTTPException):
                result.put(ToolError("network_error", "The public server could not be reached over HTTP(S)."))

        check_cancel(cancel)
        if deadline <= time.monotonic():
            raise ToolError("timeout", "The web request budget expired.")
        worker = threading.Thread(target=exchange, name="jarvis-public-http", daemon=True)
        worker.start()
        try:
            while True:
                check_cancel(cancel)
                try:
                    reply = result.get(timeout=min(0.05, gate.remaining()))
                except queue.Empty:
                    continue
                if isinstance(reply, ToolError):
                    raise reply
                check_cancel(cancel)
                return reply
        except TimeoutError:
            raise ToolError("timeout", "A web request exceeded its deadline.") from None
        finally:
            # The OS resolver may still be blocked. It cannot open a connection after this closes the gate.
            gate.close()

    def exchange(self, gate, url, method, headers, body, limit, media):
        parsed = urlsplit(url)
        port = 443 if parsed.scheme == "https" else 80
        # Do not use environment proxies or resolve the hostname a second time at connect.
        addresses = resolve_public(parsed.hostname, port)
        path = urlunsplit(("", "", parsed.path, parsed.query, ""))
        for family, kind, protocol, _, address in addresses:
            with socket.socket(family, kind, protocol) as raw:
                gate.attach(raw)
                raw.settimeout(min(gate.remaining(), 2.0))
                try:
                    raw.connect(address)
                except OSError:
                    continue
                raw.settimeout(gate.remaining())
                if parsed.scheme == "https":
                    with TLS.wrap_socket(raw, server_hostname=parsed.hostname, do_handshake_on_connect=False) as secured:
                        gate.attach(secured)
                        secured.settimeout(gate.remaining())
                        secured.do_handshake()
                        return self.read_response(secured, parsed.netloc, method, path, headers, body, limit, media)
                return self.read_response(raw, parsed.netloc, method, path, headers, body, limit, media)
        raise OSError("Connection failed")

    @staticmethod
    def read_response(sock, host, method, path, headers, body, limit, media):
        connection = http.client.HTTPConnection(host)
        connection.auto_open = False
        connection.sock = sock
        try:
            connection.request(method, path, body, {"User-Agent": "Jarvis/1.0", "Accept-Encoding": "gzip, deflate",
                                                    "Connection": "close", **headers})
            with connection.getresponse() as response:
                status = response.status
                fields = {key: response.getheader(key, "") for key in ("Location", "Content-Type")}
                if status != 200:
                    return HttpReply(status, fields, b"")
                if response.headers.get_content_type() not in media:
                    raise ToolError("unsupported_page", "The public server returned an unsupported content type.")
                encoding = _content_encoding(response.headers)
                try:
                    data = _read_body(response, encoding, limit)
                except ToolError as exc:
                    if body_start := getattr(exc, "partial_body", None):
                        exc.partial = HttpReply(status, fields, body_start)
                    raise
                return HttpReply(status, fields, data)
        finally:
            connection.close()
