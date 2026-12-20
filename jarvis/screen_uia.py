"""Read a window's controls from the Windows UI Automation tree, without taking pixels."""

import ctypes as ct
import queue
import re
import sys
import threading
import time
import unicodedata
from contextlib import contextmanager
from ctypes import wintypes as w
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit, urlunsplit

from .public_http import check_cancel
from .screen_capture import Rect, physical_pixels, windows_api
from .tool_schema import ToolError


READ_SECONDS = 3.0
MAX_ELEMENTS = 1500
MAX_NODES = 20_000
MAX_TEXT = 4000  # Characters kept from one document, editor or terminal.
MAX_SELECTION = 8000
MAX_URL = 512
MAX_TEXT_READS = 12
MAX_PARENTS = 12  # How far out from the focused control to look for selected text.
MIN_CONTROLS = 3
GRACE_SECONDS = 0.2
# Chromium builds its tree only after the first client asks, so an empty first read is worth repeating.
SETTLE_SECONDS = 1.2

ROLES = {
    50000: "button", 50001: "calendar", 50002: "checkbox", 50003: "combo box", 50004: "edit", 50005: "link",
    50006: "image", 50007: "list item", 50008: "list", 50009: "menu", 50010: "menu bar", 50011: "menu item",
    50012: "progress bar", 50013: "radio button", 50014: "scroll bar", 50015: "slider", 50016: "spinner",
    50017: "status bar", 50018: "tab list", 50019: "tab", 50020: "text", 50021: "toolbar", 50022: "tooltip",
    50023: "tree", 50024: "tree item", 50025: "custom", 50026: "group", 50027: "thumb", 50028: "data grid",
    50029: "data item", 50030: "document", 50031: "split button", 50032: "window", 50033: "pane", 50034: "header",
    50035: "header item", 50036: "table", 50037: "title bar", 50038: "separator", 50039: "semantic zoom",
    50040: "app bar",
}
# Window furniture says nothing about what the app is showing.
FURNITURE = {"title bar", "scroll bar", "thumb", "separator"}
# A large leaf of one of these roles with no text in or over it is drawn by the app itself.
DRAWN = {"pane", "custom", "image", "group", "document", "window"}
TEXT_ROLES = {"edit", "document", "text", "custom"}
# These often hold one child that repeats their name, such as a list item around its link.
WRAPPERS = {"list item", "data item", "tree item", "group", "pane", "custom", "header item"}
ADDRESS = re.compile(r"[a-z][\w+.-]*:\S*", re.I)
DOCUMENT_SCHEMES = {"http", "https"}
_UNSAFE_URL_MARKERS = re.compile(r"<<<|>>>|<\|[^|]{1,40}\|>")

NAME, CONTROL_TYPE, HAS_FOCUS, IS_ENABLED, IS_PASSWORD, IS_OFFSCREEN, BOUNDS = (
    30005, 30003, 30008, 30010, 30019, 30022, 30001)
VALUE, TOGGLE_AVAILABLE, TOGGLE_STATE, IS_SELECTED = 30045, 30041, 30086, 30079
TEXT_AVAILABLE, TEXT_PATTERN = 30040, 10014
PROPERTIES = (NAME, CONTROL_TYPE, HAS_FOCUS, IS_ENABLED, IS_PASSWORD, IS_OFFSCREEN, BOUNDS, VALUE,
              TOGGLE_AVAILABLE, TOGGLE_STATE, IS_SELECTED, TEXT_AVAILABLE)


@dataclass(frozen=True)
class Control:
    role: str
    name: str
    rect: Rect
    value: str = ""
    depth: int = 0
    focused: bool = False
    states: tuple[str, ...] = ()
    leaf: bool = True

    def describe(self):
        """One compact line for the prompt and the evidence list."""
        parts = [self.role]
        if self.name:
            parts.append(f'"{self.name}"')
        if self.value:
            parts.append(f"value: {self.value}")
        states = (("focused",) if self.focused else ()) + self.states
        return " ".join(parts) + (f" ({', '.join(states)})" if states else "")


@dataclass(frozen=True)
class DocumentURL:
    """Sanitized URL metadata for an active browser document (credentials, query, and fragment stripped)."""

    url: str
    scheme: str
    host: str
    path: str = "/"


def parse_document_url(raw: str) -> DocumentURL | None:
    """Parse and sanitize a browser document URL, returning None for unsupported or unsafe addresses."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if (not text or not ADDRESS.fullmatch(text)
            or any(unicodedata.category(ch).startswith("C") for ch in text)
            or _UNSAFE_URL_MARKERS.search(text)):
        return None
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if scheme not in DOCUMENT_SCHEMES or not host or any(ch.isspace() for ch in host):
        return None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"
    path = parsed.path or "/"
    prefix = f"{scheme}://{netloc}"
    if len(prefix) >= MAX_URL:
        return None
    if len(prefix) + len(path) > MAX_URL:
        path = path[:MAX_URL - len(prefix)]
    safe_url = urlunsplit((scheme, netloc, path, "", ""))
    return DocumentURL(url=safe_url, scheme=scheme, host=host, path=path)


@dataclass
class WindowTree:
    title: str
    bounds: Rect
    controls: list[Control] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: float = 0
    selection: str = ""  # Text selected in the window's document, such as a web page.
    document_url: str = ""  # Sanitized URL of the active browser document, if any.
    document: DocumentURL | None = None  # Structured URL metadata (scheme, host, path, url).

    def __post_init__(self):
        raw = self.document.url if self.document is not None else self.document_url
        if raw:
            parsed = parse_document_url(raw)
            self.document = parsed
            self.document_url = parsed.url if parsed is not None else ""
        else:
            self.document = None
            self.document_url = ""

    def within(self, region):
        """Keep the controls that lie mostly inside a crop."""
        kept = [c for c in self.controls if c.rect.intersection(region).area * 2 >= c.rect.area]
        return WindowTree(self.title, region, kept, self.truncated, self.elapsed_ms,
                          document_url=self.document_url, document=self.document)

    def readable(self):
        return [c for c in self.controls if c.name or c.value]

    def usable(self):
        """False when the app draws its own content, so the tree holds little or none of what is visible."""
        text = self.readable()
        if sum(len(c.value) for c in text) < 40:
            # With everything in one band, such as a toolbar, the rest of the window is drawn by the app.
            bands = {row_of(c.rect, self.bounds) for c in text if c.leaf} - {None}
            if len(text) < MIN_CONTROLS or len(bands) < 2:
                return False
        for drawn in self.controls:
            if not drawn.leaf or drawn.value or drawn.role not in DRAWN:
                continue
            if drawn.rect.intersection(self.bounds).area * 2 < self.bounds.area:
                continue
            # Layout panes often sit under or over real controls, so look at how far down those controls reach.
            # Caption buttons, a toolbar and a status bar around an empty middle are still a canvas.
            rows = {row_of(c.rect, drawn.rect) for c in text if c is not drawn and c.leaf}
            if len(rows - {None}) < 3:
                return False
        return True


def row_of(rect, area):
    """Which sixth of an area, from the top, holds the middle of a control. None when it is outside."""
    x, y = rect.x + rect.width // 2, rect.y + rect.height // 2
    if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
        return None
    return (y - area.y) * 6 // area.height


def clean(text, limit):
    """Drop control, private-use icon-font and object-placeholder characters, and fold whitespace."""
    text = "".join(char if not unicodedata.category(char).startswith("C") else " " if char in "\r\n\t" else ""
                   for char in text.replace("￼", " "))
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def clean_lines(text, limit):
    """Clean each line on its own, keeping line breaks and indentation."""
    rows = []
    for row in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        words = clean(row, limit)
        indent = len(row) - len(row.lstrip(" "))
        if words:
            rows.append(" " * min(indent, 12) + words)
    text = "\n".join(rows)
    text = text.strip() if len(rows) == 1 else text
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


# -- COM -------------------------------------------------------------------
# Method numbers are vtable slots from UIAutomationClient.h. The interfaces are frozen, so they never move.

class Guid(ct.Structure):
    _fields_ = [("a", w.DWORD), ("b", w.WORD), ("c", w.WORD), ("d", ct.c_ubyte * 8)]


class Variant(ct.Structure):
    _fields_ = [("kind", ct.c_ushort), ("reserved", ct.c_ushort * 3), ("data", ct.c_void_p), ("extra", ct.c_void_p)]


def invoke(pointer, slot, *args, types=()):
    return ct.WINFUNCTYPE(ct.HRESULT, *types)(slot, "uia")(pointer, *args)


def release(pointer):
    if pointer:
        ct.WINFUNCTYPE(ct.c_ulong)(2, "Release")(pointer)


def fetch(pointer, slot, *args, types=(), out=ct.c_void_p):
    result = out()
    invoke(pointer, slot, *args, ct.byref(result), types=(*types, ct.POINTER(out)))
    return result


@contextmanager
def held(pointer):
    try:
        yield pointer
    finally:
        release(pointer)


class Automation:
    """One COM client. Create, use and close it on a single thread."""

    def __init__(self, timeout):
        self.ole, self.oleaut = ct.OleDLL("ole32"), ct.WinDLL("oleaut32")
        self.oleaut.SysStringLen.argtypes = self.oleaut.SysFreeString.argtypes = (ct.c_void_p,)
        self.oleaut.VariantClear.argtypes = (ct.POINTER(Variant),)
        self.client = self.request = None
        self.ole.CoInitializeEx(None, 0)  # Multithreaded, as UI Automation clients require.
        try:
            class_id, interface_id = Guid(), Guid()
            self.ole.CLSIDFromString(w.LPCWSTR("{e22ad333-b25f-460c-83d0-0581107395c9}"), ct.byref(class_id))
            self.ole.CLSIDFromString(w.LPCWSTR("{34723aff-0c9d-49d0-9896-7ab52df8cd8a}"), ct.byref(interface_id))
            client = ct.c_void_p()
            self.ole.CoCreateInstance(ct.byref(class_id), None, 1, ct.byref(interface_id), ct.byref(client))
            self.client = client
            # A hung app must not hold this thread for the 20 second default.
            limit = max(1, int(timeout * 1000))
            invoke(client, 61, limit, types=(w.DWORD,))  # put_ConnectionTimeout
            invoke(client, 63, limit, types=(w.DWORD,))  # put_TransactionTimeout
            self.request = fetch(client, 20)  # CreateCacheRequest
            for number in PROPERTIES:
                invoke(self.request, 3, number, types=(ct.c_int,))  # AddProperty
            invoke(self.request, 7, 7, types=(ct.c_int,))  # put_TreeScope(Subtree)
        except BaseException:
            self.close()
            raise

    def close(self):
        release(self.request)
        release(self.client)
        self.request = self.client = None
        self.ole.CoUninitialize()

    def root(self, handle):
        """Fetch the whole tree with its properties in one cross-process call."""
        return fetch(self.client, 10, handle, self.request, types=(w.HWND, ct.c_void_p))

    def string(self, value):
        if not value:
            return ""
        try:
            return ct.wstring_at(value, self.oleaut.SysStringLen(value))
        finally:
            self.oleaut.SysFreeString(value)

    def value(self, element, number, *, live=False):
        """A property from the cached tree, or asked of the app now with live."""
        result = fetch(element, 10 if live else 12, number, types=(ct.c_int,), out=Variant)
        try:
            if result.kind == 8:  # VT_BSTR
                return ct.wstring_at(result.data, self.oleaut.SysStringLen(result.data)) if result.data else ""
            if result.kind == 11:  # VT_BOOL
                return bool((result.data or 0) & 0xFFFF)
            if result.kind == 3:  # VT_I4
                return (result.data or 0) & 0xFFFFFFFF
            return None
        finally:
            self.oleaut.VariantClear(ct.byref(result))

    def rect(self, element):
        box = fetch(element, 75, out=w.RECT)
        return Rect(box.left, box.top, box.right - box.left, box.bottom - box.top)

    @contextmanager
    def children(self, element):
        with held(fetch(element, 19)) as array:
            yield ((fetch(array, 4, index, types=(ct.c_int,)) for index in range(fetch(array, 3, out=ct.c_int).value))
                   if array else iter(()))

    def visible_text(self, element):
        """The text scrolled into view. A document's full text can be far larger than the screen."""
        return self.text(element, 6, MAX_TEXT)  # GetVisibleRanges

    def selection(self, element):
        return clean_lines(self.text(element, 5, MAX_SELECTION + 1), MAX_SELECTION).strip()  # GetSelection

    def focused(self):
        """The control with keyboard focus, then each control around it. Release none of them."""
        with held(fetch(self.client, 16)) as walker:  # get_RawViewWalker
            element = fetch(self.client, 8)  # GetFocusedElement
            for _ in range(MAX_PARENTS):
                if not element:
                    break
                with held(element):
                    yield element
                    element = fetch(walker, 3, element, types=(ct.c_void_p,))  # GetParentElement
            release(element)

    def text(self, element, slot, limit):
        with held(fetch(element, 16, TEXT_PATTERN, types=(ct.c_int,))) as pattern:
            if not pattern:
                return ""
            with held(fetch(pattern, slot)) as ranges:
                parts, room = [], limit
                for index in range(fetch(ranges, 3, out=ct.c_int).value if ranges else 0):
                    with held(fetch(ranges, 4, index, types=(ct.c_int,))) as part:
                        parts.append(self.string(fetch(part, 12, room, types=(ct.c_int,))))
                    room -= len(parts[-1])
                    if room <= 0:
                        break
                return "\n".join(parts)


class TreeReader:
    def __init__(self, automation, bounds, deadline, stop):
        self.automation, self.bounds, self.deadline, self.stop = automation, bounds, deadline, stop
        self.controls, self.nodes, self.text_reads, self.truncated = [], 0, 0, False
        self.selection = ""
        self.document: DocumentURL | None = None
        self._document_rank: tuple[int, int] | None = None

    def _record_document_url(self, element, rect, level):
        raw = self.automation.value(element, VALUE) or ""
        parsed = parse_document_url(raw) if isinstance(raw, str) else None
        if parsed is None:
            return
        rank = (rect.intersection(self.bounds).area, -level)
        if self._document_rank is None or rank > self._document_rank:
            self._document_rank = rank
            self.document = parsed

    def full(self):
        if (self.nodes >= MAX_NODES or len(self.controls) >= MAX_ELEMENTS or self.stop.is_set()
                or time.monotonic() >= self.deadline):
            self.truncated = True
        return self.truncated

    def walk(self, element, depth=0, parent_name="", level=0):
        """Add this element and its descendants in reading order. Returns how many were added."""
        if self.full() or level > 200:
            return 0
        self.nodes += 1
        get = self.automation.value
        role = ROLES.get(get(element, CONTROL_TYPE), "custom")
        if role in FURNITURE:
            return 0  # Includes the minimize, maximize and close buttons inside a title bar.
        rect = self.automation.rect(element)
        shown = rect.intersection(self.bounds).area > 0 and not get(element, IS_OFFSCREEN)
        name = clean(get(element, NAME) or "", 200)
        if role == "document" and shown and not get(element, IS_PASSWORD):
            if not self.selection and get(element, TEXT_AVAILABLE):
                try:
                    self.selection = self.automation.selection(element)
                except OSError:
                    pass  # The document has no selection to report.
            self._record_document_url(element, rect, level)
        start, index = len(self.controls), None
        if shown and level:
            # A label inside a button or link usually repeats its parent's name.
            repeated = role in {"text", "image"} and name and name == parent_name
            if not repeated:
                index = start
                self.controls.append(self.control(element, role, name, rect, depth))
        nested = depth + bool(index is not None and name)
        with self.automation.children(element) as children:
            for child in children:
                with held(child):
                    self.walk(child, nested, name if shown else parent_name, level + 1)
        if index is None:
            return len(self.controls) - start
        leaf = len(self.controls) == index + 1
        control = self.controls[index]
        if leaf and role in TEXT_ROLES and not control.value:
            control = self.with_text(element, control)
        # Unnamed containers only add noise, but a large unnamed leaf shows that the app draws its own content.
        large = rect.intersection(self.bounds).area * 2 >= self.bounds.area
        if control.name or control.value or control.focused or (leaf and role in DRAWN and large):
            self.controls[index] = replace(control, leaf=leaf)
            if (role in WRAPPERS and not leaf and not control.value and not control.states and not control.focused
                    and self.controls[index + 1].name == name):
                del self.controls[index]
        else:
            del self.controls[index]
        return len(self.controls) - start

    def control(self, element, role, name, rect, depth):
        get = self.automation.value
        states, value = [], ""
        if get(element, IS_PASSWORD):
            states.append("password, hidden")
        else:
            # Links report their href here; web documents expose their sanitized URL via WindowTree.document.
            raw = "" if role == "link" else get(element, VALUE) or ""
            value = "" if role == "document" and ADDRESS.fullmatch(raw) else clean_lines(raw, MAX_TEXT)
        if get(element, TOGGLE_AVAILABLE):
            states.append({0: "off", 1: "on"}.get(get(element, TOGGLE_STATE), "mixed"))
        if get(element, IS_SELECTED):
            states.append("selected")
        if get(element, IS_ENABLED) is False:
            states.append("disabled")
        return Control(role, name, rect, "" if value == name else value, depth,
                       bool(get(element, HAS_FOCUS)), tuple(states))

    def with_text(self, element, control):
        get = self.automation.value
        if (self.text_reads >= MAX_TEXT_READS or self.full() or get(element, IS_PASSWORD)
                or not get(element, TEXT_AVAILABLE)):
            return control
        self.text_reads += 1
        try:
            text = clean_lines(self.automation.visible_text(element), MAX_TEXT)
        except OSError:
            return control  # The control went away or does not support visible ranges.
        return replace(control, value="" if text == control.name else text)


def read_tree(handle, bounds, title, deadline, stop):
    started = time.monotonic()
    user = windows_api()
    with physical_pixels(user):
        automation = Automation(deadline - started)
        try:
            settle = min(deadline, started + SETTLE_SECONDS)
            while True:
                reader = TreeReader(automation, bounds, deadline, stop)
                with held(automation.root(handle)) as root:
                    reader.walk(root)
                tree = WindowTree(title, bounds, reader.controls, reader.truncated,
                                  selection=reader.selection, document=reader.document)
                if tree.usable() or stop.is_set() or time.monotonic() + 0.2 >= settle:
                    break
                time.sleep(0.2)
        finally:
            automation.close()
    tree.elapsed_ms = round((time.monotonic() - started) * 1000, 2)
    return tree


class TreeRead:
    """A tree read running on its own thread, because a hung app can block inside the COM call."""

    def __init__(self, handle, bounds, title="", *, seconds=READ_SECONDS, reader=read_tree):
        if sys.platform != "win32":
            raise ToolError("uia_unavailable", "Reading window controls requires Windows.")
        self.deadline = time.monotonic() + seconds
        self.stop = threading.Event()
        self.result = queue.Queue(maxsize=1)

        def read():
            try:
                self.result.put((reader(handle, bounds, title, self.deadline, self.stop), None))
            except Exception as exc:
                self.result.put((None, exc))

        self.thread = threading.Thread(target=read, name="jarvis-uia", daemon=True)
        self.thread.start()

    @property
    def done(self):
        return not self.result.empty() or time.monotonic() >= self.deadline + GRACE_SECONDS

    def wait(self, cancel=None):
        try:
            while True:
                check_cancel(cancel)
                remaining = self.deadline + GRACE_SECONDS - time.monotonic()
                if remaining <= 0:
                    raise ToolError("uia_timeout", "The window did not report its controls in time.")
                try:
                    tree, error = self.result.get(timeout=min(0.05, remaining))
                    break
                except queue.Empty:
                    continue
        finally:
            self.stop.set()
        if error is not None:
            raise ToolError("uia_unavailable", "Windows could not read this window's controls.") from error
        return tree


def start_read(desktop, request, *, seconds=READ_SECONDS):
    """Start reading the selected window. None for a whole monitor, which has no single tree."""
    if request.target not in {"foreground", "window"}:
        return None
    with physical_pixels(desktop.user):
        handle = desktop.handle(request)
        bounds = desktop.window_bounds(handle)
    return TreeRead(handle, bounds, desktop.title(handle), seconds=seconds)
