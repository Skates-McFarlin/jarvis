"""Bounded local file and clipboard operations for the tool executor."""

import ctypes
import os
import re
import tempfile
import time
from contextlib import ExitStack, contextmanager
from ctypes import wintypes
from pathlib import Path, PureWindowsPath

from .tool_schema import ToolError


MAX_BYTES = 12288
RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]|CONIN\$|CONOUT\$)$", re.I)
INVALID = re.compile(r'[<>:"|?*\x00-\x1f]')


def relative_parts(value, *, draft=False, extensions=(".md", ".txt")):
    parts = re.split(r"[/\\]", value)
    parsed = PureWindowsPath(value)
    if parsed.anchor or any(
        part in {"", ".", ".."} or part.endswith((" ", ".")) or INVALID.search(part)
        or RESERVED.fullmatch(part.split(".")[0].rstrip(" "))
        for part in parts
    ):
        raise ToolError("path_denied", "Use a regular relative path inside the configured tool directory.")
    if (draft and len(parts) != 1) or (extensions is not None and
                                       PureWindowsPath(parts[-1]).suffix.lower() not in extensions):
        kinds = " or ".join(extensions or (".md", ".txt"))
        raise ToolError("path_denied", f"Use a {kinds} file. Drafts require a single filename.")
    return parts


def scoped_parts(root, value, *, draft=False, extensions=(".md", ".txt"), strip_root_name=False):
    """Relative parts of value inside root.

    value is a relative path, an absolute Windows path that resolves inside root, or with strip_root_name a path
    that starts with root's own folder name (such as drafts/name.csv). Handle checks happen when the file opens.
    """
    parsed = PureWindowsPath(value)
    if parsed.anchor:
        if not re.fullmatch(r"[A-Za-z]:\\", parsed.anchor):
            raise ToolError("path_denied", "Use a regular relative path inside the configured tool directory.")
        # Validate the given components first, so "..", trailing dots and device names are refused, not resolved.
        relative_parts(value[len(parsed.anchor):], extensions=extensions)
        base, full = os.path.abspath(root), os.path.abspath(value)
        if not os.path.normcase(full).startswith(os.path.normcase(base.rstrip("\\")) + "\\"):
            raise ToolError("path_denied", "The path is outside the configured tool directory.")
        value = full[len(base.rstrip("\\")) + 1:]
    elif strip_root_name:
        head, *rest = re.split(r"[/\\]", value, maxsplit=1)
        if rest and rest[0] and head.casefold() == Path(root).name.casefold():
            value = rest[0]
    return relative_parts(value, draft=draft, extensions=extensions)


def utf8_bytes(text):
    try:
        data = text.encode("utf-8")
    except UnicodeError:
        raise ToolError("invalid_text", "Text must be valid Unicode.") from None
    if len(data) > MAX_BYTES or "\0" in text:
        raise ToolError("invalid_text", f"Text must fit in {MAX_BYTES} UTF-8 bytes and contain no NUL.")
    return data


def decode_text(data, limit=MAX_BYTES):
    if len(data) > limit:
        raise ToolError("size_limit", f"Source exceeds the {limit}-byte limit.")
    try:
        result = data.decode("utf-8-sig")
    except UnicodeError:
        raise ToolError("invalid_text", "Source must be UTF-8 text.") from None
    if limit <= MAX_BYTES:
        utf8_bytes(result)
    elif "\0" in result:
        raise ToolError("invalid_text", "Source must contain no NUL.")
    return result


def win_api(dll, name, result, *args):
    function = getattr(ctypes.WinDLL(dll, use_last_error=True), name)
    function.restype, function.argtypes = result, args
    return function


class FileInfo(ctypes.Structure):
    _fields_ = [
        ("attributes", wintypes.DWORD), ("created", wintypes.FILETIME), ("accessed", wintypes.FILETIME),
        ("written", wintypes.FILETIME), ("volume", wintypes.DWORD), ("size_high", wintypes.DWORD),
        ("size_low", wintypes.DWORD), ("links", wintypes.DWORD),
        ("index_high", wintypes.DWORD), ("index_low", wintypes.DWORD),
    ]


@contextmanager
def win_open(path, *, directory=False, writable=False):
    # OPEN_REPARSE_POINT checks the actual entry. With no FILE_SHARE_DELETE, a pinned
    # directory cannot be swapped out while the child path is being opened or published.
    if directory:
        access, sharing, flags = 0x80, 0x1, 0x02200000
    else:
        access, sharing, flags = 0x80000000, 0x1, 0x00200000
        if writable:
            access, sharing = access | 0x40000000, 0
    create = win_api("kernel32", "CreateFileW", wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD,
                     wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    close = win_api("kernel32", "CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    get_info = win_api("kernel32", "GetFileInformationByHandle", wintypes.BOOL,
                       wintypes.HANDLE, ctypes.POINTER(FileInfo))
    handle = create(str(path), access, sharing, None, 3, flags, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = FileInfo()
        if not get_info(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if (info.attributes & 0x400 or bool(info.attributes & 0x10) != directory
                or (not directory and info.links != 1)):
            raise ToolError("path_denied", "Linked paths and non-regular files are outside the tool scope.")
        if directory:
            yield (info.volume, info.index_high, info.index_low)
        else:
            import msvcrt
            fd = msvcrt.open_osfhandle(handle, (os.O_RDWR if writable else os.O_RDONLY) | os.O_BINARY)
            handle = None  # The descriptor now owns the handle.
            with os.fdopen(fd, "r+b" if writable else "rb") as source:
                yield source
    finally:
        if handle is not None:
            close(handle)


@contextmanager
def pinned_directory(path, *, create=False):
    if os.name != "nt" or not re.fullmatch(r"[A-Za-z]:\\", path.anchor):
        raise ToolError("path_denied", "Set a tool directory on a local Windows drive.")
    drive_type = win_api("kernel32", "GetDriveTypeW", wintypes.UINT, wintypes.LPCWSTR)
    if drive_type(path.anchor) not in {2, 3, 6}:
        raise ToolError("path_denied", "Network drives and device paths are outside the tool scope.")
    current = Path(path.anchor)
    with ExitStack() as stack:
        for part in path.parts[1:]:
            current /= part
            if create:
                current.mkdir(exist_ok=True)
            stack.enter_context(win_open(current, directory=True))
        yield path


def read_file(root, value, *, limit=MAX_BYTES, **scope):
    """Read one UTF-8 file under root. scope takes scoped_parts options. Returns (relative name, text)."""
    parts = scoped_parts(root, value, **scope)
    target = root.joinpath(*parts)
    with pinned_directory(target.parent), win_open(target) as handle:
        return "/".join(parts), decode_text(handle.read(limit + 1), limit)


def publish_draft(root, name, data):
    target = root / relative_parts(name, draft=True)[0]
    with pinned_directory(root, create=True):
        fd, stage = tempfile.mkstemp(dir=root, prefix=".draft-")
        try:
            with os.fdopen(fd, "wb") as staged:
                staged.write(data)
                staged.flush()
                os.fsync(staged.fileno())
            try:
                # Both paths are on the same volume. Windows rename fails on an existing destination.
                os.rename(stage, target)
            except FileExistsError:
                with win_open(target) as current:
                    if current.read(MAX_BYTES + 1) == data:
                        return "already_present"
                raise ToolError("draft_conflict", "A draft with that name already contains different text.")
        finally:
            Path(stage).unlink(missing_ok=True)
    return "created"


@contextmanager
def win_clipboard(timeout, *, write=False):
    if os.name != "nt":
        raise ToolError("clipboard_unavailable", "The system clipboard requires Windows.")
    handle_type = wintypes.HANDLE
    open_clipboard = win_api("user32", "OpenClipboard", wintypes.BOOL, wintypes.HWND)
    close_clipboard = win_api("user32", "CloseClipboard", wintypes.BOOL)
    destroy_window = win_api("user32", "DestroyWindow", wintypes.BOOL, wintypes.HWND)
    window = None
    if write:
        create_window = win_api(
            "user32", "CreateWindowExW", wintypes.HWND, wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
            wintypes.DWORD, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, handle_type, handle_type, ctypes.c_void_p,
        )
        window = create_window(0, "STATIC", "Jarvis Clipboard", 0, 0, 0, 0, 0, None, None, None, None)
        if not window:
            raise ToolError("clipboard_unavailable", "Windows could not open a clipboard owner window.")
    try:
        deadline = time.monotonic() + timeout
        while not open_clipboard(window):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolError("timeout", "The Windows clipboard stayed busy until the deadline.")
            time.sleep(min(remaining, 0.02))
        try:
            yield
        finally:
            close_clipboard()
    finally:
        if window:
            destroy_window(window)


@contextmanager
def locked_memory(handle):
    lock = win_api("kernel32", "GlobalLock", ctypes.c_void_p, wintypes.HANDLE)
    unlock = win_api("kernel32", "GlobalUnlock", wintypes.BOOL, wintypes.HANDLE)
    pointer = lock(handle)
    if not pointer:
        raise ToolError("clipboard_unavailable", "Windows could not access clipboard memory.")
    try:
        yield pointer
    finally:
        unlock(handle)


def clipboard_read(timeout, fixture=None):
    if fixture is not None:
        with fixture.open("rb") as handle:
            return decode_text(handle.read(MAX_BYTES + 1))
    with win_clipboard(timeout):
        get_data = win_api("user32", "GetClipboardData", wintypes.HANDLE, wintypes.UINT)
        get_size = win_api("kernel32", "GlobalSize", ctypes.c_size_t, wintypes.HANDLE)
        handle = get_data(13)  # CF_UNICODETEXT
        if not handle:
            raise ToolError("clipboard_empty", "The clipboard has no readable Unicode text.")
        with locked_memory(handle) as pointer:
            data = ctypes.string_at(pointer, min(get_size(handle), MAX_BYTES * 2 + 2))
        end = next((i for i in range(0, len(data) - 1, 2) if data[i:i + 2] == b"\0\0"), None)
        if end is None:
            raise ToolError("size_limit", "Clipboard text is too large or lacks a terminator.")
        return decode_text(data[:end].decode("utf-16-le").encode("utf-8"))


def clipboard_write(timeout, text, fixture=None):
    if fixture is not None:
        with tempfile.NamedTemporaryFile(dir=fixture.parent, delete=False) as stage:
            staged = Path(stage.name)
            try:
                stage.write(text.encode("utf-8"))
                stage.close()
                os.replace(staged, fixture)
            finally:
                staged.unlink(missing_ok=True)
        return
    data = text.encode("utf-16-le") + b"\0\0"
    allocate = win_api("kernel32", "GlobalAlloc", wintypes.HANDLE, wintypes.UINT, ctypes.c_size_t)
    free = win_api("kernel32", "GlobalFree", wintypes.HANDLE, wintypes.HANDLE)
    empty = win_api("user32", "EmptyClipboard", wintypes.BOOL)
    set_data = win_api("user32", "SetClipboardData", wintypes.HANDLE, wintypes.UINT, wintypes.HANDLE)
    handle = allocate(2, len(data))  # GMEM_MOVEABLE
    if not handle:
        raise ToolError("clipboard_unavailable", "Windows could not allocate clipboard memory.")
    try:
        with locked_memory(handle) as pointer:
            ctypes.memmove(pointer, data, len(data))
        with win_clipboard(timeout, write=True):
            if not empty():
                raise ToolError("clipboard_unavailable", "Windows could not open the clipboard for replacement.")
            if not set_data(13, handle):
                raise ToolError("outcome_unknown", "Windows cleared the clipboard but could not publish the text.")
            handle = None
    finally:
        if handle:
            free(handle)
