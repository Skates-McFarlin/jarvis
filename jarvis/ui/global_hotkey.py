"""Configurable Win32 global hotkey manager using RegisterHotKey + QAbstractNativeEventFilter.

Listens directly to native WM_HOTKEY (0x0312) messages via Qt's native event
filter with zero polling loops and zero global keyboard hooks. Automatically
unregisters on QCoreApplication.aboutToQuit and reports OS hotkey conflicts.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import itertools
import sys
from typing import Any, Protocol

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal, Slot


WM_HOTKEY = 0x0312

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

ERROR_HOTKEY_ALREADY_REGISTERED = 1409

DEFAULT_GLOBAL_HOTKEY = "Ctrl+Alt+Space"

_HOTKEY_ID_COUNTER = itertools.count(0x4A01)  # 'J' namespace, stays well within 0x0000..0xBFFF

_MODIFIER_MAP: dict[str, tuple[int, str]] = {
    "ctrl": (MOD_CONTROL, "Ctrl"),
    "control": (MOD_CONTROL, "Ctrl"),
    "alt": (MOD_ALT, "Alt"),
    "shift": (MOD_SHIFT, "Shift"),
    "win": (MOD_WIN, "Win"),
    "meta": (MOD_WIN, "Win"),
    "super": (MOD_WIN, "Win"),
}

_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Win")

_NAMED_VK: dict[str, tuple[int, str]] = {
    "space": (0x20, "Space"),
    "tab": (0x09, "Tab"),
    "enter": (0x0D, "Enter"),
    "return": (0x0D, "Enter"),
    "esc": (0x1B, "Esc"),
    "escape": (0x1B, "Esc"),
    "backspace": (0x08, "Backspace"),
    "insert": (0x2D, "Insert"),
    "delete": (0x2E, "Delete"),
    "del": (0x2E, "Delete"),
    "home": (0x24, "Home"),
    "end": (0x23, "End"),
    "pageup": (0x21, "PageUp"),
    "pgup": (0x21, "PageUp"),
    "pagedown": (0x22, "PageDown"),
    "pgdn": (0x22, "PageDown"),
    "left": (0x25, "Left"),
    "up": (0x26, "Up"),
    "right": (0x27, "Right"),
    "down": (0x28, "Down"),
    "backtick": (0xC0, "`"),
    "`": (0xC0, "`"),
}
for _fn_idx in range(1, 25):
    _NAMED_VK[f"f{_fn_idx}"] = (0x6F + _fn_idx, f"F{_fn_idx}")


@dataclass(frozen=True)
class ParsedHotkey:
    """Validated Win32 hotkey specification."""

    modifiers: int
    vk: int
    canonical: str


@dataclass(frozen=True)
class HotkeyRegistrationResult:
    """Structured outcome of a global hotkey registration attempt."""

    ok: bool
    spec: str
    hotkey_id: int | None = None
    conflict: bool = False
    error_code: int = 0
    message: str = ""


class Win32HotkeyApi(Protocol):
    """Minimal protocol over user32 RegisterHotKey/UnregisterHotKey for testability."""

    def register_hotkey(self, hwnd: int | None, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        ...

    def unregister_hotkey(self, hwnd: int | None, hotkey_id: int) -> bool:
        ...


class _RealWin32HotkeyApi:
    """Direct ctypes binding to user32.dll RegisterHotKey / UnregisterHotKey."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Win32 global hotkeys require Windows.")
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._register = self._user32.RegisterHotKey
        self._register.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
        self._register.restype = wintypes.BOOL
        self._unregister = self._user32.UnregisterHotKey
        self._unregister.argtypes = (wintypes.HWND, ctypes.c_int)
        self._unregister.restype = wintypes.BOOL

    def register_hotkey(self, hwnd: int | None, hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
        ctypes.set_last_error(0)
        ok = bool(self._register(hwnd, int(hotkey_id), int(modifiers), int(vk)))
        err = 0 if ok else int(ctypes.get_last_error())
        return ok, err

    def unregister_hotkey(self, hwnd: int | None, hotkey_id: int) -> bool:
        return bool(self._unregister(hwnd, int(hotkey_id)))


def parse_hotkey_spec(spec: str) -> ParsedHotkey:
    """Parse a human-readable hotkey string (e.g. 'Ctrl+Alt+Space') into Win32 modifiers + VK."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("Hotkey specification cannot be empty.")

    parts = [part.strip() for part in raw.split("+") if part.strip()]
    if len(parts) < 2:
        raise ValueError(
            f"Hotkey {spec!r} must include at least one modifier (Ctrl, Alt, Shift, or Win) and a key."
        )

    mod_flags = 0
    mod_labels: set[str] = set()
    key_vk: int | None = None
    key_label: str = ""

    for part in parts:
        low = part.casefold()
        if low in _MODIFIER_MAP:
            flag, label = _MODIFIER_MAP[low]
            mod_flags |= flag
            mod_labels.add(label)
            continue
        if key_vk is not None:
            raise ValueError(f"Hotkey {spec!r} specifies more than one non-modifier key.")
        if low in _NAMED_VK:
            key_vk, key_label = _NAMED_VK[low]
        elif len(part) == 1 and part.isascii() and part.isalnum():
            ch = part.upper()
            key_vk = ord(ch)
            key_label = ch
        else:
            raise ValueError(f"Unsupported hotkey key {part!r} in {spec!r}.")

    if mod_flags == 0 or key_vk is None:
        raise ValueError(f"Hotkey {spec!r} must include at least one modifier and one key.")

    ordered_mods = [m for m in _MODIFIER_ORDER if m in mod_labels]
    canonical = "+".join([*ordered_mods, key_label])
    return ParsedHotkey(modifiers=mod_flags, vk=key_vk, canonical=canonical)


class _WmHotkeyNativeEventFilter(QAbstractNativeEventFilter):
    """Qt native event filter catching Win32 WM_HOTKEY messages without polling."""

    def __init__(self, on_wm_hotkey: Any) -> None:
        super().__init__()
        self._on_wm_hotkey = on_wm_hotkey

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:  # type: ignore[override]
        try:
            ev_bytes = bytes(eventType)
        except Exception:
            ev_bytes = b""
        if ev_bytes not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0

        try:
            addr = int(message)
        except (TypeError, ValueError):
            return False, 0
        if not addr:
            return False, 0

        msg = wintypes.MSG.from_address(addr)
        if msg.message == WM_HOTKEY:
            handled = bool(self._on_wm_hotkey(int(msg.wParam)))
            if handled:
                return True, 0
        return False, 0


class Win32GlobalHotkeyManager(QObject):
    """Manages a configurable Win32 global hotkey via RegisterHotKey + QAbstractNativeEventFilter."""

    hotkey_triggered = Signal(str)  # emits canonical hotkey string
    registration_changed = Signal(object)  # emits HotkeyRegistrationResult
    conflict_detected = Signal(str, str)  # emits (spec, detail)

    def __init__(
        self,
        *,
        app: QCoreApplication | None = None,
        api: Win32HotkeyApi | None = None,
        auto_connect_quit: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app if app is not None else QCoreApplication.instance()
        self._api = api
        self._filter: _WmHotkeyNativeEventFilter | None = None
        self._filter_installed = False
        self._registered_id: int | None = None
        self._registered_spec: str = ""
        self._last_result: HotkeyRegistrationResult | None = None

        if auto_connect_quit and self._app is not None:
            self._app.aboutToQuit.connect(self._on_about_to_quit)

    def _ensure_api(self) -> Win32HotkeyApi:
        if self._api is None:
            self._api = _RealWin32HotkeyApi()
        return self._api

    def _install_filter(self) -> None:
        if self._filter_installed or self._app is None:
            return
        if self._filter is None:
            self._filter = _WmHotkeyNativeEventFilter(self._handle_wm_hotkey)
        self._app.installNativeEventFilter(self._filter)
        self._filter_installed = True

    def _remove_filter(self) -> None:
        if self._filter_installed and self._app is not None and self._filter is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except RuntimeError:
                pass
        self._filter_installed = False

    def _handle_wm_hotkey(self, hotkey_id: int) -> bool:
        if self._registered_id is not None and hotkey_id == self._registered_id:
            self.hotkey_triggered.emit(self._registered_spec)
            return True
        return False

    @property
    def is_registered(self) -> bool:
        return self._registered_id is not None

    @property
    def active_spec(self) -> str:
        return self._registered_spec

    @property
    def hotkey_id(self) -> int | None:
        return self._registered_id

    @property
    def last_result(self) -> HotkeyRegistrationResult | None:
        return self._last_result

    def register(self, spec: str = DEFAULT_GLOBAL_HOTKEY) -> HotkeyRegistrationResult:
        """Register (or re-register) the global hotkey, reporting conflicts cleanly."""
        try:
            parsed = parse_hotkey_spec(spec)
        except ValueError as exc:
            result = HotkeyRegistrationResult(
                ok=False,
                spec=spec,
                conflict=False,
                error_code=0,
                message=str(exc),
            )
            self._last_result = result
            self.registration_changed.emit(result)
            return result

        # Unregister any previously owned hotkey before registering the new one.
        if self._registered_id is not None:
            self.unregister()

        try:
            api = self._ensure_api()
        except RuntimeError as exc:
            result = HotkeyRegistrationResult(
                ok=False,
                spec=parsed.canonical,
                conflict=False,
                error_code=0,
                message=str(exc),
            )
            self._last_result = result
            self.registration_changed.emit(result)
            return result

        new_id = next(_HOTKEY_ID_COUNTER)
        ok, err_code = api.register_hotkey(None, new_id, parsed.modifiers | MOD_NOREPEAT, parsed.vk)
        if not ok:
            is_conflict = err_code == ERROR_HOTKEY_ALREADY_REGISTERED
            if is_conflict:
                detail = (
                    f"Global hotkey {parsed.canonical} is already registered by another application "
                    f"(Win32 error {err_code}). Choose a different shortcut in Settings."
                )
            else:
                detail = (
                    f"Windows could not register global hotkey {parsed.canonical} "
                    f"(Win32 error {err_code})."
                )
            result = HotkeyRegistrationResult(
                ok=False,
                spec=parsed.canonical,
                hotkey_id=None,
                conflict=is_conflict,
                error_code=err_code,
                message=detail,
            )
            self._last_result = result
            self.registration_changed.emit(result)
            if is_conflict:
                self.conflict_detected.emit(parsed.canonical, detail)
            return result

        self._registered_id = new_id
        self._registered_spec = parsed.canonical
        self._install_filter()
        result = HotkeyRegistrationResult(
            ok=True,
            spec=parsed.canonical,
            hotkey_id=new_id,
            conflict=False,
            error_code=0,
            message=f"Global hotkey {parsed.canonical} active.",
        )
        self._last_result = result
        self.registration_changed.emit(result)
        return result

    def reconfigure(self, new_spec: str) -> HotkeyRegistrationResult:
        """Switch to *new_spec*, restoring the previous hotkey if *new_spec* conflicts."""
        previous_spec = self._registered_spec if self.is_registered else ""
        result = self.register(new_spec)
        if not result.ok and previous_spec and previous_spec != result.spec:
            self.register(previous_spec)
            # Preserve the failed result for the caller so conflict reporting is never lost.
            self._last_result = result
        return result

    @Slot()
    def unregister(self) -> bool:
        """Unregister the active Win32 hotkey and remove the native event filter."""
        hotkey_id = self._registered_id
        self._registered_id = None
        self._registered_spec = ""
        self._remove_filter()
        if hotkey_id is None:
            return False
        if self._api is None:
            return False
        return bool(self._api.unregister_hotkey(None, hotkey_id))

    @Slot()
    def _on_about_to_quit(self) -> None:
        self.unregister()
