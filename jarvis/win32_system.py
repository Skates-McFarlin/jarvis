"""Shared Windows platform helpers (power, idle time, subprocess flags)."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from dataclasses import dataclass


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwTime", ctypes.c_uint),
    ]


@dataclass(frozen=True)
class SystemPowerStatus:
    ac_line_status: int
    battery_flag: int
    battery_life_percent: int
    system_status_flag: int
    battery_life_time: int
    battery_full_life_time: int

    @property
    def on_ac_power(self) -> bool:
        return self.ac_line_status == 1

    @property
    def has_battery(self) -> bool:
        return not (self.battery_flag & 128) and self.battery_life_percent <= 100

    @property
    def is_charging(self) -> bool:
        return bool(self.battery_flag & 8)


def subprocess_no_window_flags() -> int:
    """Return CREATE_NO_WINDOW on Windows and 0 elsewhere."""
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def get_system_power_status() -> SystemPowerStatus | None:
    """Query Windows GetSystemPowerStatus; returns None on non-Windows or failure."""
    if sys.platform != "win32":
        return None
    try:
        status = _SYSTEM_POWER_STATUS()
        ok = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
        if not ok:
            return None
        return SystemPowerStatus(
            ac_line_status=int(status.ACLineStatus),
            battery_flag=int(status.BatteryFlag),
            battery_life_percent=int(status.BatteryLifePercent),
            system_status_flag=int(status.SystemStatusFlag),
            battery_life_time=int(status.BatteryLifeTime),
            battery_full_life_time=int(status.BatteryFullLifeTime),
        )
    except (AttributeError, OSError):
        return None


def is_on_ac_power() -> bool:
    """Return True when Windows reports AC power online (ACLineStatus == 1)."""
    status = get_system_power_status()
    return status.on_ac_power if status is not None else False


def get_idle_seconds() -> float:
    """Return seconds since last keyboard/mouse input on Windows via GetLastInputInfo."""
    if sys.platform != "win32":
        return 0.0
    try:
        info = _LASTINPUTINFO(cbSize=ctypes.sizeof(_LASTINPUTINFO), dwTime=0)
        ok = ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info))
        if not ok:
            return 0.0
        kernel32 = ctypes.windll.kernel32
        get_tick64 = getattr(kernel32, "GetTickCount64", None)
        if get_tick64 is not None:
            get_tick64.restype = ctypes.c_ulonglong
            now_ms = int(get_tick64()) & 0xFFFFFFFF
        else:
            now_ms = int(kernel32.GetTickCount()) & 0xFFFFFFFF
        elapsed_ms = (now_ms - int(info.dwTime)) & 0xFFFFFFFF
        return elapsed_ms / 1000.0
    except (AttributeError, OSError):
        return 0.0
