"""Facts about this computer, read directly from Windows. Nothing here changes anything.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import csv
import os
import platform
import shutil
import string
import subprocess
import sys

from .hardware_probe import probe_system_ram
from .win32_system import get_system_power_status, subprocess_no_window_flags

TOPICS = ("system", "memory", "processor", "graphics", "disks", "battery", "programs")
MAX_PROGRAMS = 12


def _gb(mib: float) -> float:
    return round(mib / 1024, 1)


def _system() -> dict:
    facts = {"windows" if sys.platform == "win32" else "os": platform.platform()}
    if sys.platform == "win32":
        # Windows 11 still calls itself 10 in most places. The build number tells them apart.
        build = sys.getwindowsversion().build
        facts = {"windows": f"Windows {'11' if build >= 22000 else '10'}", "build": build}
    return facts | {"machine": platform.machine()}


def _memory() -> dict:
    total, free, _ = probe_system_ram()
    if not total:
        return {"error": "Windows did not report its memory."}
    return {"installed_gb": round(total / 1024), "usable_gb": _gb(total), "free_gb": _gb(free),
            "in_use_percent": round(100 * (1 - free / total))}


def _processor() -> dict:
    from .voice_commands import processor

    name = platform.processor()
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return {"name": name, "threads": os.cpu_count(), "now": processor()}


def _graphics() -> list | dict:
    from .hardware import gpu_snapshot  # It loads the chat, which loads this module.

    cards = gpu_snapshot()
    if not cards:
        return {"error": "Jarvis can only read NVIDIA graphics cards, and found none."}
    return [{"name": card.get("name") or str(key), "memory_gb": _gb(card["total_mib"]),
             "memory_in_use_gb": _gb(card["used_mib"])} for key, card in cards.items()]


def _disks() -> list:
    found = []
    for letter in string.ascii_uppercase:
        try:
            usage = shutil.disk_usage(f"{letter}:\\")
        except OSError:
            continue
        found.append({"drive": f"{letter}:", "size_gb": round(usage.total / 1024 ** 3),
                      "free_gb": round(usage.free / 1024 ** 3)})
    return found


def _battery() -> dict:
    status = get_system_power_status()
    if status is None:
        return {"error": "Windows did not report the battery."}
    if not status.has_battery:
        return {"battery": "none"}
    return {"percent": status.battery_life_percent, "charging": status.is_charging, "plugged_in": status.on_ac_power}


def _programs() -> list | dict:
    """The programs that use the most memory, with the processes of one program added up."""
    try:
        listed = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, timeout=10,
                                creationflags=subprocess_no_window_flags()).stdout.decode("oem", "replace")
    except (OSError, subprocess.SubprocessError, LookupError):
        return {"error": "Windows did not list the running programs."}
    totals: dict[str, list[int]] = {}
    for row in csv.reader(listed.splitlines()):
        if len(row) >= 5 and (digits := "".join(char for char in row[4] if char.isdigit())):
            entry = totals.setdefault(row[0], [0, 0])
            entry[0] += int(digits)
            entry[1] += 1
    largest = sorted(totals.items(), key=lambda item: -item[1][0])[:MAX_PROGRAMS]
    return [{"program": name, "memory_gb": round(kib / 1024 ** 2, 2), "processes": count}
            for name, (kib, count) in largest]


_READERS = {"system": _system, "memory": _memory, "processor": _processor, "graphics": _graphics, "disks": _disks,
            "battery": _battery, "programs": _programs}


def read_pc(topics=()) -> dict:
    """The requested facts. Without topics, everything except the running programs."""
    wanted = [topic for topic in TOPICS if topic in topics] or [topic for topic in TOPICS if topic != "programs"]
    facts = {}
    for topic in wanted:
        try:
            facts[topic] = _READERS[topic]()
        except Exception as exc:  # One unreadable part must not hide the others.
            facts[topic] = {"error": f"Could not be read ({type(exc).__name__})."}
    return facts
