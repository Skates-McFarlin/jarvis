"""Windows Job Objects that stop a process and everything it starts."""

from __future__ import annotations

import subprocess
import sys
from typing import Any


class KillOnCloseJob:
    """A Windows Job Object that kills its processes when its last handle closes.

    Processes a job member starts join the job too, so closing it stops a whole process tree. The
    llama-server job stays open for Jarvis's whole run, so Windows closes it when Jarvis exits,
    crashes or is killed, and the server goes with it. Elsewhere it does nothing.

    The limits are optional. Windows stops a process that passes its CPU time, and refuses memory or a new process
    beyond the others.
    """

    _KILL_ON_JOB_CLOSE = 0x2000
    _PROCESS_TIME = 0x2
    _ACTIVE_PROCESS = 0x8
    _PROCESS_MEMORY = 0x100
    _EXTENDED_LIMIT_INFORMATION = 9

    def __init__(self, *, processes: int = 0, memory_bytes: int = 0, cpu_seconds: int = 0) -> None:
        self._limits = (processes, memory_bytes, cpu_seconds)
        self._handle: int | None = None
        self._kernel32: Any = None
        if sys.platform != "win32":
            return
        try:
            self._create()
        except (OSError, AttributeError):
            self._handle = None

    def _create(self) -> None:
        import ctypes
        from ctypes import wintypes

        class _Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _Basic),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _Extended()
        processes, memory_bytes, cpu_seconds = self._limits
        info.BasicLimitInformation.LimitFlags = (
            self._KILL_ON_JOB_CLOSE | (self._ACTIVE_PROCESS if processes else 0)
            | (self._PROCESS_MEMORY if memory_bytes else 0) | (self._PROCESS_TIME if cpu_seconds else 0))
        info.BasicLimitInformation.ActiveProcessLimit = processes
        info.BasicLimitInformation.PerProcessUserTimeLimit = cpu_seconds * 10_000_000  # 100 ns units
        info.ProcessMemoryLimit = memory_bytes
        if not kernel32.SetInformationJobObject(
            handle, self._EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ):
            error = ctypes.WinError(ctypes.get_last_error())
            kernel32.CloseHandle(handle)
            raise error
        self._kernel32 = kernel32
        self._handle = handle

    def assign(self, proc: subprocess.Popen) -> bool:
        """Put proc in the job. Returns False when there is no job or Windows refuses."""
        if self._handle is None or self._kernel32 is None:
            return False
        process_handle = getattr(proc, "_handle", None)
        if process_handle is None:
            return False
        return bool(self._kernel32.AssignProcessToJobObject(self._handle, int(process_handle)))

    def close(self) -> None:
        """Close the handle. When it is the last one, Windows kills every process in the job."""
        handle, self._handle = self._handle, None
        if handle is not None and self._kernel32 is not None:
            self._kernel32.CloseHandle(handle)
