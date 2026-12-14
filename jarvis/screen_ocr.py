"""Run Windows OCR in a cancellable subprocess with PNG and JSON pipes."""

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .public_http import check_cancel
from .tool_schema import ToolError
from .win_job import KillOnCloseJob


def windows_ocr(png, deadline, cancel=None):
    if sys.platform != "win32":
        raise ToolError("ocr_unavailable", "Windows OCR requires Windows.")
    script = Path(__file__).resolve().parents[1] / "scripts" / "screen-ocr.ps1"
    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    check_cancel(cancel)
    try:
        # PowerShell's command input is the fixed adapter source. Image bytes go only to stdin.
        command = base64.b64encode(script.read_text(encoding="utf-8").encode("utf-16le")).decode("ascii")
        with subprocess.Popen(
            [str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as process:
            job = KillOnCloseJob()
            job.assign(process)
            data = png
            try:
                while True:
                    check_cancel(cancel)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ToolError("ocr_timeout", "Windows OCR reached its time limit.")
                    try:
                        raw, _ = process.communicate(input=data, timeout=min(remaining, 0.1))
                        break
                    except subprocess.TimeoutExpired:
                        data = None  # communicate resumes the original write on Windows.
            finally:
                running = process.poll() is None
                if running:
                    process.kill()
                job.close()
                if running:
                    process.communicate()
            if process.returncode:
                raise ToolError("ocr_unavailable", "Windows OCR could not read the image. Check the installed OCR language.")
    except OSError:
        raise ToolError("ocr_unavailable", "Windows OCR could not start.") from None
    try:
        rows = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError
        return rows
    except (UnicodeError, ValueError):
        raise ToolError("ocr_unavailable", "Windows OCR returned an unreadable result.") from None
