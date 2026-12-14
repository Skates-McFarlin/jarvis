"""Bounded subprocesses for Jarvis-owned code and read-only Git plumbing."""

import re
import subprocess
import threading
import time
from dataclasses import dataclass

from .cancellation import check_turn
from .tool_schema import ToolError
from .win_job import KillOnCloseJob


JOIN_SECONDS = 1
ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def readable_output(data):
    """Decode check output without color codes, overwritten progress lines or long runs of one repeated line."""
    text = ESCAPES.sub("", data.decode("utf-8", errors="replace")).replace("\r\n", "\n")
    lines, repeats = [], 0
    for line in [row.rstrip("\r").rpartition("\r")[2] for row in text.split("\n")] + [None]:
        if lines and line == lines[-1] and line.strip():
            repeats += 1
            continue
        if repeats:
            lines.append(lines[-1] if repeats == 1 else f"[previous line repeated {repeats} more times]")
            repeats = 0
        if line is not None:
            lines.append(line)
    return "\n".join(lines)


@dataclass(frozen=True)
class ProcessResult:
    exit_code: int
    output: bytes


def capture_process(argv, cancel=None, *, data=b"", timeout=8, limit=65536, cwd=None, env=None,
                    allowed_exit=(0,), clip=False):
    """Run a process and return its output, which limit bounds in bytes.

    Output past the limit stops the process, or with clip its middle is dropped as it arrives: the first quarter
    and the most recent output are kept. Use clip only for text that people and the model read.
    """
    check_turn(cancel)
    # Processes the child starts join its job. Left running, they would hold the output pipe open.
    job = KillOnCloseJob()
    try:
        child = subprocess.Popen(argv, stdin=subprocess.PIPE if data else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except BaseException:
        job.close()
        raise
    job.assign(child)
    output, tail, dropped = bytearray(), bytearray(), 0
    overflow = threading.Event()

    def collect():
        nonlocal dropped
        with child.stdout:  # Closed here because closing it from another thread waits for the read to end.
            while chunk := child.stdout.read1(4096):
                if clip:
                    room = max(0, limit // 4 - len(output))
                    output.extend(chunk[:room])
                    tail.extend(chunk[room:])
                    if (excess := len(tail) - (limit - limit // 4)) > 0:
                        del tail[:excess]
                        dropped += excess
                    continue
                if len(output) + len(chunk) > limit:
                    overflow.set()
                    return
                output.extend(chunk)

    def feed():
        try:
            with child.stdin:
                child.stdin.write(data)
        except BrokenPipeError:
            pass

    reader = threading.Thread(target=collect, daemon=True)
    reader.start()
    writer = threading.Thread(target=feed, daemon=True) if data else None
    if writer:
        writer.start()
    deadline = time.monotonic() + timeout
    interrupted = None
    try:
        while True:
            check_turn(cancel)
            if overflow.is_set():
                raise ToolError("output_limit", "Process output exceeded its capture limit.")
            if child.poll() is not None and not reader.is_alive():
                break
            if time.monotonic() >= deadline:
                raise ToolError("timeout", "Process exceeded its execution deadline.")
            if reader.is_alive():
                reader.join(0.025)
            else:
                time.sleep(0.025)
    except (ToolError, KeyboardInterrupt) as exc:
        interrupted = exc
    finally:
        if child.poll() is None:
            child.kill()  # Before the job closes, which would report exit code 0.
        child.wait()
        job.close()
        # Bounded in case a process got outside the job and still holds a pipe.
        reader.join(JOIN_SECONDS)
        if writer:
            writer.join(JOIN_SECONDS)
    if dropped:
        output += f"\n[{dropped} bytes of output dropped]\n".encode()
    result = ProcessResult(child.returncode, bytes(output + tail))
    if interrupted is not None:
        if isinstance(interrupted, KeyboardInterrupt):
            interrupted = ToolError("canceled", "Turn canceled.")
        interrupted.process_result = result
        raise interrupted
    if allowed_exit is not None and result.exit_code not in allowed_exit:
        detail = result.output.decode("utf-8", errors="replace").strip()[:600]
        raise ToolError("process_failed", f"Process exited {result.exit_code}. {detail}")
    return result
