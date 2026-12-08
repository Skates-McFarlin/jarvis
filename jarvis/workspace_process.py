"""Bounded subprocesses for Jarvis-owned code and read-only Git plumbing."""

import subprocess
import threading
import time
from dataclasses import dataclass

from .cancellation import check_turn
from .tool_schema import ToolError


@dataclass(frozen=True)
class ProcessResult:
    exit_code: int
    output: bytes


def capture_process(argv, cancel=None, *, data=b"", timeout=8, limit=65536, cwd=None, env=None,
                    allowed_exit=(0,)):
    check_turn(cancel)
    with subprocess.Popen(argv, stdin=subprocess.PIPE if data else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
        output = bytearray()
        overflow = threading.Event()

        def collect():
            while chunk := child.stdout.read1(4096):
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
                child.kill()
            child.wait()
            reader.join()
            if writer:
                writer.join()
        result = ProcessResult(child.returncode, bytes(output))
        if interrupted is not None:
            if isinstance(interrupted, KeyboardInterrupt):
                interrupted = ToolError("canceled", "Turn canceled.")
            interrupted.process_result = result
            raise interrupted
        if allowed_exit is not None and result.exit_code not in allowed_exit:
            detail = result.output.decode("utf-8", errors="replace").strip()[:600]
            raise ToolError("process_failed", f"Process exited {result.exit_code}. {detail}")
        return result
