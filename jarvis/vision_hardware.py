"""Verify the pinned Qwen pair, launch it, and compare screenshot residency profiles."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .config import JarvisError
from .hardware import (NO_WINDOW, command_output, free_port, gpu_snapshot, peak_working_set,
                       read_placement, sha256, wait_for_model)
from .runtime import Llama
from .screen_capture import Frame, Rect
from .screen_review import ScreenReview, check_screen
from .server_key import ServerKey, new_key, server_env
from .tool_schema import ToolError


PROFILES = ("text-only", "unified-cpu", "unified-gpu")
PAIR = "IQ4_XS"
PROJECTOR_FILE = "mmproj-F16.gguf"
PROJECTOR_SHA256 = "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f"


def projector_hash(config):
    return config.vision.get("projector_sha256", PROJECTOR_SHA256)


def credential_path(config):
    return config.state_dir / f"vision-{Llama(config.endpoints['llama'], 1, config.context).port}.json"


def launch_inputs(config, server=None, model_dir=None, *, vision=True):
    server = Path(server or shutil.which("llama-server") or
                  Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "JarvisRuntime"
                  / config.hardware["runtime_release"] / "llama-server.exe").resolve()
    model_dir = Path(model_dir or Path.home() / "JarvisModels").resolve()
    pin = config.hardware[PAIR]
    model = model_dir / pin["file"]
    projector = model_dir / config.vision.get("projector_file", PROJECTOR_FILE)
    missing = [file.name for file in (server, model, *([projector] if vision else [])) if not file.is_file()]
    if missing:
        raise JarvisError("Missing local vision runtime asset(s): " + ", ".join(missing) + ".")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith("LLAMA_ARG_") and key.upper() not in {"CUDA_VISIBLE_DEVICES", "LLAMA_LOG_VERBOSITY"}}
    reported = command_output([str(server), "--version"], env=env)
    version = (reported.stdout + reported.stderr).strip()
    if config.hardware["runtime_commit"][:7] not in version:
        raise JarvisError("The local llama.cpp binary does not match the pinned build commit.")
    if sha256(model) != pin["sha256"]:
        raise JarvisError("The Qwen GGUF failed SHA-256 verification.")
    if vision and sha256(projector) != projector_hash(config):
        raise JarvisError("The Qwen vision projector failed SHA-256 verification.")
    return server, model, projector, env


def connected_vision(config, deadline, cancel):
    """Connect to the vision server Jarvis started: the window's loaded model, or the pair vision-serve verified."""
    check_screen(deadline, cancel)
    try:
        endpoint = config.endpoints["llama"]
        runtime = Llama(endpoint, min(1.5, deadline - time.monotonic()), config.context)
        key = ServerKey(config.state_dir, runtime.port).read()
        runtime.api_key = lambda: key
        props = runtime.get("/props")
        check_screen(deadline, cancel)
        # The window shares a key for the server it started, and that server's only alias is the active model's id.
        if key is not None and props.get("model_alias") == endpoint.model:
            if props.get("modalities", {}).get("vision") is not True:
                raise ToolError("vision_unavailable", "The model is loaded without image support. In its settings, set "
                                "Vision mmproj to cpu or gpu and reload it.")
            return runtime
        stamp = json.loads(credential_path(config).read_text(encoding="utf-8"))
        runtime.endpoint = replace(endpoint, model=stamp["alias"])
        runtime.timeout = min(1.5, deadline - time.monotonic())
        models = runtime.get("/v1/models").get("data", [])
        if (not any(item.get("id") == stamp["alias"] or stamp["alias"] in item.get("aliases", []) for item in models)
                or props.get("modalities", {}).get("vision") is not True
                or Path(props.get("model_path", "")).resolve() != Path(stamp["model"])
                or stamp["projector_sha256"] != projector_hash(config)):
            raise ValueError
        return runtime
    except (JarvisError, OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ToolError("vision_unavailable", "No verified local server for visual analysis is running. Load a model with "
                        "image support in the Jarvis window, or run jarvis vision-serve.") from None


@contextmanager
def profile_server(config, inputs, placement, output, *, port=None):
    server, model, projector, env = inputs
    endpoint = config.endpoints["llama"]
    local = Llama(endpoint, config.timeout_seconds, config.context)
    if port is not None:
        endpoint = replace(endpoint, url=f"http://127.0.0.1:{port}")
        config = replace(config, endpoints=config.endpoints | {"llama": endpoint})
        local = Llama(endpoint, config.timeout_seconds, config.context)
    alias = f"0-jarvis-verified-{uuid4().hex}"
    is_vision = placement != "text-only"
    if "," in endpoint.model or not endpoint.model:
        raise JarvisError("Set a single llama model alias.")
    command = [str(server), "--model", str(model), "--alias", f"{alias},{endpoint.model}" if is_vision else endpoint.model,
               "--host", local.host, "--port", str(local.port), "--ctx-size", str(config.context),
               "--parallel", "1", "--n-gpu-layers", str(config.hardware["gpu_layers"]), "--device", "CUDA0",
               "--jinja", "--no-context-shift", "--cache-type-k", "f16", "--cache-type-v", "f16",
               "--flash-attn", "auto", "--reasoning-format", "deepseek", "--no-slots", "--no-webui"]
    if is_vision:
        command.extend(("--mmproj", str(projector), "--image-max-tokens", "1024"))
        if placement == "unified-cpu":
            command.append("--no-mmproj-offload")
    else:
        command.append("--no-mmproj")
    key = new_key()
    shared_key = ServerKey(config.state_dir, local.port)
    local.api_key = lambda: key
    process = subprocess.Popen(command, cwd=server.parent, env=server_env(key, env), stdout=output, stderr=subprocess.STDOUT,
                               creationflags=NO_WINDOW)
    stamp = credential_path(config)
    partial = stamp.with_name(f"{stamp.stem}-{alias}.tmp")
    published = False
    try:
        wait_for_model(local, process)
        shared_key.publish(key)
        if is_vision:
            stamp.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps({"alias": alias, "model": str(model),
                                           "projector_sha256": projector_hash(config)}), encoding="utf-8")
            partial.replace(stamp)
            published = True
            connected_vision(config, time.monotonic() + 5, None)
        yield local, config, process
    finally:
        partial.unlink(missing_ok=True)
        shared_key.clear(key)
        if published and stamp.exists():
            # Only clean up the receipt for this instance.
            try:
                if json.loads(stamp.read_text(encoding="utf-8")).get("alias") == alias:
                    stamp.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def serve(config, server, model_dir, placement):
    inputs = launch_inputs(config, server, model_dir)
    # Keep normal use quiet and avoid persistent server-side prompt/image logs.
    with profile_server(config, inputs, placement, subprocess.DEVNULL) as (runtime, _, process):
        print(f"Verified {placement} profile ready at {runtime.endpoint.url}. Press Ctrl+C to stop.", flush=True)
        if process.wait():
            raise JarvisError("The local vision server exited unexpectedly.")


def specimen(kind):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1000, 660), "#f3f6fb")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("segoeui.ttf", 30)
    except OSError:
        font = ImageFont.load_default(size=30)
    draw.rectangle((0, 0, 999, 80), fill="#172847")
    draw.text((35, 20), "Deployment Console", fill="white", font=font)
    draw.rectangle((30, 235, 290, 411), fill="white", outline="#8291a5", width=3)
    draw.text((58, 275), "Queue Status", fill="#172847", font=font)
    draw.rectangle((700, 485, 992, 655), fill="#812921")
    draw.text((724, 531), "Retry Upload", fill="white", font=font)
    bounds = Rect(-1000, 90, *image.size)
    if kind == "exact-label":
        bounds = Rect(-300, 575, 300, 170)
        image = image.crop((700, 485, 1000, 655))
    return Frame(image, bounds, "window", kind == "exact-label")


def fixture_checks(config, frames):
    service = ScreenReview(config, None)
    timeout = float(config.vision.get("timeout_seconds", 60))
    ocr = float(config.vision.get("ocr_seconds", 8))
    label = service.analyze(frames[0], "What is the exact retry button label?",
                            time.monotonic() + timeout, ocr, 1280, None)
    layout = service.analyze(frames[1], "Which corner contains the red action panel? Describe its placement.",
                             time.monotonic() + timeout, ocr, 1280, None)
    return {
        "exact_label": any(line.endswith("] Retry Upload") for line in label.text.splitlines())
                       and label.source in {"ocr", "both"},
        "layout": bool(layout.review and any(item.region == "R9" and re.search(
            r"red|action|panel|button", item.detail, re.I) for item in layout.review.observations)),
        "exact_source": label.source, "layout_source": layout.source,
        "exact_vision_status": label.vision_status, "layout_vision_status": layout.vision_status,
        "exact_ocr_status": label.ocr_status, "layout_ocr_status": layout.ocr_status,
        "exact_vision_first_text_ms": label.first_text_ms, "layout_vision_first_text_ms": layout.first_text_ms,
    }


def benchmark_profile(config, inputs, placement, load, frames):
    before = gpu_snapshot()
    peaks, stop = {}, threading.Event()
    samples, startup_ms, memory, reason, verdict = 0, None, None, None, {}
    start = time.monotonic()

    def sample():
        nonlocal samples
        while not stop.is_set():
            reading = gpu_snapshot()
            samples += bool(reading)
            for index, data in reading.items():
                peaks[index] = max(data["used_mib"], peaks.get(index, 0))
            stop.wait(0.5)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        with tempfile.TemporaryFile() as log:
            try:
                with profile_server(config, inputs, placement, log, port=free_port()) as (runtime, local, process):
                    startup_ms = round((time.monotonic() - start) * 1000, 2)
                    text = runtime.generate([{"role": "user", "content": "Reply with only the word READY."}],
                                            "fast", replace(config.modes["fast"], max_tokens=16, temperature=0))
                    verdict.update(text_pass=text.usable and text.text.strip().upper() == "READY",
                                   text_first_ms=text.first_text_ms, text_elapsed_ms=text.elapsed_ms)
                    if placement != "text-only":
                        began = time.monotonic()
                        verdict.update(fixture_checks(local, frames))
                        verdict["screens_elapsed_ms"] = round((time.monotonic() - began) * 1000, 2)
                        followup = runtime.generate(
                            [{"role": "user", "content": "Reply with only the word AGAIN."}],
                            "fast", replace(config.modes["fast"], max_tokens=16, temperature=0),
                        )
                        verdict["text_after_vision_pass"] = followup.usable and followup.text.strip().upper() == "AGAIN"
                    verdict["server_still_ready"] = runtime.health().get("status") == "ok"
                    memory = peak_working_set(process.pid)
            except (JarvisError, ToolError, OSError, ValueError, subprocess.SubprocessError) as exc:
                reason = str(exc)
            log.seek(0)
            diagnostics = log.read().decode("utf-8", errors="replace")
    finally:
        stop.set()
        sampler.join(timeout=5)
    oom = bool(re.search(r"out of memory|cuda_error_out_of_memory|failed to allocate|bad_alloc", diagnostics, re.I))
    projector_logs = [line.strip() for line in diagnostics.splitlines() if re.search(
        r"(clip_|mtmd).*(backend|buffer|device)|using (CUDA\S*|CPU) backend", line, re.I)]
    expected_backend = "CPU" if placement == "unified-cpu" else r"CUDA\d*"
    found_placement = placement == "text-only" or any(
        re.search(rf"using\s+{expected_backend}\s+backend|\b{expected_backend}\s+(compute|model)\s+buffer",
                  line, re.I) for line in projector_logs
    )
    passed = (not reason and not oom and samples and found_placement and verdict.get("text_pass")
              and verdict.get("server_still_ready") and (placement == "text-only" or (
                  verdict.get("exact_label") and verdict.get("layout") and
                  verdict.get("text_after_vision_pass") and
                  verdict.get("exact_vision_status") == "reviewed" and verdict.get("layout_vision_status") == "reviewed")))
    return {"profile": placement, "status": "pass" if passed else "fail", "reason": reason,
            "load": load, "oom_seen": oom, "startup_ms": startup_ms, "gpu_before": before,
            "gpu_peak_mib": peaks, "sample_count": samples, "process_peak_working_set_mib": memory,
            "text_placement": read_placement(diagnostics), "projector_evidence": projector_logs[:24],
            "projector_placement_observed": found_placement, **verdict}


def benchmark(config, sink, server, model_dir, load, capture_mode, monitor):
    inventory = gpu_snapshot()
    sink.write({"kind": "host", "gpu": inventory, "load": load, "context": config.context,
                "capture_mode": capture_mode})
    passed = True
    frames = None
    capture_error = None
    for name in PROFILES:
        try:
            inputs = launch_inputs(config, server, model_dir, vision=name != "text-only")
            if not inventory:
                raise JarvisError("NVIDIA GPU measurements are unavailable.")
            if name != "text-only" and frames is None:
                if capture_error:
                    raise JarvisError(capture_error)
                try:
                    if capture_mode == "fixture":
                        frames = specimen("exact-label"), specimen("layout")
                    else:
                        from .vision_fixture import capture_fixtures

                        exact, overview, observed = capture_fixtures(capture_mode, monitor, specimen("layout"))
                        frames = exact, overview
                        sink.write({"kind": "capture", "capture_mode": capture_mode, **observed})
                except (ToolError, OSError, ValueError, ImportError) as exc:
                    capture_error = str(exc)
                    raise JarvisError(capture_error) from exc
        except (JarvisError, OSError, subprocess.SubprocessError) as exc:
            row = {"profile": name, "status": "not_run", "reason": str(exc)}
        else:
            row = benchmark_profile(config, inputs, name, load, frames)
        sink.write(row)
        print(f"{name}: {row['status']}" + (f" ({row['reason']})" if row.get("reason") else ""))
        passed &= row["status"] == "pass"
    return passed
