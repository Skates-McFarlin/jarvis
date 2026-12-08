"""Run every planned timing slot against synthetic fixtures or a configured Windows runtime."""

import argparse
import json
import math
import os
import tempfile
import wave
from contextlib import ExitStack
from dataclasses import replace
from importlib.util import find_spec
from itertools import cycle
from pathlib import Path
from time import monotonic, perf_counter, sleep

from jarvis.config import Config, JarvisError
from jarvis.hardware import gpu_snapshot, peak_working_set
from jarvis.runtime import make_runtime
from jarvis.screen_ocr import windows_ocr
from jarvis.screen_review import ScreenReview
from jarvis.state import State
from jarvis.suite import Jsonl, load_fixture
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.vision_hardware import specimen
from jarvis.voice import FRAME, RATE, Voice
from jarvis.voice_devices import local_voice, resample
from jarvis.vision_hardware import credential_path
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server, response_for
from tests.test_screen_review import FixtureVision
from tests.test_voice import FixtureMic, FixtureSpeaker, FixtureSpeech


COUNTS = {"warm_text": 30, "warm_ptt": 30, "cold_voice": 10, "vision": 10, "interrupt": 20}
STAGES = {
    "endpoint_to_stt_ms": ("endpoint", "stt_start"),
    "stt_ms": ("stt_start", "stt_end"),
    "routing_ms": ("ask_start", "routed"),
    "routing_to_first_text_ms": ("routed", "first_text"),
    "first_clause_ms": ("ask_start", "first_clause"),
    "tts_ms": ("tts_start", "tts_end"),
    "output_start_ms": ("tts_end", "first_audio"),
    "end_to_first_audio_ms": ("endpoint", "first_audio"),
    "total_ms": ("endpoint", "finished"),
    "interrupt_to_abort_return_ms": ("interrupt", "abort_returned"),
}
INTERRUPT = "List the numbers from 1 to 500 in order, one number per line."


def read_pcm(path, limit=30):
    import numpy as np

    with wave.open(str(path), "rb") as clip:
        rate, count, channels = clip.getframerate(), clip.getnframes(), clip.getnchannels()
        if clip.getsampwidth() != 2 or channels not in {1, 2} or count > rate * limit or rate <= 0:
            raise JarvisError(f"Use 16-bit PCM mono/stereo WAV of up to {limit} seconds for {path.name}.")
        raw = np.frombuffer(clip.readframes(count), dtype="<i2").astype(np.float32)
        data = resample(raw.reshape(-1, channels).mean(axis=1) / 32768, rate, RATE)
        return [data[start:start + FRAME] for start in range(0, len(data), FRAME)]


def timing(turn):
    stamps = turn.marks.copy()
    return {
        name: round((stamps[end] - stamps[start]) * 1000, 3)
        for name, (start, end) in STAGES.items()
        if start in stamps and end in stamps
    } | ({"model_first_token_ms": turn.model_first_token_ms} if turn.model_first_token_ms is not None else {})


def pctl(values, value):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * value / 100) - 1]


def summary(rows):
    groups = {}
    for kind in COUNTS:
        cases = [row for row in rows if row["kind"] == kind]
        stages = {key for row in cases if row["status"] == "pass" for key in row.get("timing_ms", {})}
        stats = {}
        for stage in sorted(stages):
            values = [row["timing_ms"][stage] for row in cases if row["status"] == "pass"
                      and stage in row.get("timing_ms", {})]
            stats[stage] = {"n": len(values), "p50": pctl(values, 50), "p95": pctl(values, 95)}
        groups[kind] = {"scheduled": COUNTS[kind], "pass": sum(r["status"] == "pass" for r in cases),
                        "fail": sum(r["status"] == "fail" for r in cases),
                        "not_run": sum(r["status"] == "not_run" for r in cases), "timing_ms": stats}
    return groups


def normalized(text):
    return " ".join(text.casefold().replace(".", "").replace(",", "").split())


def voice_case(voice, task, frames, case, *, interrupt=False, fixture=False):
    turn = voice.submit_audio(task, frames, offline=False)
    if interrupt:
        limit = monotonic() + 30
        while "first_audio" not in turn.marks and not turn.finished.is_set() and monotonic() < limit:
            sleep(0.01)
        if "first_audio" in turn.marks and not fixture:
            sleep(max(0, turn.marks["first_audio"] - perf_counter()) + 0.04)
        voice.stop()
    if not turn.finished.wait(45):
        voice.stop()
        return {"status": "fail", "reason": "Voice worker timed out."}
    stages = timing(turn)
    if interrupt:
        passed = (turn.phase == "Canceled" and "first_audio" in turn.marks and
                  turn.speech.empty() and turn.audio.empty())
        passed &= "abort_returned" in turn.marks
    else:
        passed = (turn.phase == "Ready" and "first_audio" in turn.marks and
                  normalized(turn.text) == normalized(case["expected"]))
    return {"status": "pass" if passed else "fail", "reason": turn.detail or None, "timing_ms": stages}


def vision_case(config, state, index, *, fixture):
    mode = "exact-label" if index % 2 else "layout"
    service = ScreenReview(config, state, ocr=windows_ocr, vision=FixtureVision() if fixture else None)
    start = monotonic()
    result = service.analyze(specimen(mode), "What is the exact retry button label?" if index % 2 else
                             "Which corner contains the red action panel?", start + 60, 8, 1280, None)
    if index % 2:
        passed = "] Retry Upload" in result.text and result.source in {"ocr", "both"}
    else:
        passed = result.review is not None and any(row.region == "R9" for row in result.review.observations)
    return {"status": "pass" if passed else "fail", "case": mode, "source": result.source,
            "timing_ms": {"total_ms": round((monotonic() - start) * 1000, 3)}}


def run(args, sink):
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        is_fixture = not args.live
        if is_fixture:
            server = stack.enter_context(fixture_server(response_for))
            config = Config.load(fixture_config(scratch, f"http://127.0.0.1:{server.server_port}"))
        else:
            config = Config.load(args.config)
        state = State(scratch / "voice-timing.sqlite3", config.project)
        runtime = make_runtime(config, config.backend)
        turns = Turns(config, state, runtime)
        task = state.create("admin", "Synthetic timing corpus")
        text_cases, fixture_sha = load_fixture(config)
        quick = [item for item in text_cases["benchmarks"] if item["id"] != "near_4k_recall"]
        corpus = cycle(quick)
        rows = []
        runtime_status = speech_status = vision_status = None
        gpu_before = gpu_snapshot() if not is_fixture else {}
        if not is_fixture:
            try:
                runtime.health()
            except JarvisError:
                runtime_status = "The configured local Qwen endpoint is unavailable."
            missing = [name for name in ("faster_whisper", "kokoro_onnx", "onnxruntime", "sounddevice")
                       if find_spec(name) is None]
            if missing:
                speech_status = "Missing Python packages: " + ", ".join(missing)
            elif args.wav_dir is None:
                speech_status = "Provide prerecorded prompts in --wav-dir for real STT timing."
            if not credential_path(config).is_file():
                vision_status = "No registered local vision server. Start jarvis vision-serve."

        def controller(hold=False, device=None):
            if is_fixture:
                speech = FixtureSpeech()
                return Voice(turns, FixtureMic(), speech, speech, FixtureSpeaker(hold))
            opts = config.voice | ({"output_device": device} if device is not None else {})
            return local_voice(replace(config, voice=opts), turns)

        def frames(case):
            return [case["prompt"]] if is_fixture else read_pcm(args.wav_dir / (case["id"] + ".wav"))

        def write(kind, index, case, run_slot, skip=None):
            row = {"kind": kind, "attempt": index, "case": case, "observed_on": (
                "synthetic_http_and_audio" if is_fixture else "configured_windows"),
                "text_fixture_sha256": fixture_sha}
            if skip:
                result = {"status": "not_run", "reason": skip}
            else:
                try:
                    result = run_slot()
                except (JarvisError, OSError, ToolError, ValueError, wave.Error) as exc:
                    result = {"status": "fail", "reason": str(exc)}
            rows.append(sink.write(row | result))

        def text_case(case):
            result = turns.ask(task, case["prompt"], tool_mode="off")
            tokens = result.usage.get("completion_tokens", result.usage.get("eval_count"))
            values = {"first_text_ms": result.first_text_ms, "first_token_ms": result.first_token_ms,
                      "total_ms": result.elapsed_ms}
            return {"status": "pass" if result.usable and result.text.strip() == case["expected"] else "fail",
                    "timing_ms": {key: value for key, value in values.items() if value is not None},
                    "prompt_tokens": result.usage.get("prompt_tokens", result.usage.get("prompt_eval_count")),
                    "completion_tokens": tokens,
                    "completion_tokens_per_second": (round(tokens * 1000 / result.elapsed_ms, 3)
                                                    if tokens and result.elapsed_ms else None)}

        if not runtime_status:
            try:
                turns.ask(task, quick[0]["prompt"], tool_mode="off")
            except (JarvisError, ToolError):
                pass
        for index in range(1, COUNTS["warm_text"] + 1):
            case = next(corpus)
            write("warm_text", index, case["id"], lambda: text_case(case), runtime_status)

        voice_skip = " ".join(problem for problem in (runtime_status, speech_status) if problem) or None
        warm = controller() if not voice_skip else None
        if warm is not None:
            stack.callback(warm.close)
            try:
                voice_case(warm, task, frames(quick[0]), quick[0], fixture=is_fixture)
            except (JarvisError, OSError, ValueError, wave.Error):
                pass
        for kind in ("warm_ptt", "cold_voice"):
            for index in range(1, COUNTS[kind] + 1):
                case = next(corpus)
                def operation():
                    if kind == "warm_ptt":
                        return voice_case(warm, task, frames(case), case, fixture=is_fixture)
                    cold = controller()
                    try:
                        return voice_case(cold, task, frames(case), case, fixture=is_fixture)
                    finally:
                        cold.close()

                write(kind, index, case["id"], operation, voice_skip)
        for index in range(1, COUNTS["vision"] + 1):
            write("vision", index, None, lambda: vision_case(config, state, index, fixture=is_fixture),
                  " ".join(problem for problem in (runtime_status, vision_status) if problem) or None)

        for index in range(1, COUNTS["interrupt"] + 1):
            headset = index > COUNTS["interrupt"] // 2
            device = args.headset_device if headset else args.speaker_device
            skip = voice_skip or ("Supply --headset-device for the ten headset attempts."
                                  if headset and device is None and not is_fixture else None)
            case = {"id": "interrupt", "prompt": INTERRUPT, "expected": ""}
            def interrupt_case():
                voice = controller(hold=True, device=device)
                try:
                    return voice_case(voice, task, frames(case), case, interrupt=True, fixture=is_fixture)
                finally:
                    voice.close()

            write("interrupt", index, "fixture_output" if is_fixture else "headset" if headset else "speakers",
                  interrupt_case, skip)
        metadata = {"kind": "summary", "observed_on": "fixtures" if is_fixture else "configured_windows",
                    "cold_start_scope": "speech adapters; model server is managed separately",
                    "audio_timing": "software sink" if is_fixture else "PortAudio estimated DAC; abort call return",
                    "gpu_before": gpu_before,
                    "gpu_after": gpu_snapshot() if not is_fixture else {},
                    "process_peak_working_set_mib": peak_working_set(os.getpid()),
                    "counts": summary(rows)}
        sink.write(metadata)
        return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    local = Path("jarvis.local.toml")
    parser.add_argument("--config", type=Path, default=local if local.is_file() else Path("jarvis.toml"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--wav-dir", type=Path)
    parser.add_argument("--speaker-device", type=int)
    parser.add_argument("--headset-device", type=int)
    args = parser.parse_args()
    with Jsonl(args.out) as sink:
        report = run(args, sink)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all(row["pass"] == row["scheduled"] for row in report["counts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
