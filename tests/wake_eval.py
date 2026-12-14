"""Replay labelled wake recordings locally and count false and missed wakes."""

import argparse
import json
import wave
from pathlib import Path

from jarvis.config import JarvisError
from jarvis.voice import FRAME, RATE
from jarvis.wake import WakeDetector
from tests.voice_timing import read_pcm


def evaluate(detector, directory, *, positive):
    import numpy as np

    files = sorted(directory.glob("*.wav"))
    if not files:
        raise JarvisError("Each labelled directory needs at least one .wav recording.")
    samples = activations = missed = 0
    for file in files:
        detector.reset()
        clip_activations = quiet = 0
        for frame in read_pcm(file, limit=300):
            samples += len(frame)
            if quiet:
                quiet -= 1
                continue
            frame = np.pad(frame, (0, FRAME - len(frame))) if len(frame) < FRAME else frame
            if detector.detect(frame):
                clip_activations += 1
                detector.reset()
                quiet = 10  # Match the tray's 800 ms post-turn window.
        activations += clip_activations
        missed += int(clip_activations == 0)
    duration = samples / RATE
    metrics = {"recordings": len(files), "duration_seconds": round(duration, 3), "activations": activations}
    if positive:
        return metrics | {"missed": missed, "miss_rate": round(missed / len(files), 4)}
    return metrics | {"false_activations_per_hour": round(3600 * activations / duration, 3) if duration else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordinary", type=Path, help="Directory of negative desktop speech/noise WAV files")
    parser.add_argument("--wake", type=Path, help="Directory of WAV files with one intended wake per clip")
    parser.add_argument("--echo", type=Path, help="Optional negative WAV files recorded with speakers playing")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--models", type=Path, default=Path(".jarvis/voice-models/wake"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0.3 <= args.threshold <= 1:
        parser.error("Use a threshold from 0.3 to 1.")
    detector = WakeDetector(args.threshold, args.models)
    groups = {}
    for name in ("ordinary", "wake", "echo"):
        directory = getattr(args, name)
        try:
            detector.reset()
            if directory is None:
                raise JarvisError("No labelled WAV directory was supplied.")
            groups[name] = {"status": "measured"} | evaluate(detector, directory, positive=name == "wake")
        except (JarvisError, OSError, ValueError, wave.Error) as exc:
            groups[name] = {"status": "not_run", "reason": str(exc)}
    report = {"threshold": args.threshold, "mode": "offline audio replay", "groups": groups}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all(groups[name]["status"] == "measured" for name in ("ordinary", "wake")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
