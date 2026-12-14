"""Local Windows audio, faster-whisper CPU INT8, and Kokoro ONNX CPU adapters."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from math import gcd
from queue import Empty, Full, Queue
from threading import Event, Lock
from time import perf_counter

from .config import JarvisError
from .voice import FRAME, RATE


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    kind: str  # "input" | "output"
    hostapi: str
    default_samplerate: float
    is_default: bool = False


def list_audio_devices(kind: str | None = None) -> list[AudioDeviceInfo]:
    """Enumerate available local Windows/PortAudio input/output audio devices."""
    try:
        import sounddevice as sd
    except ImportError:
        return []
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:
        return []

    default_in = None
    default_out = None
    try:
        default_in = device_for(sd, "input", None)
    except Exception:
        pass
    try:
        default_out = device_for(sd, "output", None)
    except Exception:
        pass

    results: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(devices):
        api_idx = int(dev.get("hostapi", -1))
        api_name = hostapis[api_idx]["name"] if 0 <= api_idx < len(hostapis) else "Unknown"
        rate = float(dev.get("default_samplerate", RATE))
        name = str(dev.get("name", f"Device {idx}"))
        if kind in (None, "input") and int(dev.get("max_input_channels", 0)) > 0:
            results.append(AudioDeviceInfo(
                index=idx,
                name=name,
                kind="input",
                hostapi=api_name,
                default_samplerate=rate,
                is_default=(idx == default_in),
            ))
        if kind in (None, "output") and int(dev.get("max_output_channels", 0)) > 0:
            results.append(AudioDeviceInfo(
                index=idx,
                name=name,
                kind="output",
                hostapi=api_name,
                default_samplerate=rate,
                is_default=(idx == default_out),
            ))
    return results


def resample(data, before, after):
    if before == after:
        return data
    from scipy.signal import resample_poly

    divisor = gcd(before, after)
    return resample_poly(data, after // divisor, before // divisor)


def device_for(sd, kind, configured):
    if configured is not None:
        return configured
    for api in sd.query_hostapis():
        index = api[f"default_{kind}_device"]
        if "WASAPI" in api["name"] and index >= 0:
            return index
    return sd.default.device[0 if kind == "input" else 1]


class CaptureFrames:
    def __init__(self, frames, failed, rate):
        self.frames, self.failed, self.rate = frames, failed, rate

    def read(self):
        if self.failed.is_set():
            raise JarvisError("Microphone input dropped frames. Try again or select another input.")
        try:
            return resample(self.frames.get(timeout=0.35), self.rate, RATE)
        except Empty:
            raise JarvisError("No microphone data arrived. Check the Windows input device and permissions.") from None

    def pending(self):
        while not self.frames.empty():
            yield self.read()


class Microphone:
    def __init__(self, device=None):
        self.device = device

    def check_available(self) -> tuple[bool, str]:
        try:
            import sounddevice as sd
        except ImportError:
            return False, "Install the speech dependencies from requirements-voice.txt."
        try:
            device = device_for(sd, "input", self.device)
            if device is None or (isinstance(device, int) and device < 0):
                return False, "No microphone input device detected. Connect a microphone and check Windows sound settings."
            info = sd.query_devices(device, "input")
            if int(info.get("max_input_channels", 0)) <= 0:
                return False, "Selected device has no microphone input channels."
            return True, f"Input ready: {info.get('name', device)}"
        except (sd.PortAudioError, ValueError, KeyError) as exc:
            return False, f"Microphone unavailable: {exc}"

    def refresh_devices(self) -> None:
        """Re-enumerate PortAudio devices after Windows sleep/resume or hotplug."""
        try:
            import sounddevice as sd
            if hasattr(sd, "_terminate") and hasattr(sd, "_initialize"):
                sd._terminate()
                sd._initialize()
        except Exception:
            pass

    @contextmanager
    def open(self):
        import sounddevice as sd

        try:
            device = device_for(sd, "input", self.device)
            info = sd.query_devices(device, "input")
            rate = int(info["default_samplerate"])
            frames, failed = Queue(8), Event()

            def receive(data, _count, _time, status):
                if status.input_overflow:
                    failed.set()
                try:
                    frames.put_nowait(data[:, 0].copy())
                except Full:
                    failed.set()

            # Most Windows endpoints use 48 kHz. Capture natively and resample each 80 ms frame.
            with sd.InputStream(device=device, samplerate=rate, channels=1, dtype="float32",
                                blocksize=rate * FRAME // RATE, latency="low", callback=receive):
                yield CaptureFrames(frames, failed, rate)
        except (sd.PortAudioError, ValueError) as exc:
            raise JarvisError("Cannot use the microphone. Check Windows sound settings, permissions and input device.") from exc


class Whisper:
    def __init__(self, model, threads=4, vad=False):
        self.path, self.threads, self.vad = model, threads, vad
        self.model = None

    def transcribe(self, frames, cancel, on_partial=None):
        if cancel.is_set():
            return ""
        try:
            import numpy as np
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise JarvisError("Install the speech dependencies from requirements-voice.txt.") from exc
        if not self.path.is_dir():
            raise JarvisError("Set voice.whisper_model to a local faster-whisper small.en model folder.")
        if self.model is None:
            self.model = WhisperModel(str(self.path), device="cpu", compute_type="int8",
                                      cpu_threads=self.threads, local_files_only=True)
        if cancel.is_set():
            return ""
        audio = np.concatenate(frames).astype(np.float32, copy=False)
        if not audio.size or float(np.max(np.abs(audio))) < 0.001:
            return ""
        segments, _ = self.model.transcribe(audio, language="en", beam_size=1, temperature=0,
                                             condition_on_previous_text=False, vad_filter=self.vad)
        result = []
        for segment in segments:
            if cancel.is_set():
                return ""
            result.append(segment.text)
            if on_partial is not None:
                try:
                    on_partial(" ".join(result))
                except Exception:
                    pass
        return " ".join(result)


class Kokoro:
    def __init__(self, model, voices, voice, threads=4):
        self.path, self.voices, self.voice, self.threads = model, voices, voice, threads
        self.model = None

    def synthesize(self, text, *, cancel=None):
        if cancel is not None and cancel.is_set():
            return (), 24_000
        try:
            from kokoro_onnx import Kokoro as Engine
            from onnxruntime import InferenceSession, SessionOptions
        except ImportError as exc:
            raise JarvisError("Install the speech dependencies from requirements-voice.txt.") from exc
        if not self.path.is_file() or not self.voices.is_file():
            raise JarvisError("Set voice.kokoro_model and voice.kokoro_voices to the local Kokoro assets.")
        if self.model is None:
            options = SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            session = InferenceSession(str(self.path), sess_options=options, providers=["CPUExecutionProvider"])
            self.model = Engine.from_session(session, str(self.voices))
        if cancel is not None and cancel.is_set():
            return (), 24_000
        return self.model.create(text, voice=self.voice, speed=1.0, lang="en-us")


class Output:
    def __init__(self, device=None):
        self.device, self.stream, self.owner = device, None, None
        self.lock = Lock()
        self.paused = Event()
        self.levels = deque(maxlen=256)  # (time, RMS) of recent audible blocks.

    def check_available(self) -> tuple[bool, str]:
        try:
            import sounddevice as sd
        except ImportError:
            return False, "Install the speech dependencies from requirements-voice.txt."
        try:
            device = device_for(sd, "output", self.device)
            if device is None or (isinstance(device, int) and device < 0):
                return False, "No audio output device detected."
            info = sd.query_devices(device, "output")
            if int(info.get("max_output_channels", 0)) <= 0:
                return False, "Selected device has no audio output channels."
            return True, f"Output ready: {info.get('name', device)}"
        except (sd.PortAudioError, ValueError, KeyError) as exc:
            return False, f"Audio output unavailable: {exc}"

    def pause(self):
        """Play silence, keeping the place, until resume."""
        self.paused.set()

    def resume(self):
        self.paused.clear()

    def level(self, seconds=0.6):
        """The loudest recent playback RMS. The window covers the delay before a microphone hears it."""
        since = perf_counter() - seconds
        return max((level for stamp, level in list(self.levels) if stamp >= since), default=0.0)

    def abort(self, turn_id):
        with self.lock:
            if self.owner == turn_id and self.stream is not None:
                self.stream.abort()

    def play(self, turn_id, samples, rate, cancel, first_audio):
        import sounddevice as sd

        selected = device_for(sd, "output", self.device)
        candidates = (selected, sd.default.device[1]) if self.device is None else (selected,)
        for device in dict.fromkeys(candidates):
            if self._play_device(sd, device, turn_id, samples, rate, cancel, first_audio):
                return
        raise JarvisError("Cannot use the playback device. Check Windows sound settings and output device.")

    def _play_device(self, sd, device, turn_id, samples, rate, cancel, first_audio):
        import numpy as np

        if cancel.is_set():
            return True
        completed = Event()
        offset = 0
        began = False
        try:
            device_rate = int(sd.query_devices(device, "output")["default_samplerate"])
            samples = resample(np.asarray(samples, dtype=np.float32).reshape(-1), rate, device_rate)
            if not len(samples):
                return True

            def deliver(out, count, stamp, _status):
                nonlocal offset, began
                out.fill(0)
                if cancel.is_set():
                    raise sd.CallbackAbort
                if self.paused.is_set():
                    return
                length = min(count, len(samples) - offset)
                out[:length, 0] = samples[offset:offset + length]
                if not began:
                    audible = np.flatnonzero(np.abs(out[:length, 0]) >= 0.001)
                    if audible.size:
                        began = True
                        dac_delay = max(0, stamp.outputBufferDacTime - stamp.currentTime)
                        first_audio(perf_counter() + dac_delay + int(audible[0]) / device_rate)
                if length:
                    self.levels.append((perf_counter(), float(np.sqrt(np.mean(out[:length, 0] ** 2)))))
                offset += length
                if offset >= len(samples):
                    raise sd.CallbackStop

            with self.lock:
                if cancel.is_set():
                    return True
                stream = sd.OutputStream(device=device, samplerate=device_rate, channels=1, dtype="float32",
                                         latency="low", callback=deliver, finished_callback=completed.set)
                try:
                    stream.start()
                except BaseException:
                    stream.close()
                    raise
                self.stream, self.owner = stream, turn_id
        except (sd.PortAudioError, ValueError):
            # Retry only failures before a stream starts, so an audible clause cannot be replayed.
            return False
        try:
            deadline = perf_counter() + len(samples) / device_rate + 2
            while not completed.wait(0.015):
                if cancel.is_set():
                    break
                if self.paused.is_set():
                    deadline = perf_counter() + len(samples) / device_rate + 2
                if perf_counter() > deadline:
                    raise JarvisError("Audio output stalled. Check the Windows playback device.")
            return True
        finally:
            with self.lock:
                try:
                    if (cancel.is_set() or not completed.is_set()) and stream.active:
                        stream.abort()
                finally:
                    self.stream, self.owner = None, None
                    stream.close()


def local_voice(config, turns):
    from .barge_in import BargeIn
    from .voice import Voice
    from .voice_commands import VoiceCommands
    from .wake import WakeDetector

    opts = config.voice

    def asset(key, name):
        return config.config_dir / opts.get(key, str(config.state_dir / "voice-models" / name))

    threads = opts.get("cpu_threads", 4)
    if type(threads) is not int or not 1 <= threads <= 16:
        raise JarvisError("Set voice.cpu_threads to an integer from 1 to 16.")
    vad = opts.get("ptt_vad", False)
    if type(vad) is not bool:
        raise JarvisError("Set voice.ptt_vad to a TOML boolean.")
    for name in ("barge_in", "quick_commands"):
        if type(opts.get(name, True)) is not bool:
            raise JarvisError(f"Set voice.{name} to a TOML boolean.")
    threshold = opts.get("wake_threshold", 0.65)
    if type(threshold) not in {float, int} or not 0.3 <= threshold <= 1:
        raise JarvisError("Set voice.wake_threshold from 0.3 to 1.")
    return Voice(turns, Microphone(opts.get("input_device")),
                 Whisper(asset("whisper_model", "small.en"), threads, vad),
                 Kokoro(asset("kokoro_model", "kokoro-v1.0.onnx"), asset("kokoro_voices", "voices-v1.0.bin"),
                        opts.get("kokoro_voice", "af_heart"), threads),
                 Output(opts.get("output_device")),
                 wake=WakeDetector(threshold, config.state_dir / "voice-models" / "wake"),
                 barge_in=BargeIn() if opts.get("barge_in", True) else None,
                 commands=VoiceCommands(turns) if opts.get("quick_commands", True) else None)
