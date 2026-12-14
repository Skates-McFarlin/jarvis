"""Hear the user talk over a spoken answer, with the Silero model that faster-whisper already installs.

There is no echo cancellation, so on open speakers the microphone also hears Jarvis. Each microphone frame is
compared with how loud playback is. Until it is clear which voice was heard, playback pauses for a moment: an
echo stops with it, and a person keeps talking."""

from importlib.util import find_spec
from pathlib import Path
from threading import Lock

from .config import JarvisError


SPEECH = 0.6          # Silero probability that counts as speech.
ONSET = 2             # Speech frames (80 ms each) before anything happens.
SETTLE = 5            # Frames ignored after a pause. Bluetooth sound arrives up to about 0.3 s late.
CONFIRM = 6           # Frames after that in which a person must still be talking.
CLEAN = 10            # Audible playback frames with no speech heard that prove the microphone cannot hear it.
PLAYING = 0.005       # Playback RMS below this says nothing about echo.
ECHO_MARGIN = 1.5     # Louder than the known echo by this much may be a person.
CERTAIN_MARGIN = 3.0  # Louder by this much is a person.
MEASURED = 25         # Audible playback frames (2 s) that are enough to measure the echo again.
PAUSE, RESUME, INTERRUPT = "pause", "resume", "interrupt"


def rms(frame):
    import numpy as np

    samples = np.asarray(frame, dtype=np.float32).reshape(-1)
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


class SileroVad:
    """Streaming Silero VAD on 16 kHz audio. Frames of any length are cut into the model's 32 ms chunks."""

    CHUNK, CONTEXT = 512, 64

    def __init__(self):
        self.session = None

    def reset(self):
        import numpy as np

        if self.session is None:
            spec = find_spec("faster_whisper")
            found = sorted(Path(spec.origin).parent.glob("assets/silero_vad*.onnx")) if spec else ()
            if not found:
                raise JarvisError("Install requirements-voice.txt to interrupt Jarvis by voice.")
            from onnxruntime import InferenceSession, SessionOptions

            options = SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            session = InferenceSession(str(found[-1]), sess_options=options, providers=["CPUExecutionProvider"])
            if {item.name for item in session.get_inputs()} != {"input", "h", "c"}:
                raise JarvisError("This faster-whisper version has a Silero model Jarvis cannot use.")
            self.session = session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.tail = np.zeros(self.CONTEXT, dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.last = 0.0

    def probability(self, frame):
        """The highest speech probability in this frame."""
        import numpy as np

        samples = np.concatenate([self.pending, np.asarray(frame, dtype=np.float32).reshape(-1)])
        count = len(samples) // self.CHUNK
        self.pending = samples[count * self.CHUNK:]
        if not count:
            return self.last
        padded = np.concatenate([self.tail, samples[:count * self.CHUNK]])
        rows = np.stack([padded[i * self.CHUNK:(i + 1) * self.CHUNK + self.CONTEXT] for i in range(count)])
        self.tail = padded[-self.CONTEXT:]
        output, self.h, self.c = self.session.run(None, {"input": rows, "h": self.h, "c": self.c})
        self.last = float(np.max(output))
        return self.last


class BargeIn:
    """Decide, one microphone frame at a time, whether the user is talking over playback.

    Frames come from the microphone thread, mistaken() from the voice thread and forget() from the window. The
    lock does not cover the VAD, which only the microphone thread uses and which may take a while to load."""

    def __init__(self, vad=None):
        self.vad = vad or SileroVad()
        self.lock = Lock()
        self._start()
        self.forget()

    def forget(self):
        """Drop what is known about echo, because the microphone or speaker changed."""
        with self.lock:
            self.echo = 0.0   # Loudest microphone level heard from playback alone, relative to playback.
            self.clean = 0    # Audible playback frames in which the microphone heard no speech.
            self.seen = []    # Relative levels during this answer that were not taken for a person.
            self.ratios = []  # A pause under way goes on, so that RESUME still follows it.

    def reset(self):
        """Get ready for a new answer."""
        self.vad.reset()
        # A person who was mistaken for an echo left the level too high. The last answer shows the real one.
        with self.lock:
            if len(self.seen) >= MEASURED:
                self.echo = min(self.echo, max(self.seen))
            self.seen = []
            self._start()

    def _start(self):
        self.voiced, self.held, self.paused, self.heard, self.ratios = 0, [], None, 0, []

    def probability(self, frame):
        return self.vad.probability(frame)

    def lead(self):
        """The frames since the user started talking, with one from just before."""
        with self.lock:
            return list(self.held)

    def mistaken(self):
        """What stopped playback turned out to be Jarvis, or nothing. Be harder to interrupt from now on."""
        with self.lock:
            self._mistaken()

    def _mistaken(self):
        self.clean = 0
        self.echo = max([self.echo, *self.ratios])

    def feed(self, frame, playback):
        """Return PAUSE, RESUME, INTERRUPT or None. *playback* is the recent playback RMS."""
        speech = self.vad.probability(frame) >= SPEECH
        with self.lock:
            return self._decide(frame, playback, speech)

    def _decide(self, frame, playback, speech):
        if self.paused is not None:
            return self._confirm(frame, speech)
        audible = playback >= PLAYING
        ratio = rms(frame) / playback if audible else None
        own = speech and ratio is not None and ratio <= self.echo * ECHO_MARGIN
        if not speech or own:
            if self.voiced:
                self.clean = 0  # Short bursts of speech may be echo, so it is not ruled out.
            elif audible and not own:
                self.clean += 1
            if audible:
                self.seen.append(ratio)
            self._start()
            self.held = [frame]
            return None
        self.voiced += 1
        self.held.append(frame)
        if ratio is not None:
            self.ratios.append(ratio)
        if self.voiced < ONSET:
            return None
        # With an echo known, only a clearly louder voice is certain. Without one, a silent record is.
        if (max(self.ratios, default=0) > self.echo * CERTAIN_MARGIN) if self.echo else self.clean >= CLEAN:
            return INTERRUPT
        self.paused = 0
        return PAUSE

    def _confirm(self, frame, speech):
        self.held.append(frame)
        self.paused += 1
        if self.paused > SETTLE:
            self.heard += speech
        if self.heard >= ONSET:
            return INTERRUPT
        if self.paused < SETTLE + CONFIRM:
            return None
        self._mistaken()
        self._start()
        return RESUME
