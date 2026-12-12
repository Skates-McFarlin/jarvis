"""Opt-in local wake detection and Silero command endpointing."""

import re
from collections import deque

from .config import JarvisError
from .voice import FRAME, RATE


WAKE_LABEL = "Hey Jarvis"
ECHO_HOLDOFF = 0.8
FRAME_SECONDS = FRAME / RATE
WAKE_PREFIX = re.compile(r"^\s*hey[\s,]+jarvis\b[\s,.:!?-]*", re.IGNORECASE)


class WakeDetector:
    def __init__(self, threshold):
        self.threshold = threshold
        self.model, self.vad = None, None
        self.consecutive = 0

    def reset(self):
        if self.model is None:
            try:
                from openwakeword import Model, VAD
                from openwakeword.utils import __file__ as utils_path
                from pathlib import Path

                assets = Path(utils_path).resolve().parent / "resources" / "models"
                candidates = list(assets.glob("hey_jarvis*.onnx"))
                if len(candidates) != 1 or any(not (assets / name).is_file() for name in
                                               ("melspectrogram.onnx", "embedding_model.onnx", "silero_vad.onnx")):
                    raise JarvisError("Set up the local openWakeWord ONNX assets before enabling Hey Jarvis.")
                self.vad = VAD(model_path=str(assets / "silero_vad.onnx"))
                self.model = Model(wakeword_models=[str(candidates[0])], inference_framework="onnx")
            except ImportError as exc:
                raise JarvisError("Install requirements-wake.txt before enabling Hey Jarvis.") from exc
        self.model.reset()
        self.vad.reset_states()
        self.consecutive = 0

    @staticmethod
    def pcm16(frame):
        import numpy as np

        return np.clip(frame * 32768, -32768, 32767).astype(np.int16)

    def detect(self, frame):
        score = max(self.model.predict(self.pcm16(frame)).values(), default=0.0)
        self.consecutive = self.consecutive + 1 if score >= self.threshold else 0
        return self.consecutive >= 2

    def probability(self, frame):
        return float(self.vad.predict(self.pcm16(frame), frame_size=640))


class Endpoint:
    """Keep a short lead-in and end after 640 ms of quiet following real speech.

    started holds frames of speech that is already under way.
    """

    def __init__(self, probability, started=()):
        self.probability = probability
        self.lead = deque(maxlen=3)
        self.count = 0
        self.voiced = 0
        self.quiet = 0
        self.frames = list(started)

    def feed(self, frame):
        self.count += 1
        speech = self.probability(frame) >= 0.55
        if not self.frames:
            self.lead.append(frame)
            self.voiced = self.voiced + 1 if speech else 0
            if self.voiced >= 2:
                self.frames.extend(self.lead)
                self.quiet = 0
        else:
            self.frames.append(frame)
            self.quiet = 0 if speech else self.quiet + 1
        if not self.frames:
            return self.count >= 30
        return self.quiet >= 8 or len(self.frames) >= 125

    @property
    def delay(self):
        return self.quiet * FRAME_SECONDS

    def audio(self):
        return self.frames[:len(self.frames) - max(0, self.quiet - 2)]
