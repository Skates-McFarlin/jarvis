"""Incremental sentence/clause TTS chunker, Markdown/code-block sanitizer, and producer-consumer pipeline.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
All synthesis runs strictly on CPU (Kokoro ONNX CPUExecutionProvider).
"""

from __future__ import annotations

import inspect
from queue import Empty, Full, Queue
import re
from threading import Event, Lock, Thread
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit
from uuid import uuid4


CODE_BLOCK_SPOKEN_CUE = "I've written the code in the chat window."
DEFAULT_CLAUSE_MIN_CHARS = 80
DEFAULT_MAX_CHUNK_CHARS = 240
DEFAULT_TEXT_QUEUE_SIZE = 8
DEFAULT_AUDIO_QUEUE_SIZE = 2
_POLL_INTERVAL_S = 0.005

# Common abbreviations that end in a period and must NOT trigger a sentence split.
ABBREVIATIONS: frozenset[str] = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
    "vs.", "etc.", "e.g.", "i.e.", "fig.", "no.", "st.",
    "inc.", "ltd.", "corp.", "dept.", "est.", "approx.",
    "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.",
    "sep.", "sept.", "oct.", "nov.", "dec.",
})

# Markdown & text normalization patterns for pre-TTS sanitization.
_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\([^)\n]*\)")
_CITATION_TAG_RE = re.compile(r"\[[WCDMR][a-f0-9]+\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>)\]]+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\|\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_.$ -]+\\)[^\s<>\"'|?*]+"
)
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_VERSION_DOT_RE = re.compile(r"(?:^|[\s(\[])v?\d+(?:\.\d+)+\.$", re.IGNORECASE)
_INITIAL_RE = re.compile(r"(?:^|[\s(\[])(?:[A-Za-z]\.){1,4}$")
_FILENAME_EXT_RE = re.compile(
    r"[A-Za-z0-9_-]+\.(?:py|md|txt|pdf|docx|json|toml|yaml|yml|qml|js|ts|html|css|onnx|bin|exe|dll|sqlite3|csv|log)$",
    re.IGNORECASE,
)


def _normalize_url(match: re.Match[str]) -> str:
    raw = match.group(0).rstrip(".,;:!?)")
    trailing = match.group(0)[len(raw):]
    try:
        host = (urlsplit(raw).hostname or "").strip()
    except ValueError:
        host = ""
    if host.lower().startswith("www."):
        host = host[4:]
    return f"{host}{trailing}" if host else ""


def _normalize_windows_path(match: re.Match[str]) -> str:
    raw = match.group(0)
    stripped = raw.rstrip(".,;:!?)")
    trailing = raw[len(stripped):]
    parts = [p for p in stripped.split("\\") if p]
    if not parts:
        return ""
    return f"{parts[-1]}{trailing}"


def sanitize_for_speech(text: str) -> str:
    """Sanitize Markdown, URLs, and raw Windows paths into clean, natural spoken text."""
    if not text:
        return ""
    cleaned = _CONTROL_RE.sub("", text)
    # Remove bare citation markers like [W1a2b] or [D1], keep normal link text.
    cleaned = _CITATION_TAG_RE.sub("", cleaned)
    cleaned = _MD_LINK_RE.sub(
        lambda m: "" if re.fullmatch(r"[WCDMR][a-f0-9]+", m.group(1) or "", re.IGNORECASE) else m.group(1),
        cleaned,
    )
    # Normalize URLs to domain names and Windows paths to basenames.
    cleaned = _URL_RE.sub(_normalize_url, cleaned)
    cleaned = _WIN_PATH_RE.sub(_normalize_windows_path, cleaned)
    # Strip Markdown headings, list bullets, inline code ticks, and emphasis markers.
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("~~", "")
    cleaned = cleaned.translate(str.maketrans("", "", "*#\x60"))
    # Collapse whitespace.
    return " ".join(cleaned.split())


def _is_false_period_split(prefix: str, remainder: str) -> bool:
    """Return True if the period at the end of `prefix` should NOT split a sentence."""
    if not prefix.endswith("."):
        return False
    # If the very next character is non-whitespace (e.g. 3.5, v1.2, core.py, q4-plan.md),
    # it is part of a decimal, version, or filename — never a sentence boundary.
    if remainder and not remainder[0].isspace() and remainder[0] not in "\"')]}":
        return True
    tokens = prefix.split()
    if not tokens:
        return False
    last_token = tokens[-1].lstrip("(\"'[")
    if last_token.casefold() in ABBREVIATIONS:
        return True
    if _INITIAL_RE.search(prefix):
        return True
    if _VERSION_DOT_RE.search(prefix):
        return True
    # Guard against `e.g.` / `i.e.` followed by comma or space, and filenames with trailing dot
    bare = last_token.rstrip(".,;:!?\"')]}")
    if "." in bare and _FILENAME_EXT_RE.fullmatch(bare):
        # e.g. "We updated core.py. Next step..." -> the final dot IS a sentence boundary,
        # whereas "core.py" itself has no trailing dot.
        return False
    return False


class SentenceStreamChunker:
    """Incremental token-stream chunker with code-fence suppression and smart clause splitting.

    Emits speakable segments on:
    - Paragraph breaks (`\\n\\n`)
    - Sentence boundaries (`.`, `?`, `!`) guarded against abbreviations, decimals, versions, and filenames
    - Clause boundaries (`;`, `:`, `,`) only when buffered text exceeds `clause_min_chars` (~80 chars)
    - Fenced code blocks (` ``` ... ``` `) mid-stream: emits one concise cue per block and suppresses raw code
    """

    def __init__(
        self,
        *,
        clause_min_chars: int = DEFAULT_CLAUSE_MIN_CHARS,
        max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
        code_block_cue: str = CODE_BLOCK_SPOKEN_CUE,
    ) -> None:
        self.clause_min_chars = max(20, int(clause_min_chars))
        self.max_chars = max(self.clause_min_chars + 20, int(max_chars))
        self.code_block_cue = code_block_cue
        self.pending = ""
        self._in_code_block = False
        self._fence_char = "`"
        self._fence_len = 3
        self._code_cue_emitted = False

    def reset(self) -> None:
        self.pending = ""
        self._in_code_block = False
        self._fence_char = "`"
        self._fence_len = 3
        self._code_cue_emitted = False

    def _find_fence(self, text: str, *, closing: bool = False) -> tuple[int, int, str, int] | None:
        """Find opening or closing fenced code block marker (` ``` ` or `~~~`)."""
        if closing:
            pattern = re.compile(
                rf"(?:^|\n)[ \t]{{0,3}}({re.escape(self._fence_char)}{{{self._fence_len},}})[ \t]*(?=\n|$)"
            )
            match = pattern.search(text)
            if not match:
                return None
            return match.start(), match.end(), self._fence_char, len(match.group(1))
        pattern = re.compile(r"(?:^|\n)[ \t]{0,3}(`{3,}|~{3,})[^\n]*(?:\n|$)")
        match = pattern.search(text)
        if not match:
            return None
        marker = match.group(1)
        return match.start(), match.end(), marker[0], len(marker)

    def _find_split_index(self, text: str, *, final: bool) -> int | None:
        """Find the earliest valid split point in `text`, respecting false-split guards."""
        n = len(text)
        if n == 0:
            return None

        # 1. Paragraph break (\n\n)
        para_idx = text.find("\n\n")
        if para_idx != -1 and para_idx <= self.max_chars:
            return para_idx + 2

        # 1b. Line-per-item lists (e.g. "1\n2\n3" or "- item\n- item")
        nl_idx = text.find("\n")
        if nl_idx > 0 and nl_idx <= self.max_chars:
            first_line = text[:nl_idx].strip()
            if re.fullmatch(r"\d+[.)]?", first_line) or re.match(r"^(?:[-*+]|\d+[.)])\s+\S", first_line):
                return nl_idx + 1

        # 2. Scan for sentence boundaries (., ?, !) or clause boundaries (;, :, , when >= clause_min_chars)
        limit = min(n, self.max_chars)
        i = 0
        while i < limit:
            ch = text[i]
            if ch in ".?!":
                end = i + 1
                # Include closing quotes/brackets immediately after punctuation
                while end < n and text[end] in "\"')]}":
                    end += 1
                # Wait for at least one following char unless final=True so we don't split
                # mid-decimal ("3." + "5") or mid-filename ("core." + "py") or mid-abbrev ("e." + "g.")
                if end == n and not final:
                    break
                remainder = text[end:]
                if ch == "." and _is_false_period_split(text[:i + 1], remainder):
                    i += 1
                    continue
                if end == n or remainder[0].isspace():
                    return end
            elif ch in ";:," and (i + 1) >= self.clause_min_chars:
                end = i + 1
                if end == n and not final:
                    break
                if end == n or text[end].isspace():
                    return end
            i += 1

        # 3. Hard wrap if buffer exceeds max_chars without punctuation
        if n > self.max_chars:
            cut = text.rfind(" ", self.clause_min_chars, self.max_chars + 1)
            if cut < 0:
                cut = text.rfind("\n", self.clause_min_chars, self.max_chars + 1)
            if cut < 0:
                cut = self.max_chars
            return cut

        if final:
            return n
        return None

    def _emit_prose(self, text: str, *, final: bool) -> Iterator[str]:
        buf = text
        while buf:
            # Hold back trailing 1-2 backticks or tildes when non-final in case a fence is forming.
            if not final and re.search(r"(?:^|\n)[ \t]{0,3}(?:`{1,2}|~{1,2})$", buf):
                break
            idx = self._find_split_index(buf, final=final)
            if idx is None:
                break
            part, buf = buf[:idx], buf[idx:].lstrip(" \t\r\n")
            cleaned = sanitize_for_speech(part)
            if cleaned:
                yield cleaned
        self.pending = buf

    def feed(self, text: str, *, final: bool = False) -> Iterator[str]:
        """Feed a streamed token chunk and yield any ready, sanitized speakable segments."""
        if text:
            self.pending += text

        while self.pending:
            if self._in_code_block:
                closing = self._find_fence(self.pending, closing=True)
                if closing is not None:
                    _, end, _, _ = closing
                    # If the closing fence was at end-of-buffer without trailing newline and not final,
                    # wait briefly unless we're final or have a newline.
                    if end == len(self.pending) and not final and not self.pending.endswith("\n"):
                        break
                    self.pending = self.pending[end:].lstrip("\r\n")
                    self._in_code_block = False
                    self._code_cue_emitted = False
                    continue
                # Discard buffered code body, keeping only the last line in case a closing fence is split across tokens.
                if final:
                    self.pending = ""
                    self._in_code_block = False
                    self._code_cue_emitted = False
                else:
                    last_nl = self.pending.rfind("\n")
                    if last_nl >= 0:
                        self.pending = self.pending[last_nl:]
                break

            # Not currently inside a code block: check for an opening fence.
            opening = self._find_fence(self.pending, closing=False)
            if opening is not None:
                start, end, fence_char, fence_len = opening
                # Wait for newline after opening fence tag (e.g. ```python\n) unless final
                if end == len(self.pending) and not final and not self.pending.endswith("\n"):
                    break
                before = self.pending[:start]
                after = self.pending[end:]
                if before.strip():
                    for seg in self._emit_prose(before, final=True):
                        yield seg
                self._in_code_block = True
                self._fence_char = fence_char
                self._fence_len = fence_len
                if not self._code_cue_emitted and self.code_block_cue:
                    self._code_cue_emitted = True
                    yield self.code_block_cue
                self.pending = after
                continue

            # Normal prose streaming: emit ready segments and stop if remainder needs more tokens.
            before_pending = self.pending
            yielded_any = False
            for seg in self._emit_prose(self.pending, final=final):
                yielded_any = True
                yield seg
            if self.pending == before_pending and not yielded_any:
                break


class StreamingTtsPipeline:
    """Two-stage bounded producer-consumer TTS pipeline with <100ms barge-in cancellation.

    Stage 1: `text_queue` -> Kokoro ONNX CPU synthesis worker -> `audio_queue`
    Stage 2: `audio_queue` -> audio playback worker
    """

    def __init__(
        self,
        synthesizer: Any,
        output: Any,
        *,
        cancel: Event | None = None,
        turn_id: str | None = None,
        text_queue_size: int = DEFAULT_TEXT_QUEUE_SIZE,
        audio_queue_size: int = DEFAULT_AUDIO_QUEUE_SIZE,
        chunker: SentenceStreamChunker | None = None,
        on_segment: Callable[[str], None] | None = None,
        on_first_audio: Callable[[float], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        muted: Callable[[], bool] | None = None,
    ) -> None:
        self.synthesizer = synthesizer
        self.output = output
        self.cancel = cancel if cancel is not None else Event()
        self.turn_id = turn_id or uuid4().hex
        self.text_queue: Queue[str] = Queue(maxsize=max(1, int(text_queue_size)))
        self.audio_queue: Queue[tuple[Any, int]] = Queue(maxsize=max(1, int(audio_queue_size)))
        self.chunker = chunker if chunker is not None else SentenceStreamChunker()
        self._on_segment = on_segment
        self._on_first_audio = on_first_audio
        self._on_error = on_error
        self._muted = muted
        self._text_done = Event()
        self._audio_done = Event()
        self._failed = Event()
        self._lock = Lock()
        self._started = False
        self._synth_thread: Thread | None = None
        self._play_thread: Thread | None = None
        self.barge_in_latency_ms: float | None = None
        self.synthesized_segments: list[str] = []
        self._synth_accepts_cancel = self._check_synth_cancel()

    def _check_synth_cancel(self) -> bool:
        try:
            sig = inspect.signature(self.synthesizer.synthesize)
            return "cancel" in sig.parameters
        except (TypeError, ValueError, AttributeError):
            return False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            self._synth_thread = Thread(
                target=self._synthesis_worker,
                name="jarvis-tts-synth",
                daemon=True,
            )
            self._play_thread = Thread(
                target=self._playback_worker,
                name="jarvis-tts-play",
                daemon=True,
            )
            self._synth_thread.start()
            self._play_thread.start()

    def _put_cancellable(self, q: Queue, item: Any) -> bool:
        while not self.cancel.is_set() and not self._failed.is_set():
            try:
                q.put_nowait(item)
                return True
            except Full:
                self.cancel.wait(_POLL_INTERVAL_S)
        return False

    def feed(self, token: str, *, final: bool = False) -> None:
        """Feed a streamed token chunk into the chunker and enqueue speakable segments."""
        if self.cancel.is_set() or self._failed.is_set():
            return
        if not self._started:
            self.start()
        for segment in self.chunker.feed(token, final=final):
            if self.cancel.is_set() or self._failed.is_set():
                return
            if self._on_segment is not None:
                try:
                    self._on_segment(segment)
                except Exception:
                    pass
            self._put_cancellable(self.text_queue, segment)

    def finish(self, *, timeout: float | None = None) -> None:
        """Flush any remaining buffered text and wait for synthesis & playback to complete."""
        if not self.cancel.is_set() and not self._failed.is_set():
            self.feed("", final=True)
        self._text_done.set()
        if self._synth_thread is not None:
            self._synth_thread.join(timeout=timeout)
        if self._play_thread is not None:
            self._play_thread.join(timeout=timeout)

    def _drain_queues(self) -> int:
        drained = 0
        for q in (self.text_queue, self.audio_queue):
            while True:
                try:
                    q.get_nowait()
                    drained += 1
                except Empty:
                    break
        return drained

    def barge_in(self) -> float:
        """Immediately stop playback, drain both queues, and abort pending synthesis (<100ms)."""
        started = time.perf_counter()
        self.cancel.set()
        self._text_done.set()
        self._drain_queues()
        try:
            self.output.abort(self.turn_id)
        except Exception:
            pass
        # Drain again in case a worker pushed an item concurrently right as cancel was set.
        self._drain_queues()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self.barge_in_latency_ms = elapsed_ms
        return elapsed_ms

    def _synthesis_worker(self) -> None:
        try:
            while not self.cancel.is_set() and not self._failed.is_set():
                try:
                    segment = self.text_queue.get(timeout=_POLL_INTERVAL_S)
                except Empty:
                    if self._text_done.is_set() and self.text_queue.empty():
                        return
                    continue
                if self.cancel.is_set():
                    return
                if self._synth_accepts_cancel:
                    audio, rate = self.synthesizer.synthesize(segment, cancel=self.cancel)
                else:
                    audio, rate = self.synthesizer.synthesize(segment)
                if self.cancel.is_set():
                    return
                self.synthesized_segments.append(segment)
                self._put_cancellable(self.audio_queue, (audio, rate))
        except Exception as exc:
            self._failed.set()
            if self._on_error is not None:
                try:
                    self._on_error(exc)
                except Exception:
                    pass
        finally:
            self._audio_done.set()

    def _playback_worker(self) -> None:
        try:
            while not self.cancel.is_set() and not self._failed.is_set():
                try:
                    audio, rate = self.audio_queue.get(timeout=_POLL_INTERVAL_S)
                except Empty:
                    if self._audio_done.is_set() and self.audio_queue.empty():
                        return
                    continue
                if self.cancel.is_set():
                    return
                if self._muted is not None and self._muted():
                    continue
                first_audio_cb = self._on_first_audio or (lambda _stamp: None)
                self.output.play(self.turn_id, audio, rate, self.cancel, first_audio_cb)
        except Exception as exc:
            self._failed.set()
            if self._on_error is not None:
                try:
                    self._on_error(exc)
                except Exception:
                    pass
