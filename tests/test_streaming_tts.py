"""Phase 3 unit tests: sentence-streaming TTS chunker, Markdown/code-fence sanitizer, and <100ms barge-in."""

from __future__ import annotations

import threading
import time
import unittest

from jarvis.tts_stream import (
    CODE_BLOCK_SPOKEN_CUE,
    SentenceStreamChunker,
    StreamingTtsPipeline,
    sanitize_for_speech,
)


class SpokenTextSanitizerTests(unittest.TestCase):
    def test_strips_markdown_and_normalizes_paths_and_urls(self) -> None:
        raw = (
            "## Summary\n"
            "- **Updated** `core.py` at C:\\Users\\alice\\Downloads\\Jarvis\\jarvis\\core.py\n"
            "- See [Python SQLite Docs](https://docs.python.org/3/library/sqlite3.html) "
            "or visit https://www.cloudflare.com/workers/docs/start for details.\n"
        )
        cleaned = sanitize_for_speech(raw)
        self.assertNotIn("##", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("C:\\Users", cleaned)
        self.assertIn("core.py", cleaned)
        self.assertIn("Python SQLite Docs", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("cloudflare.com", cleaned)


class SentenceStreamChunkerTests(unittest.TestCase):
    def _stream_tokens(self, text: str, chunk_size: int = 5) -> list[str]:
        chunker = SentenceStreamChunker()
        out: list[str] = []
        for i in range(0, len(text), chunk_size):
            out.extend(chunker.feed(text[i:i + chunk_size]))
        out.extend(chunker.feed("", final=True))
        return out

    def test_no_false_splits_on_abbreviations_decimals_versions_and_filenames(self) -> None:
        text = (
            "Dr. Smith tested Qwen 3.5 at 5.6 GB VRAM e.g. using v1.2 settings "
            "from core.py and q4-plan.md i.e. zero regressions. Next sentence!"
        )
        # Stream 3 chars at a time to exercise mid-token decimal/filename/abbreviation boundaries
        segments = self._stream_tokens(text, chunk_size=3)
        self.assertEqual(len(segments), 2)
        self.assertIn("Dr. Smith tested Qwen 3.5 at 5.6 GB VRAM", segments[0])
        self.assertIn("core.py and q4-plan.md", segments[0])
        self.assertEqual(segments[1], "Next sentence!")

    def test_clause_boundaries_only_split_above_80_chars(self) -> None:
        short_clause = "First, second, third; done."
        segments = self._stream_tokens(short_clause, chunk_size=4)
        self.assertEqual(segments, ["First, second, third; done."])

        long_clause = (
            "When configuring local inference for eight gigabytes of video memory on Windows laptops, "
            "quantized key value caches keep latency low."
        )
        long_segments = self._stream_tokens(long_clause, chunk_size=6)
        self.assertEqual(len(long_segments), 2)
        self.assertGreaterEqual(len(long_segments[0]), 80)
        self.assertTrue(long_segments[0].endswith(","))
        self.assertEqual(long_segments[1], "quantized key value caches keep latency low.")

    def test_fenced_code_block_suppressed_with_single_cue_mid_stream(self) -> None:
        text = (
            "Here is the command to run.\n"
            "```bash\n"
            "llama-server --ctx-size 16384 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on\n"
            "```\n"
            "Let me know if you want to adjust it."
        )
        segments = self._stream_tokens(text, chunk_size=4)
        self.assertEqual(segments[0], "Here is the command to run.")
        self.assertEqual(segments[1], CODE_BLOCK_SPOKEN_CUE)
        self.assertEqual(segments[2], "Let me know if you want to adjust it.")
        self.assertEqual(len(segments), 3)
        # Raw CLI flags must never be spoken
        joined = " ".join(segments)
        self.assertNotIn("--ctx-size", joined)
        self.assertNotIn("q8_0", joined)


class ProducerConsumerAndBargeInTests(unittest.TestCase):
    def test_pipeline_overlaps_synthesis_and_playback_and_barge_in_under_100ms(self) -> None:
        playing_first = threading.Event()
        second_synthesized = threading.Event()
        abort_called = threading.Event()
        played_segments: list[str] = []

        class StubSynth:
            def __init__(self) -> None:
                self.count = 0

            def synthesize(self, text: str, *, cancel: threading.Event | None = None):
                if cancel is not None and cancel.is_set():
                    return (), 24_000
                self.count += 1
                if self.count == 2:
                    second_synthesized.set()
                return text, 24_000

        class StubOutput:
            def __init__(self) -> None:
                self.aborted: list[str] = []

            def abort(self, turn_id: str) -> None:
                self.aborted.append(turn_id)
                abort_called.set()

            def play(self, turn_id: str, audio, rate: int, cancel: threading.Event, first_audio) -> None:
                if cancel.is_set():
                    return
                played_segments.append(str(audio))
                first_audio(time.perf_counter())
                playing_first.set()
                # Hold playback until cancel/abort arrives
                cancel.wait(timeout=3.0)

        synth = StubSynth()
        output = StubOutput()
        pipeline = StreamingTtsPipeline(synth, output)
        pipeline.start()

        # Stream 6 sentences into the pipeline
        for i in range(1, 7):
            pipeline.feed(f"Sentence number {i} is ready for audio playback. ")

        # Verify segment 1 is playing AND segment 2 was synthesized concurrently while segment 1 plays!
        self.assertTrue(playing_first.wait(timeout=2.0))
        self.assertTrue(second_synthesized.wait(timeout=2.0))

        # Trigger barge-in and verify <100ms latency + both queues drained + playback aborted
        latency_ms = pipeline.barge_in()
        self.assertLess(latency_ms, 100.0)
        self.assertTrue(abort_called.is_set())
        self.assertTrue(pipeline.text_queue.empty())
        self.assertTrue(pipeline.audio_queue.empty())
        self.assertEqual(output.aborted, [pipeline.turn_id])

        pipeline.finish(timeout=2.0)
        self.assertEqual(len(played_segments), 1)


if __name__ == "__main__":
    unittest.main()
