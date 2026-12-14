"""Output and time limits for model requests: thinking output room and the per-turn deadline."""

import time
import unittest
from types import SimpleNamespace

from jarvis.config import Endpoint, JarvisError, Mode
from jarvis.runtime import Llama, Ollama, pause_turn_limit, turn_time_limit
from tests.fixture_server import fixture_server


FAST = Mode(max_tokens=1024, temperature=0.7, top_p=0.9, top_k=40)
MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Explain tides."}]


def thinking_profile(ceiling):
    return SimpleNamespace(
        sampling=SimpleNamespace(thinking_max_tokens=ceiling, enable_thinking_kwarg="enable_thinking",
                                 reasoning_format=None),
        capabilities=SimpleNamespace(thinking_mode=True),
    )


class ThinkingOutputLimitTest(unittest.TestCase):
    def runtime(self, cls=Llama, context=4096, ceiling=4096):
        runtime = cls(Endpoint("http://127.0.0.1:9", "fixture"), 30, context)
        runtime.active_model_profile = thinking_profile(ceiling)
        return runtime

    def test_thinking_uses_the_room_the_prompt_leaves_up_to_the_profile_limit(self):
        runtime = self.runtime()
        limit = runtime.output_limit(MESSAGES, "thinking", FAST)
        # A 4K context reserves a quarter (1024) for output; a short prompt leaves far more.
        self.assertGreater(limit, 3000)
        self.assertLess(limit, 4096 - 256 + 1)
        self.assertEqual(self.runtime(context=32768).output_limit(MESSAGES, "thinking", FAST), 4096)

    def test_fast_mode_long_prompts_and_low_ceilings_keep_the_reserve(self):
        runtime = self.runtime()
        self.assertEqual(runtime.output_limit(MESSAGES, "fast", FAST), 1024)
        long_prompt = [{"role": "user", "content": "word " * 4000}]
        self.assertEqual(runtime.output_limit(long_prompt, "thinking", FAST), 1024)
        self.assertEqual(self.runtime(ceiling=800).output_limit(MESSAGES, "thinking", FAST), 1024)
        runtime.active_model_profile = None
        self.assertEqual(runtime.output_limit(MESSAGES, "thinking", FAST), 1024)

    def test_request_body_carries_the_wider_limit(self):
        for cls, read in ((Llama, lambda body: body["max_tokens"]),
                          (Ollama, lambda body: body["options"]["num_predict"])):
            with self.subTest(backend=cls.__name__):
                runtime = self.runtime(cls)
                sent = []
                runtime._exchange = lambda path, body, *args: sent.append(body)
                runtime._generate_once(MESSAGES, "thinking", FAST)
                runtime._generate_once(MESSAGES, "fast", FAST)
                self.assertGreater(read(sent[0]), 3000)
                self.assertEqual(read(sent[1]), 1024)


class TurnTimeLimitTest(unittest.TestCase):
    def test_turn_limit_bounds_requests_that_each_fit_their_own_timeout(self):
        def slow(messages):
            time.sleep(0.6)
            return "late answer"

        with fixture_server(slow) as server:
            runtime = Llama(Endpoint(f"http://127.0.0.1:{server.server_port}", "fixture"), 30, 4096)
            started = time.perf_counter()
            with turn_time_limit(1.0):
                runtime.generate(MESSAGES, "fast", FAST)
                with self.assertRaisesRegex(JarvisError, r"turn exceeded its 1s deadline"):
                    runtime.generate(MESSAGES, "fast", FAST)
            self.assertLess(time.perf_counter() - started, 2.5)
            # Outside a turn only the request's own timeout applies.
            self.assertEqual(runtime.generate(MESSAGES, "fast", FAST).text, "late answer")

    def test_nested_limit_never_extends_the_outer_one(self):
        def slow(messages):
            time.sleep(0.6)
            return "late answer"

        with fixture_server(slow) as server:
            runtime = Llama(Endpoint(f"http://127.0.0.1:{server.server_port}", "fixture"), 30, 4096)
            with turn_time_limit(0.3), turn_time_limit(60):
                with self.assertRaisesRegex(JarvisError, r"turn exceeded its 0.3s deadline"):
                    runtime.generate(MESSAGES, "fast", FAST)

    def test_a_pause_suspends_the_limit_and_then_gives_back_only_the_paused_time(self):
        def slow(messages):
            time.sleep(0.6)
            return "late answer"

        with fixture_server(slow) as server:
            runtime = Llama(Endpoint(f"http://127.0.0.1:{server.server_port}", "fixture"), 30, 4096)
            with turn_time_limit(0.3):
                started = time.perf_counter()
                with pause_turn_limit(), pause_turn_limit():
                    self.assertEqual(runtime.generate(MESSAGES, "fast", FAST).text, "late answer")
                # One pause inside another is not given back twice.
                with self.assertRaisesRegex(JarvisError, r"turn exceeded its 0.3s deadline"):
                    runtime.generate(MESSAGES, "fast", FAST)
                self.assertLess(time.perf_counter() - started, 1.2)


if __name__ == "__main__":
    unittest.main()
