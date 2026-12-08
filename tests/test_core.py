import _thread
import json
import tempfile
import threading
import unittest
from pathlib import Path

from jarvis.config import Config, Endpoint, JarvisError
from jarvis.core import Core, message
from jarvis.hardware import read_placement
from jarvis.runtime import Llama, make_runtime
from jarvis.state import State
from jarvis.suite import cancellation, lifecycle, load_fixture, probe
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server


class LocalCoreTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.server = self.enterContext(fixture_server())
        self.config = Config.load(fixture_config(folder, f"http://127.0.0.1:{self.server.server_port}"))
        self.runtime = make_runtime(self.config, "llama")
        self.db = self.config.state_dir / "state.sqlite3"
        self.state = State(self.db, "test")
        self.core = Core(self.config, self.state, self.runtime)

    def test_lifecycle_and_wire_messages_after_reset(self):
        fixture, _ = load_fixture(self.config)
        self.assertEqual(lifecycle(self.config, self.runtime, fixture)["status"], "pass")
        first, second = [request["messages"] for _, request in self.server.requests][-2:]
        self.assertEqual([msg["role"] for msg in first], ["system", "user"])
        self.assertIn("Pilot opening date: January 14", first[-1]["content"])
        self.assertEqual(first, second[:2])
        self.assertEqual(second[-2]["content"], "January 14 / ORBIT")
        self.assertNotIn("TRANSIENT-MARIGOLD-93", json.dumps(first + second))
        self.assertNotIn("private fixture trace", json.dumps(first + second))

    def test_waiting_resume_and_project_isolation(self):
        task_id = self.state.create("admin", "Goal")
        self.state.update(task_id, {"facts": ["Durable value"]}, "waiting")
        with self.assertRaises(JarvisError):
            self.state.complete(task_id)
        other = State(self.db, "other")
        with self.assertRaises(JarvisError):
            other.status(task_id)
        reopened = State(self.db, "test")
        self.assertEqual(reopened.status(task_id)["state"]["facts"], ["Durable value"])
        reopened.update(task_id, {}, "active")
        first = reopened.complete(task_id)
        self.assertEqual(first["completed"], 1)
        self.assertFalse(self.state.complete(task_id)["counted"])
        self.assertEqual(other.status()["completed"], 0)

    def test_open_objective_drops_old_history_and_preserves_state(self):
        task = self.state.create("marketing", "Ongoing")
        self.state.update(task, {"facts": ["Persistent fact"]})
        self.core.ask(task, "OLD-CHAT", "fast")
        for number in range(3):
            self.state.complete(self.state.create("admin", f"Goal {number}"))
        _, generation, context = self.core.request_context(task, "Next turn")
        self.assertEqual(generation, 2)
        self.assertEqual(len(context), 2)
        self.assertNotIn("OLD-CHAT", json.dumps(context))
        self.assertIn("Persistent fact", context[-1]["content"])

    def test_concurrent_completion_counts_once_and_stale_turn_is_rejected(self):
        task = self.state.create("admin", "Goal")
        snapshot, _, _, generation = self.state.snapshot(task, 1)
        barrier = threading.Barrier(2)
        results = []

        def complete():
            barrier.wait()
            results.append(self.state.complete(task))

        threads = [threading.Thread(target=complete) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertEqual(sorted(row["counted"] for row in results), [False, True])
        self.assertEqual(self.state.status()["completed"], 1)
        with self.assertRaises(JarvisError):
            self.state.save_turn(snapshot, generation, "stale", "stale")

    def test_real_disconnect_with_both_protocols(self):
        fixture, _ = load_fixture(self.config)
        for backend in ("llama", "ollama"):
            with self.subTest(backend=backend):
                self.server.disconnected.clear()
                runtime = make_runtime(self.config, backend)
                row = cancellation(self.config, runtime, fixture, backend)
                self.assertEqual(row["status"], "pass")
                self.assertTrue(self.server.disconnected.wait(1))

    def test_interrupt_while_waiting_for_headers_does_not_save(self):
        task = self.state.create("admin", "Goal")

        def interrupt():
            if self.server.delayed.wait(2):
                _thread.interrupt_main()

        thread = threading.Thread(target=interrupt, daemon=True)
        thread.start()
        result = self.core.ask(task, "delay headers", "fast")
        thread.join(2)
        self.assertTrue(result.canceled)
        self.assertIsNotNone(result.cancel_close_ms)
        self.assertEqual(self.state.snapshot(task, 1)[2], [])
        self.assertEqual(self.state.status()["completed"], 0)

    def test_broken_or_truncated_stream_does_not_save(self):
        task = self.state.create("admin", "Goal")
        with self.assertRaisesRegex(JarvisError, "before its terminal event"):
            self.core.ask(task, "break stream", "fast")
        result = self.core.ask(task, "truncate stream", "fast")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(self.state.snapshot(task, 1)[2], [])
        self.state.update(task, {}, "canceled")
        with self.assertRaises(JarvisError):
            self.state.complete(task)

    def test_probe_checks_modes_and_streams_utf8(self):
        fixture, _ = load_fixture(self.config)
        for backend in ("llama", "ollama"):
            runtime = make_runtime(self.config, backend)
            self.assertEqual(probe(self.config, runtime, fixture, backend)["status"], "pass")
            _, fast = self.server.requests[-4]
            if backend == "llama":
                self.assertFalse(fast["chat_template_kwargs"]["enable_thinking"])
            else:
                self.assertFalse(fast["think"])
                self.assertEqual(fast["options"]["num_ctx"], self.config.context)
            result = runtime.generate([message("user", "unicode example")], "fast", self.config.modes["fast"])
            self.assertEqual(result.text, "Prêt 🚗")

    def test_nonlocal_endpoint_rejected(self):
        for url in ("https://127.0.0.1:80", "http://example.com", "http://127.0.0.1/x"):
            with self.subTest(url=url), self.assertRaises(JarvisError):
                Llama(Endpoint(url, "test"), 1, 4096)

    def test_placement_reports_observed_counts(self):
        placement = read_placement("load_tensors: offloaded 32/33 layers to GPU\n"
                                   "load_tensors: CUDA0 model buffer size = 4600.00 MiB\n")
        self.assertEqual(placement["offloaded_layers"], 32)
        self.assertEqual(placement["total_layers"], 33)
        self.assertIn("CUDA0", placement["log_evidence"][1])
        self.assertIsNone(read_placement("no information")["offloaded_layers"])


if __name__ == "__main__":
    unittest.main()
