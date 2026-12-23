"""Regression tests for thinking budget, empty-completion handling, and context meter usage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time
import unittest

from jarvis.config import Endpoint, Mode
from jarvis.desktop_turn import DesktopTurn
from jarvis.model_registry import MODEL_ID_MINICPM_15B_MOE, MODEL_ID_QWEN4_35B_MOE, build_default_model_profiles
from jarvis.hardware_probe import simulate_hardware
from jarvis.runtime import Llama, Result
from jarvis.runtime_events import RunCompletedEvent, RunErrorEvent


class _FakeTurns:
    def __init__(self, reply: Result) -> None:
        self._reply = reply
        self.config = None
        self.governor = None
        self.state = None

    def ask(self, task_id, prompt, mode="fast", **kwargs):
        return self._reply


class TestThinkingAndContextFixes(unittest.TestCase):
    def _default_profile(self):
        hw = simulate_hardware(vram_total_mib=8192, ram_total_mib=16384, ram_available_mib=12288, backend="cuda")
        profiles = {p.id: p for p in build_default_model_profiles(hw)}
        return profiles[MODEL_ID_MINICPM_15B_MOE]

    def test_default_model_thinking_budget_and_reasoning_format_cli(self) -> None:
        prof = self._default_profile()
        self.assertGreaterEqual(prof.sampling.thinking_max_tokens, 4096)
        self.assertFalse(prof.tuning.thinking_enabled)
        cmd = prof.llama_server_args(Path("llama-server.exe"))
        self.assertIn("--reasoning-format", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning-format") + 1], "deepseek")

    def test_fast_mode_never_enables_thinking_even_if_tuning_flag_set(self) -> None:
        prof = self._default_profile()
        prof_with_thinking = replace(prof, tuning=replace(prof.tuning, thinking_enabled=True))
        rt = Llama(Endpoint(url="http://127.0.0.1:8080", model=prof.id), timeout=90, context=24576)
        rt.active_model_profile = prof_with_thinking

        _, fast_body = rt.request(
            [{"role": "user", "content": "hi"}],
            "fast",
            Mode(max_tokens=512, temperature=0.7, top_p=0.8, top_k=20),
        )
        _, think_body = rt.request(
            [{"role": "user", "content": "hi"}],
            "thinking",
            Mode(max_tokens=4096, temperature=1.0, top_p=0.95, top_k=20),
        )
        self.assertFalse(fast_body["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(think_body["chat_template_kwargs"]["enable_thinking"])

    def test_thinking_disabled_always_sends_enable_thinking_false(self) -> None:
        hw = simulate_hardware(vram_total_mib=8192, ram_total_mib=32768, ram_available_mib=20480, backend="cuda")
        qwen4 = {p.id: p for p in build_default_model_profiles(hw)}[MODEL_ID_QWEN4_35B_MOE]
        self.assertTrue(qwen4.tuning.thinking_enabled)
        rt = Llama(Endpoint(url="http://127.0.0.1:8080", model=qwen4.id), timeout=90, context=32768)
        rt.active_model_profile = qwen4
        _, deep_on = rt.request(
            [{"role": "user", "content": "hi"}],
            "thinking",
            Mode(max_tokens=4096, temperature=1.0, top_p=0.95, top_k=20),
        )
        self.assertEqual(deep_on["chat_template_kwargs"], {"enable_thinking": True})

        # Toggling thinking off suppresses enable_thinking even on Deep/thinking requests.
        rt.active_model_profile = replace(qwen4, tuning=replace(qwen4.tuning, thinking_enabled=False))
        for mode_name in ("fast", "thinking"):
            _, body = rt.request(
                [{"role": "user", "content": "hi"}],
                mode_name,
                Mode(max_tokens=512, temperature=0.7, top_p=0.9, top_k=40),
            )
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_desktop_turn_emits_error_when_thinking_exhausts_budget(self) -> None:
        events = []
        reply = Result(text="", reasoning_chunks=250, finish_reason="length", usage={"prompt_tokens": 200, "completion_tokens": 1024, "total_tokens": 1224})
        turn = DesktopTurn(_FakeTurns(reply), 1, "Design a 6-week curriculum", mode="thinking", on_event=events.append)
        turn.thread.join(timeout=5.0)
        self.assertTrue(turn.done)
        errors = [e for e in events if isinstance(e, RunErrorEvent)]
        completed = [e for e in events if isinstance(e, RunCompletedEvent)]
        self.assertEqual(len(completed), 0)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].code, "empty_model_response")
        self.assertIn("thinking", errors[0].user_message.lower())

    def test_app_state_and_chat_vm_keep_actual_usage_tokens(self) -> None:
        from PySide6.QtWidgets import QApplication
        from jarvis.qml_bridge.app_state import AppState
        from jarvis.qml_bridge.chat_vm import ChatVM

        app = QApplication.instance() or QApplication([])
        _ = app
        app_state = AppState()
        app_state._context_max_tokens = 24576
        chat_vm = ChatVM(context=None, app_state=app_state)
        chat_vm._transcript_model.start_streaming_assistant("t1", initial_status="Thinking")

        reply = Result(
            text="Here is your 6-week curriculum.",
            finish_reason="stop",
            usage={"prompt_tokens": 1450, "completion_tokens": 620, "total_tokens": 2070},
        )
        ev = RunCompletedEvent(turn_id="t1", run_id="r1", sequence=1, status="completed", text=reply.text, result=reply)
        app_state._on_run_completed(ev)
        chat_vm._on_run_completed(ev)

        self.assertEqual(app_state.contextUsedTokens, 2070)
        self.assertGreater(app_state.contextUsageRatio, 0.08)

    def test_cut_off_reply_completes_and_chat_vm_marks_it(self) -> None:
        from PySide6.QtWidgets import QApplication
        from jarvis.qml_bridge.app_state import AppState
        from jarvis.qml_bridge.chat_vm import CUT_OFF_STATUS, ChatVM

        events = []
        reply = Result(text="Week 1: basics. Week 2:", finish_reason="length")
        turn = DesktopTurn(_FakeTurns(reply), 1, "Design a 6-week curriculum", on_event=events.append)
        turn.thread.join(timeout=5.0)
        completed = [e for e in events if isinstance(e, RunCompletedEvent)]
        self.assertEqual(len(completed), 1)
        self.assertEqual([e for e in events if isinstance(e, RunErrorEvent)], [])

        app = QApplication.instance() or QApplication([])
        _ = app
        chat_vm = ChatVM(context=None, app_state=AppState())
        for turn_id, event_reply in (("cut", reply), ("whole", replace(reply, finish_reason="stop"))):
            chat_vm._transcript_model.start_streaming_assistant(turn_id, initial_status="Thinking")
            chat_vm._on_run_completed(replace(completed[0], turn_id=turn_id, result=event_reply))
        self.assertEqual(chat_vm._transcript_model.message_at(0).status, CUT_OFF_STATUS)
        self.assertEqual(chat_vm._transcript_model.message_at(1).status, "")
        self.assertIn('"' + CUT_OFF_STATUS + '"', (Path(__file__).resolve().parents[1] / "jarvis/qml/views/ChatStream.qml").read_text(encoding="utf-8"))

if __name__ == "__main__":
    unittest.main()
