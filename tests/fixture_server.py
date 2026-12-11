"""Synthetic localhost endpoints. They do no model inference."""

import json
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread


def response_for(messages):
    prompt = messages[-1]["content"]
    # The objective record arrives in the note just before the last message.
    request = "\n".join(m["content"] for m in messages)
    cases = {
        "these four words": "blue copper maple north",
        "7 rows of 9": "71",
        "Maple Lab already received": "Cedar Lab",
        "Top left says": "Recording paused",
        "Export format approved": "Retention period",
        "priority ticket code": "COPPER-6",
        "exactly: Which campus?": "Which campus?",
        "exactly: campus recorded": "campus recorded",
        "11 plus 13": "24",
        "chat-only marker": "January 14",
        "slash and alias ORBIT": "January 14 / ORBIT" if "Pilot opening date: January 14" in request else "UNKNOWN",
        "alias did you use": "ORBIT" if {"role": "assistant", "content": "January 14 / ORBIT"} in messages else "UNKNOWN",
        "these two words": "server ready",
        "unicode example": "Prêt 🚗",
    }
    return next((reply for key, reply in cases.items() if key in prompt), "fixture answer")


@contextmanager
def fixture_server(respond=response_for):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            routes = {
                "/health": {"status": "ok"}, "/api/version": {"version": "fixture"},
                "/props": {"default_generation_settings": {"n_ctx": 4096}, "total_slots": 1,
                           "model_alias": "fixture", "chat_template": "synthetic"},
                "/slots": [{"is_processing": False, "n_ctx": 4096}],
                "/api/ps": {"models": [{"name": "qwen3.5:9b", "context_length": 4096, "digest": "synthetic"}]},
            }
            if self.path not in routes:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(json.dumps(routes[self.path]).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, body))
            if self.path not in {"/v1/chat/completions", "/api/chat"}:
                self.send_error(404)
                return
            llama = self.path == "/v1/chat/completions"
            thinking = body.get("chat_template_kwargs", {}).get("enable_thinking") if llama else body["think"]
            prompt = body["messages"][-1]["content"]
            if "delay headers" in prompt:
                self.server.delayed.set()
                self.server.release.wait(5)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if llama else "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(value):
                data = json.dumps(value, ensure_ascii=False)
                payload = f"data: {data}\r\n\r\n" if llama else f"{data}\n"
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()

            def delta(content=None, reasoning=None):
                parts = {"content": content} if content else {"reasoning_content" if llama else "thinking": reasoning}
                send({"choices": [{"delta": parts}]} if llama else {"message": parts, "done": False})

            try:
                if "numbers from 1 to 500" in prompt:
                    for index in range(1, 501):
                        delta(f"{index}\n")
                        time.sleep(0.03)
                    return
                if thinking:
                    delta(reasoning="private fixture trace")
                reply = respond(body["messages"])
                split = max(1, len(reply) // 2)
                delta(content=reply[:split])
                time.sleep(0.015)
                delta(content=reply[split:])
                if "break stream" in prompt:
                    return
                finish = "length" if "truncate stream" in prompt else "stop"
                tokens = 3250 if "priority ticket code" in prompt else 80
                if llama:
                    send({"choices": [{"delta": {}, "finish_reason": finish}]})
                    send({"choices": [], "usage": {"prompt_tokens": tokens, "completion_tokens": 10},
                          "timings": {"cache_n": 0, "prompt_n": tokens, "predicted_n": 10}})
                    self.wfile.write(b"data: [DONE]\r\n\r\n")
                else:
                    send({"done": True, "done_reason": finish, "prompt_eval_count": tokens, "eval_count": 10})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.server.disconnected.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests = []
        server.disconnected, server.delayed, server.release = Event(), Event(), Event()
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            worker.join()
