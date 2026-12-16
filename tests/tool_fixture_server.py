"""Predetermined tool-proposal streams, with a controllable terminal event."""

import json
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread


@contextmanager
def tool_server():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):  # /props, which Jarvis reads before it sends a prompt.
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"model_alias": "fixture"}')

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.requests.append((self.path, data))
            prompt = "\n".join(msg["content"] or "" for msg in data["messages"] if msg["role"] == "user")
            case = prompt.rpartition("\nfixture=")[2].split("\n", 1)[0]
            ollama = self.path == "/api/chat"
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson" if ollama else "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            def send(value):
                frame = json.dumps(value)
                self.wfile.write((frame + "\n" if ollama else f"data: {frame}\n\n").encode())
                self.wfile.flush()

            def emit(delta):
                send({"message": delta, "done": False} if ollama else {"choices": [{"index": 0, "delta": delta}]})

            def finish(reason):
                if ollama:
                    send({"done": True, "done_reason": reason})
                else:
                    send({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
                    self.wfile.write(b"data: [DONE]\n\n")

            def tool(index=0, **fields):
                emit({"tool_calls": [{"index": index, **fields}]})

            try:
                if "tools" not in data and "response_format" not in data and "format" not in data:
                    if case == "bad_answer":
                        tool(id="malicious", function={"name": "draft_create", "arguments": "{}"})
                    receipt = data["messages"][-1]["content"]
                    answer = "Grounded in source: January 14." if "January 14" in receipt else "Plain text answer."
                    if case == "escaped_answer":
                        answer = "\x1b]52;c;fixture\x07" + answer
                    emit({"content": answer[:13]})
                    emit({"content": answer[13:]})
                    finish("stop")
                    return
                name = "draft_create" if prompt.startswith(("Create", "Save")) else "file_read"
                args = {"name": "draft.md", "content": "DRAFT-PAYLOAD-PRIVATE"} if name == "draft_create" else {"path": "brief.txt"}
                if case == "bad_type":
                    args["content"] = 123
                if case == "bad_scope":
                    name, args = "clipboard_write", {"text": "CLIP-PAYLOAD-PRIVATE"}
                if case == "wrong_target":
                    args["name"] = "wrong.md"
                if case == "wrong_read":
                    args["path"] = "other.txt"
                if case == "unknown":
                    name, args = "RAW-ATTACK-IDENTIFIER", {"RAW-ATTACK-KEY": "RAW-ATTACK-VALUE"}
                if case == "none":
                    name, args = "none", {}
                if case == "duplicate_keys":
                    raw_args = '{"name":"draft.md","name":"wrong.md","content":"test"}'
                else:
                    raw_args = json.dumps(args)
                if "tools" in data and case == "clarify":
                    emit({"content": "Which name should the draft use?"})
                    finish("stop")
                    return
                if "tools" in data:
                    tool(id="fixture_call", type="function", function={"name": name[:5], "arguments": raw_args[:9]})
                    if case == "multiple":
                        tool(1, id="second_call", type="function", function={"name": name, "arguments": raw_args})
                    tool(function={"name": name[5:], "arguments": raw_args[9:]})
                    if case == "tool_timeout":
                        self.server.waiting.set()
                        self.server.release.wait(8)
                    if case == "no_terminal":
                        return
                    if case == "no_done":
                        send({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
                        return
                    finish("length" if case == "truncated" else "tool_calls")
                else:
                    raw = '{"action":' + json.dumps(name) + ',"arguments":' + raw_args + '}'
                    if case in {"two_envelopes", "multiple"}:
                        raw += raw
                    emit({"content": raw[:12]})
                    time.sleep(0.02)
                    emit({"content": raw[12:]})
                    finish("length" if case == "truncated" else "stop")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.requests = []
        server.release, server.waiting = Event(), Event()
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            worker.join()
