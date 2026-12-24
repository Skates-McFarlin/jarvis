import contextvars
import hashlib
import http.client
import io
import ipaddress
import json
import math
import queue
import select
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from .config import Config, Endpoint, JarvisError, Mode
from .context_budget import estimate_json_tokens, estimate_messages_tokens, output_room
from .errors import RuntimeFailureError, classify_runtime_failure, make_runtime_failure_error
from .request_dump import RequestDumper, build_record, dump_dir, dump_enabled
from .server_key import ServerKey


@dataclass(frozen=True)
class RuntimeRecoveryEvent:
    """Structured record of an automatic runtime failure recovery or fallback step."""

    failure_code: str
    action: str  # "fallback_profile" | "cpu_fallback" | "backend_restart" | "context_reduced" | "recovery_failed"
    previous_profile_id: str | None
    fallback_profile_id: str | None
    user_message: str
    detail: str
    recovered: bool = False
    attempt: int = 1

    def as_dict(self) -> dict:
        return {
            "failure_code": self.failure_code,
            "action": self.action,
            "previous_profile_id": self.previous_profile_id,
            "fallback_profile_id": self.fallback_profile_id,
            "user_message": self.user_message,
            "detail": self.detail,
            "recovered": self.recovered,
            "attempt": self.attempt,
        }


def _parts(content):
    return list(content) if isinstance(content, list) else [{"type": "text", "text": content}]


def merge_consecutive_user(messages):
    """Join back-to-back plain user messages into one, keeping their order.

    Jarvis sends the turn note, the request and untrusted data blocks as separate user messages. Some chat
    templates reject two user messages in a row, so they go to the server as one.
    """
    merged = []
    for msg in messages:
        prev = merged[-1] if merged else None
        if (prev is not None and msg.get("role") == "user" and set(msg) == {"role", "content"}
                and prev.get("role") == "user" and set(prev) == {"role", "content"}):
            a, b = prev["content"], msg["content"]
            if isinstance(a, str) and isinstance(b, str):
                content = f"{a}\n\n{b}"
            else:
                content = [*_parts(a), {"type": "text", "text": "\n\n"}, *_parts(b)]
            merged[-1] = {"role": "user", "content": content}
        else:
            merged.append(msg)
    return merged


def tool_fragment_size(fragment):
    """Bytes of the name and arguments in one streamed piece of a tool call.

    A server sends about one token per piece, so counting its JSON wrapper would refuse calls of a few KB.
    """
    function = fragment.get("function") if isinstance(fragment, dict) else None
    if not isinstance(function, dict):
        return len(json.dumps(fragment))
    return 1 + sum(len(value.encode("utf-8")) if isinstance(value, str) else len(json.dumps(value))
                   for value in function.values())


class InterruptibleReader(io.RawIOBase):
    """Poll between socket reads so cancellation works during Windows header reads."""

    def __init__(self, sock, stop):
        super().__init__()
        self.sock = sock
        self.stop = stop
        self.source = sock.makefile("rb", buffering=0)

    def readable(self):
        return True

    def readinto(self, buffer):
        while not self.stop.is_set():
            ready, _, _ = select.select([self.sock], [], [], 0.05)
            if ready and not self.stop.is_set():
                return self.source.readinto(buffer)
        raise ConnectionAbortedError("Model request canceled.")

    def close(self):
        self.source.close()
        super().close()


class ResponseSocket:
    def __init__(self, sock, stop):
        self.sock, self.stop = sock, stop

    def makefile(self, mode):
        return io.BufferedReader(InterruptibleReader(self.sock, self.stop))


@dataclass
class Result:
    text: str = ""
    first_token_ms: float | None = None
    first_text_ms: float | None = None
    elapsed_ms: float = 0
    chunks: int = 0
    reasoning_chunks: int = 0
    reasoning_text: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    canceled: bool = False
    cancel_close_ms: float | None = None
    tool_calls: list[dict] = field(default_factory=list)
    first_token_logprobs: list[dict] = field(default_factory=list)
    # The chat turn this reply was saved as, when the tool loop saved it.
    saved_turn: int | None = None

    @property
    def usable(self):
        return not self.canceled and self.finish_reason in {"stop", "eos"} and bool(self.text.strip())

    @property
    def empty(self):
        """The model ended its turn without writing, thinking or calling anything."""
        return (not self.canceled and self.finish_reason in {"stop", "eos"} and not self.text.strip()
                and not self.reasoning_chunks and not self.tool_calls)

    @property
    def cut_off(self):
        """The reply stopped at the output token limit after the user saw some of it."""
        return not self.canceled and self.finish_reason == "length" and bool(self.text.strip())


CUT_OFF_MARKER = "(cut off)"


def cut_off_text(text):
    """History text for a reply cut off at the length limit, so later turns know it is incomplete."""
    return f"{text.rstrip()}\n\n{CUT_OFF_MARKER}"


def sse(response):
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif line == "" and data:
            yield "\n".join(data)
            data.clear()


def read_json_response(response):
    if response.status != 200:
        detail = response.read(1024).decode("utf-8", errors="replace").strip()
        raise JarvisError(f"HTTP {response.status} {response.reason}. {detail}")
    return json.load(response)


# Monotonic time by which every model request of the current turn must finish, with the limit in seconds.
_TURN_DEADLINE: contextvars.ContextVar[tuple[float, float] | None] = contextvars.ContextVar(
    "jarvis_turn_deadline", default=None)
# What one request that writes many emails may use in total, however many rows its list has.
BATCH_SECONDS = 30 * 60
BATCH_TOKENS = 500_000  # Prompts and replies.
_BATCH: contextvars.ContextVar["BatchUse | None"] = contextvars.ContextVar("jarvis_batch", default=None)


@contextmanager
def turn_time_limit(seconds):
    """Bound the total model time of one turn: proposal, answer and retries share *seconds*.

    A nested limit never extends the one already running.
    """
    deadline = (time.perf_counter() + float(seconds), float(seconds))
    outer = _TURN_DEADLINE.get()
    token = _TURN_DEADLINE.set(outer if outer is not None and outer[0] <= deadline[0] else deadline)
    try:
        yield
    finally:
        _TURN_DEADLINE.reset(token)


# Seconds one model request may take, when the caller allows more than the configured time.
_REQUEST_SECONDS: contextvars.ContextVar[float | None] = contextvars.ContextVar("jarvis_request_seconds", default=None)


@contextmanager
def request_time_limit(seconds):
    """Allow each model request in this block up to *seconds*, for replies longer than a chat answer.

    It never shortens the configured time, and a turn limit still applies.
    """
    token = _REQUEST_SECONDS.set(float(seconds))
    try:
        yield
    finally:
        _REQUEST_SECONDS.reset(token)


@contextmanager
def pause_turn_limit():
    """Suspend the current limit while waiting for the user, and then continue with the time that was left.

    Model work belongs in here only under a limit of its own, as in batch_limit.
    """
    turn = _TURN_DEADLINE.get()
    if turn is None:
        yield  # There is no limit, or an outer pause already suspended it.
        return
    started = time.perf_counter()
    _TURN_DEADLINE.set(None)
    try:
        yield
    finally:
        _TURN_DEADLINE.set((turn[0] + time.perf_counter() - started, turn[1]))


@dataclass
class BatchUse:
    """The limits of one batch and the tokens it has used."""

    seconds: float
    tokens: int
    used: int = 0


@contextmanager
def batch_limit():
    """Replace the turn's limit with one time and token limit for a whole batch of model requests.

    A batch inside another shares its limits. Waiting for the user does not count.
    """
    if _BATCH.get() is not None:
        yield
        return
    batch = BatchUse(BATCH_SECONDS, BATCH_TOKENS)
    token = _BATCH.set(batch)
    try:
        with pause_turn_limit(), turn_time_limit(batch.seconds):
            yield
    finally:
        _BATCH.reset(token)


def batch_limit_reached():
    """Which limit of the current batch is used up, or None."""
    batch, deadline = _BATCH.get(), _TURN_DEADLINE.get()
    if batch is None:
        return None
    if batch.used >= batch.tokens:
        return f"{batch.tokens:,} token limit"
    if deadline is not None and time.perf_counter() >= deadline[0]:
        return f"{batch.seconds / 60:g} minute time limit"
    return None


def count_batch_tokens(usage):
    """Add the tokens of one finished request, as llama.cpp or Ollama reports them, to the current batch."""
    batch = _BATCH.get()
    if batch is not None:
        batch.used += sum(usage.get(key) or 0 for key in (
            "prompt_tokens", "completion_tokens", "prompt_eval_count", "eval_count"))


def loopback_address(url: str) -> tuple[str, int]:
    """Return the host and port of a plain HTTP loopback URL, with localhost as 127.0.0.1. Refuse any other URL.

    Windows may resolve localhost to ::1 first, so the server and its clients must use the same address.
    """
    try:
        parsed = urlsplit(url)
        host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        port = parsed.port or 80
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    if (not local or parsed.scheme != "http" or parsed.username is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise JarvisError("Set a plain HTTP loopback endpoint in TOML, for example http://127.0.0.1:8080.")
    return host, port


def unidentified_server(host: str, port: int) -> str:
    return (f"The program on {host}:{port} did not identify itself as a model server Jarvis can use, so nothing "
            "was sent to it. Close it, or change the port under [llama] in jarvis.toml.")


def fit_config(config: Config, runtime) -> Config:
    """config, lowered to the context the model server runs now. Recovery may have reloaded it with less."""
    context = getattr(runtime, "context", None)
    if not isinstance(context, int) or context >= config.context:
        return config
    return config.with_context(context)


def needs_shorter_prompt(exc) -> bool:
    """The model was reloaded with a context this request does not fit. Build it again with fit_config."""
    return isinstance(exc, RuntimeFailureError) and exc.recovered


class Runtime:
    def __init__(self, endpoint: Endpoint, timeout: float, context: int, *, on_recover=None, max_recovery_attempts: int = 1):
        self.host, self.port = loopback_address(endpoint.url)
        self.endpoint = endpoint
        # Asked before each request, because every launch of the server has a new key.
        self.api_key = lambda: None
        self.timeout = timeout
        self.context = context
        self.on_recover = on_recover
        self.max_recovery_attempts = max(0, int(max_recovery_attempts))
        self.last_recovery: RuntimeRecoveryEvent | None = None
        self.active_model_profile = None
        self.request_dump: RequestDumper | None = None
        self.parallel: int | None = None

    def output_limit(self, messages, mode_name, mode, tools=None):
        """Thinking replies may use the context the prompt leaves free, up to the profile's own limit.

        mode.max_tokens, at most a quarter of the context, is the reserve every prompt is fitted to, so it
        is always available. Reasoning often needs more, so a thinking request asks for what the prompt
        leaves, less a margin for token-estimate error.
        """
        profile = self.active_model_profile
        if mode_name != "thinking" or profile is None:
            return mode.max_tokens
        ceiling = int(getattr(profile.sampling, "thinking_max_tokens", 0) or 0)
        if ceiling <= mode.max_tokens:
            return mode.max_tokens
        used = estimate_messages_tokens(messages) + (estimate_json_tokens(tools) if tools else 0)
        room = output_room(self.context, used)
        return max(mode.max_tokens, min(ceiling, room))

    def auth_headers(self):
        key = self.api_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def confirm_server(self):
        """Raise if the program on the port is not a model server. Called before a prompt is sent to it."""

    def invalidate_server_confirmation(self):
        """Drop any cached server identity confirmation after a key change or connection/runtime error."""

    def get(self, path):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=min(4, self.timeout))
        try:
            connection.request("GET", path, headers=self.auth_headers())
            with connection.getresponse() as response:
                return read_json_response(response)
        except (OSError, http.client.HTTPException, ValueError, JarvisError) as exc:
            self.invalidate_server_confirmation()
            detail = f"Cannot read {self.endpoint.url}{path}. Is the local model server running? {exc}"
            failure_code = classify_runtime_failure(exc) or "backend_crash"
            raise make_runtime_failure_error(failure_code, detail=detail) from exc
        finally:
            connection.close()

    def generate(self, messages, mode_name: str, mode: Mode, on_text=None, cancel_after_first=False,
                 *, tools=None, envelope=None, cancel=None, private_image=False, parallel_tool_calls=False):
        """Return one reply. A failed server is recovered, and an empty reply is asked for again, at most once each.

        Recovery may reload the model with a smaller context. If the request no longer fits, the error says so
        (see needs_shorter_prompt) and the caller builds it again.
        """
        attempt, context = 0, self.context
        shown = retried_empty = False

        def show(chunk):
            nonlocal shown
            shown = True
            on_text(chunk)

        while True:
            try:
                result = self._generate_once(
                    messages,
                    mode_name,
                    mode,
                    on_text=show if on_text is not None else None,
                    cancel_after_first=cancel_after_first,
                    tools=tools,
                    envelope=envelope,
                    cancel=cancel,
                    private_image=private_image,
                    parallel_tool_calls=parallel_tool_calls,
                )
                # Some models now and then end their turn before writing anything. Another sample has an answer.
                # With no randomness it would be empty again.
                if (not retried_empty and result.empty and mode.temperature > 0 and mode.seed is None
                        and not (cancel is not None and cancel.is_set())):
                    retried_empty = True
                    continue
                return result
            except RuntimeFailureError as err:
                self.invalidate_server_confirmation()
                if (
                    self.on_recover is None
                    or err.code == "context_overflow"  # A restart cannot make the prompt fit.
                    or shown  # A second reply would follow the part the user already has.
                    or attempt >= self.max_recovery_attempts
                    or (cancel is not None and cancel.is_set())
                ):
                    raise
                attempt += 1
                recovered = False
                try:
                    recovered = bool(self.on_recover(err.code, err, attempt))
                except Exception:
                    recovered = False
                self.last_recovery = RuntimeRecoveryEvent(
                    failure_code=err.code,
                    action="backend_restart" if recovered else "recovery_failed",
                    previous_profile_id=None,
                    fallback_profile_id=None,
                    user_message=err.user_message,
                    detail=err.detail,
                    recovered=recovered,
                    attempt=attempt,
                )
                if not recovered:
                    raise
                if self.context < context:
                    needed = (estimate_messages_tokens(merge_consecutive_user(messages)) + mode.max_tokens
                              + (estimate_json_tokens(tools) if tools else 0))
                    if needed > self.context:
                        err.recovered = True
                        raise

    def choose(self, prompt, letters, *, cancel=None):
        """Probability of each of *letters* as the whole reply to *prompt*, or None if the backend cannot say."""
        return None

    def _generate_once(self, messages, mode_name: str, mode: Mode, on_text=None, cancel_after_first=False,
                       *, tools=None, envelope=None, cancel=None, private_image=False, parallel_tool_calls=False):
        merged = merge_consecutive_user(messages)
        path, body = self.request(merged, mode_name, mode)
        output_limit = mode.max_tokens if envelope is not None else self.output_limit(merged, mode_name, mode, tools)
        if output_limit != mode.max_tokens:
            if path == "/v1/chat/completions":
                body["max_tokens"] = output_limit
            else:
                body["options"]["num_predict"] = output_limit
        if private_image:
            if path != "/v1/chat/completions":
                raise JarvisError("Screenshot inference requires local llama.cpp.")
            body["cache_prompt"] = False
        if tools is not None:
            if path != "/v1/chat/completions":
                raise JarvisError("Use envelope tool mode with Ollama.")
            body["tools"] = tools
            body["tool_choice"] = "auto"
            body["parallel_tool_calls"] = bool(parallel_tool_calls)
        if envelope is not None:
            if path == "/v1/chat/completions":
                body["response_format"] = {"type": "json_schema", "schema": envelope}
            else:
                body["format"] = envelope
        if self.request_dump is None:
            return self._exchange(path, body, on_text, cancel_after_first, tools, envelope, cancel, private_image)
        result = error = None
        try:
            result = self._exchange(path, body, on_text, cancel_after_first, tools, envelope, cancel, private_image)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._dump_request(path, body, mode_name, tools, envelope, result, error)

    def _dump_request(self, path, body, mode_name, tools, envelope, result, error):
        try:
            self.request_dump.write(build_record(
                endpoint_path=path, body=body, mode_name=mode_name, tools=tools, envelope=envelope,
                result=result, error=error, backend=type(self).__name__.lower(),
            ))
        except Exception:
            # A failed diagnostic write must never fail the model request.
            pass

    def _exchange(self, path, body, on_text, cancel_after_first, tools, envelope, cancel, private_image):
        events = queue.Queue()
        stop = threading.Event()
        allowed = max(self.timeout, _REQUEST_SECONDS.get() or 0)
        connection = http.client.HTTPConnection(self.host, self.port, timeout=min(4, self.timeout))
        connection.response_class = lambda sock, *args, **kwargs: http.client.HTTPResponse(
            ResponseSocket(sock, stop), *args, **kwargs,
        )

        def fetch():
            try:
                self.confirm_server()
                if stop.is_set():
                    return
                connection.connect()
                if stop.is_set():
                    return
                connection.sock.settimeout(allowed)
                connection.request("POST", path, json.dumps(body),
                                   {"Content-Type": "application/json", **self.auth_headers()})
                with connection.getresponse() as response:
                    if response.status != 200:
                        read_json_response(response)
                    for kind, data in self.events(response):
                        if stop.is_set():
                            return
                        events.put((time.perf_counter(), kind, data))
            except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError, JarvisError) as exc:
                self.invalidate_server_confirmation()
                if not stop.is_set():
                    error = JarvisError("The local server did not complete image inference.") if private_image else exc
                    events.put((time.perf_counter(), "error", error))
            finally:
                connection.close()
                events.put((time.perf_counter(), "closed", None))

        started = time.perf_counter()
        worker = threading.Thread(target=fetch, name="jarvis-http", daemon=True)
        worker.start()
        result = Result()
        chunks = []
        reasoning_chunks = []
        proposal_size = 0
        deadline = started + allowed
        expired = f"Model request exceeded the {allowed:g}s deadline."
        turn = _TURN_DEADLINE.get()
        if turn is not None and turn[0] < deadline:
            deadline = turn[0]
            expired = f"The turn exceeded its {turn[1]:g}s deadline."
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise KeyboardInterrupt
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise JarvisError(expired)
                try:
                    received, kind, data = events.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue
                elapsed = round((received - started) * 1000, 2)
                if kind == "error":
                    detail = f"Request to {self.endpoint.url} failed. Check the local server. {data}"
                    failure_code = classify_runtime_failure(data)
                    if failure_code is not None:
                        raise make_runtime_failure_error(failure_code, detail=detail) from data
                    raise JarvisError(detail) from data
                if kind == "closed":
                    self.invalidate_server_confirmation()
                    raise make_runtime_failure_error(
                        "backend_crash",
                        detail="Model stream ended before its terminal event.",
                        user_message="Model stream ended before its terminal event. The local inference backend stopped unexpectedly.",
                    )
                if kind == "done":
                    if result.finish_reason is None:
                        raise JarvisError("Model stream ended without a finish reason.")
                    result.elapsed_ms = elapsed
                    count_batch_tokens(result.usage)
                    break
                if kind == "finish":
                    if result.finish_reason is not None:
                        raise JarvisError("Model stream returned duplicate finish events.")
                    result.finish_reason = data
                elif kind == "tool":
                    if tools is None or result.finish_reason is not None:
                        raise JarvisError("Model stream returned an unexpected tool fragment.")
                    proposal_size += tool_fragment_size(data)
                    if proposal_size > 65536:
                        raise JarvisError("Model tool proposal exceeded the byte limit.")
                    result.tool_calls.append(data)
                    if cancel_after_first:
                        raise KeyboardInterrupt
                elif kind == "usage":
                    result.usage.update(data)
                elif kind == "logprobs":
                    if data and not result.first_token_logprobs:
                        result.first_token_logprobs = data[0].get("top_logprobs") or []
                elif kind in {"text", "reasoning"} and data:
                    if not isinstance(data, str):
                        raise JarvisError("Model stream returned a non-text content fragment.")
                    if result.first_token_ms is None:
                        result.first_token_ms = elapsed
                    if kind == "text":
                        if tools is not None or envelope is not None:
                            proposal_size += len(data.encode("utf-8"))
                            if proposal_size > 65536:
                                raise JarvisError("Model tool proposal exceeded the byte limit.")
                        if result.first_text_ms is None:
                            result.first_text_ms = elapsed
                        result.chunks += 1
                        chunks.append(data)
                        if on_text is not None:
                            on_text(data)
                    else:
                        result.reasoning_chunks += 1
                        reasoning_chunks.append(data)
                    if cancel_after_first:
                        raise KeyboardInterrupt
        except KeyboardInterrupt:
            result.canceled = True
            result.elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        finally:
            closing = time.perf_counter()
            stop.set()
            worker.join(timeout=0.25)
            if result.canceled and not worker.is_alive():
                result.cancel_close_ms = round((time.perf_counter() - closing) * 1000, 2)
        result.text = "".join(chunks)
        result.reasoning_text = "".join(reasoning_chunks)
        return result


class Llama(Runtime):
    def __init__(self, endpoint: Endpoint, timeout: float, context: int, *, on_recover=None, max_recovery_attempts: int = 1):
        super().__init__(endpoint, timeout, context, on_recover=on_recover, max_recovery_attempts=max_recovery_attempts)
        self.parallel: int = 1
        self._confirmed_server_key: tuple[str, int, str | None] | None = None
        self._confirm_lock = threading.Lock()

    def invalidate_server_confirmation(self):
        with self._confirm_lock:
            self._confirmed_server_key = None

    def confirm_server(self):
        if self.endpoint.allow_unidentified_server:
            return
        server_key = self.api_key()
        cache_key = (self.host, self.port, server_key)
        with self._confirm_lock:
            if self._confirmed_server_key == cache_key:
                return
        headers = {"Authorization": f"Bearer {server_key}"} if server_key else {}
        connection = http.client.HTTPConnection(self.host, self.port, timeout=min(4, self.timeout))
        try:
            connection.request("GET", "/props", headers=headers)
            with connection.getresponse() as response:
                if response.status == 503:
                    read_json_response(response)  # Still loading: report that.
                try:
                    props = read_json_response(response)
                except (ValueError, JarvisError):
                    props = None
        except BaseException:
            self.invalidate_server_confirmation()
            raise
        finally:
            connection.close()
        if not isinstance(props, dict) or not isinstance(props.get("model_alias"), str) or not props["model_alias"]:
            self.invalidate_server_confirmation()
            raise JarvisError(unidentified_server(self.host, self.port))
        slots = props.get("total_slots")
        if isinstance(slots, int) and slots > 0:
            self.parallel = slots
        with self._confirm_lock:
            self._confirmed_server_key = cache_key

    def health(self):
        return self.get("/health")

    def diagnostics(self):
        props = self.get("/props")
        template = props.get("chat_template")
        return {
            "model": props.get("model_alias") or props.get("model_path"),
            "context_per_slot": props.get("default_generation_settings", {}).get("n_ctx"),
            "slots": props.get("total_slots"),
            "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None,
            "modalities": props.get("modalities"),
            "build": props.get("build_info"),
        }

    def request(self, messages, mode_name, mode):
        profile = getattr(self, "active_model_profile", None)
        body = {
            "model": self.endpoint.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "max_tokens": mode.max_tokens,
            "temperature": mode.temperature,
            "top_p": mode.top_p,
            "top_k": mode.top_k,
            **({"seed": mode.seed} if mode.seed is not None else {}),
        }
        if profile is not None:
            tuning = getattr(profile, "tuning", None)
            thinking_allowed = bool(getattr(tuning, "thinking_enabled", True)) if tuning is not None else True
            thinking_on = bool(profile.capabilities.thinking_mode and thinking_allowed and mode_name == "thinking")
            kwarg_name = profile.sampling.enable_thinking_kwarg
            if kwarg_name:
                body["chat_template_kwargs"] = {kwarg_name: thinking_on}
            if profile.capabilities.thinking_mode and profile.sampling.reasoning_format:
                body["reasoning_format"] = profile.sampling.reasoning_format
        else:
            body["chat_template_kwargs"] = {"enable_thinking": mode_name == "thinking"}
            body["reasoning_format"] = "deepseek"
        return "/v1/chat/completions", body

    def choose(self, prompt, letters, *, cancel=None):
        """Read the probabilities of the first token. No recovery is tried: the caller can do without an answer.

        Constrains sampling with a GBNF grammar so the sampled token is always a valid option letter. Leaves
        post_sampling_probs unset because temperature=0 greedy sampling collapses post-sampling probabilities to
        1.0/0.0; callers explicitly renormalize the pre-grammar top_logprobs over *letters*.
        """
        mode = Mode(max_tokens=1, temperature=0, top_p=1, top_k=0)
        path, body = self.request([{"role": "user", "content": prompt}], "fast", mode)
        grammar = "root ::= " + " | ".join(f'"{letter}"' for letter in letters)
        body |= {"logprobs": True, "top_logprobs": 20, "grammar": grammar}
        result = self._exchange(path, body, None, False, None, None, cancel, False)
        if result.canceled or not result.first_token_logprobs:
            return None
        shares = {}
        for token in result.first_token_logprobs:
            if (letter := str(token.get("token", "")).strip()) and len(letter) == 1 and letter in letters:
                if token.get("logprob") is not None:
                    prob = math.exp(token["logprob"])
                elif token.get("prob") is not None:
                    prob = float(token["prob"])
                else:
                    continue
                shares[letter] = shares.get(letter, 0.0) + prob
        return shares

    def events(self, response):
        for event in sse(response):
            if event == "[DONE]":
                yield "done", None
                return
            frame = json.loads(event)
            if frame.get("error"):
                raise JarvisError(str(frame["error"]))
            for choice in frame.get("choices", []):
                delta = choice.get("delta", {})
                yield "reasoning", delta.get("reasoning_content")
                if choice.get("logprobs"):
                    yield "logprobs", choice["logprobs"].get("content")
                yield "text", delta.get("content")
                if "tool_calls" in delta:
                    if not isinstance(delta["tool_calls"], list) or choice.get("index", 0) != 0:
                        raise JarvisError("Malformed streamed tool calls.")
                    for call in delta["tool_calls"]:
                        yield "tool", call
                if choice.get("finish_reason"):
                    yield "finish", choice["finish_reason"]
            if frame.get("usage"):
                yield "usage", frame["usage"]
            if frame.get("timings"):
                yield "usage", {"llama_timings": frame["timings"]}


class Ollama(Runtime):
    def health(self):
        return self.get("/api/version")

    def diagnostics(self):
        model = self.endpoint.model
        running = self.get("/api/ps").get("models", [])
        observed = next((row for row in running if model in (row.get("name"), row.get("model"))), {})
        return {"model": model, "context_per_slot": observed.get("context_length"),
                "digest": observed.get("digest"), "size_bytes": observed.get("size"),
                "size_vram_bytes": observed.get("size_vram"),
                "quant": observed.get("details", {}).get("quantization_level")}

    def request(self, messages, mode_name, mode):
        return "/api/chat", {
            "model": self.endpoint.model, "messages": messages, "stream": True,
            "think": mode_name == "thinking", "keep_alive": self.endpoint.keep_alive,
            "options": {"num_ctx": self.context, "num_predict": mode.max_tokens,
                        "temperature": mode.temperature, "top_p": mode.top_p, "top_k": mode.top_k,
                        **({"seed": mode.seed} if mode.seed is not None else {})},
        }

    def events(self, response):
        for raw in response:
            if not raw.strip():
                continue
            frame = json.loads(raw)
            if frame.get("error"):
                raise JarvisError(str(frame["error"]))
            message = frame.get("message", {})
            yield "reasoning", message.get("thinking")
            yield "text", message.get("content")
            if frame.get("done"):
                yield "finish", frame.get("done_reason")
                yield "usage", {key: frame[key] for key in (
                    "prompt_eval_count", "eval_count", "total_duration", "load_duration",
                    "prompt_eval_duration", "eval_duration",
                ) if key in frame}
                yield "done", None
                return


def make_runtime(config: Config, backend: str):
    adapter = {"llama": Llama, "ollama": Ollama}[backend]
    runtime = adapter(config.endpoints[backend], config.timeout_seconds, config.context)
    if backend == "llama":
        runtime.api_key = ServerKey(config.state_dir, runtime.port).read
    if dump_enabled(config):
        runtime.request_dump = RequestDumper(dump_dir(config))
    return runtime
