"""Keep a desktop turn's streaming state and cancellation independent of Tk."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from .config import JarvisError
from .runtime import cut_off_text
from .run_store import ApprovalPending
from .runtime_events import EventEmitter
from .state import _UNSET
from .steering import Redirected, with_steering
from .tool_flow import Receipt
from .tool_schema import ToolError


@dataclass(frozen=True)
class SourceLink:
    label: str
    target: str | Path
    location: str = ""


def web_links(rows):
    links = []
    for row in rows:
        try:
            url = urlsplit(row["url"])
        except ValueError:
            continue
        if url.scheme in {"http", "https"} and url.hostname and not (url.username or url.password):
            links.append(SourceLink(f"{row['id']}  {row['title'] or url.hostname}", row["url"]))
    return links


def local_links(roots, evidence):
    """Link evidence to files. *roots* maps path labels to folders, with "" for a single folder."""
    links = []
    for key, item in evidence.items():
        label, _, inner = ("", "", item["path"]) if "" in roots else item["path"].partition("/")
        if label not in roots:
            continue
        folder = Path(roots[label]).resolve()
        path = (folder / inner).resolve()
        if path.is_relative_to(folder):
            location = item.get("location") or "lines " + "–".join(map(str, item["lines"]))
            links.append(SourceLink(f"{key}  {item['path']} · {location}", path, location))
    return links


def serialize_links(links):
    return [{"label": link.label, "target": str(link.target), "location": link.location,
             "local": isinstance(link.target, Path)} for link in links]


class DesktopTurn:
    def __init__(self, turns, task_id, prompt, *, online=None, evidence_query=None,
                 mode="fast", tool_mode=None, on_event=None, turn_id=None, run_id=None,
                 emitter=None, parent_turn_id=_UNSET, confirm=None, attachments=(),
                 run=None, cancel=None):
        self.cancel = cancel if cancel is not None else Event()
        self.changed = Lock()
        self.phase = "Preparing"
        self.chunks = []
        self.result = None
        self.error = None
        # The request a headless run is waiting on. It has neither a result nor an error yet.
        self.pending = None
        # True when the user refused the action, so there is nothing to resume.
        self.denied = False
        self.done = False
        self.links = []
        self.prompt = prompt
        self.started = perf_counter()
        self.first_text_ms = None
        self.task_id = task_id
        self.mode = mode
        self.tool_mode = tool_mode
        self.parent_turn_id = parent_turn_id
        self.confirm = confirm
        self.attachments = tuple(attachments)
        self.run = run
        if emitter is not None:
            self._emitter = emitter
            self.turn_id = emitter.turn_id
            self.run_id = emitter.run_id
        elif on_event is not None:
            self._emitter = EventEmitter(on_event, turn_id=turn_id, run_id=run_id)
            self.turn_id = self._emitter.turn_id
            self.run_id = self._emitter.run_id
        else:
            self._emitter = None
            self.turn_id = turn_id or uuid4().hex
            self.run_id = run_id or uuid4().hex
        self.thread = Thread(target=self._run, args=(turns, online, evidence_query),
                             name="jarvis-desktop-turn", daemon=True)
        self.thread.start()

    @property
    def full_prompt(self):
        """The request with everything the user added while it ran."""
        return with_steering(self.prompt, self.run.steered) if self.run is not None else self.prompt

    def _chunk(self, value):
        with self.changed:
            if not self.cancel.is_set():
                if self.first_text_ms is None:
                    self.first_text_ms = (perf_counter() - self.started) * 1000
                self.chunks.append(value)
                if self._emitter is not None:
                    self._emitter.token_delta(value)

    def _status(self, phase):
        with self.changed:
            self.phase = phase
        if self._emitter is not None:
            self._emitter.phase_changed(phase)

    def _evidence(self, roots, matches):
        if not matches:
            raise JarvisError("No indexed passages match. Check Knowledge sync or try a distinctive term from the document.")
        added = local_links(roots, matches)
        self.links.extend(added)
        if self._emitter is not None and added:
            self._emitter.evidence_ready(tuple(added))

    def _run(self, turns, online, evidence_query):
        if self._emitter is not None:
            self._emitter.run_started(kind="turn", task_id=self.task_id, prompt=self.prompt)
            self._emitter.phase_changed(self.phase)

        def on_budget(plan) -> None:
            if self._emitter is None or plan is None:
                return
            gov = getattr(turns, "governor", None)
            profile = getattr(gov, "active_profile", None) if gov is not None else None
            model = getattr(turns, "active_model_profile", None)
            if model is not None:  # The governor's preset does not describe the model the switcher loaded.
                profile = SimpleNamespace(id=model.id, kv_cache_k=model.tuning.kv_cache_k,
                                          kv_cache_v=model.tuning.kv_cache_v,
                                          effective_flash_attn=model.tuning.flash_attn)
            hw = getattr(getattr(turns, "config", None), "hardware", {}) or {}
            kv_k = getattr(profile, "kv_cache_k", None) or str(hw.get("kv_cache_k", "f16"))
            kv_v = getattr(profile, "kv_cache_v", None) or str(hw.get("kv_cache_v", "f16"))
            kv_type = getattr(profile, "kv_cache_type", None) or (kv_k if kv_k == kv_v else f"{kv_k}/{kv_v}")
            fa = getattr(profile, "effective_flash_attn", None) or str(hw.get("flash_attn", "auto"))
            prof_id = getattr(profile, "id", None) or str(hw.get("active_profile", ""))
            self._emitter.context_budget(
                context_limit_tokens=int(getattr(plan, "context_limit", 4096)),
                kv_cache_type=str(kv_type),
                kv_cache_k=str(kv_k),
                kv_cache_v=str(kv_v),
                flash_attn=str(fa),
                profile_id=str(prof_id),
                used_tokens=int(getattr(plan, "total_input_tokens", 0)),
                available_input_tokens=int(getattr(plan, "available_input_tokens", 0)),
                reserved_output_tokens=int(getattr(plan, "reserved_output_tokens", 0)),
                buckets=dict(getattr(plan, "buckets", {}) or {}),
                used=dict(getattr(plan, "used", {}) or {}),
            )

        try:
            kwargs = {
                "on_text": self._chunk,
                "cancel": self.cancel,
                "online": online,
                "evidence_query": evidence_query,
                "on_status": self._status,
                "on_evidence": self._evidence,
                "on_budget": on_budget,
            }
            if self.tool_mode is not None:
                kwargs["tool_mode"] = self.tool_mode
            if self._emitter is not None:
                kwargs["on_event"] = self._emitter
            if self.confirm is not None:
                kwargs["confirm"] = self.confirm
            if self.run is not None:
                kwargs["run"] = self.run
            if self.attachments:
                kwargs["attachments"] = self.attachments
            if self.parent_turn_id is not _UNSET:
                kwargs["parent_turn_id"] = self.parent_turn_id
            self.result = turns.ask(self.task_id, self.prompt, self.mode, **kwargs)
            added_web = web_links(getattr(self.result, "citations", ()))
            if added_web:
                self.links.extend(added_web)
                if self._emitter is not None:
                    self._emitter.evidence_ready(tuple(added_web))
            if self.links and (saved_turn := getattr(self.result, "saved_turn", None)) is not None:
                turns.state.attach_links(saved_turn, serialize_links(self.links))
            elif self.links and not self.cancel.is_set():
                saved = (self.result.text if getattr(self.result, "usable", False)
                         else cut_off_text(self.result.text) if getattr(self.result, "cut_off", False)
                         else None)
                if saved is not None:
                    turns.state.save_reference_turn(self.task_id, self.full_prompt, saved,
                                                    serialize_links(self.links),
                                                    parent_turn_id=self.parent_turn_id,
                                                    taint={"document" if isinstance(link.target, Path) else "web"
                                                           for link in self.links})
            if isinstance(self.result, Receipt):
                receipt_text = self.result.display_text()
                self._chunk(receipt_text)
                if self._emitter is not None:
                    self._emitter.run_completed(status=self.result.status, text=receipt_text,
                                                result=self.result, links=tuple(self.links))
            elif self.cancel.is_set() or getattr(self.result, "canceled", False):
                if self._emitter is not None:
                    self._emitter.run_canceled(
                        reason="Turn canceled.",
                        partial_text=getattr(self.result, "text", ""),
                    )
            elif self._emitter is not None:
                result_text = getattr(self.result, "text", "") or ""
                finish_reason = getattr(self.result, "finish_reason", None)
                reasoning_chunks = int(getattr(self.result, "reasoning_chunks", 0) or 0)
                if not result_text.strip():
                    if finish_reason == "length" and reasoning_chunks > 0:
                        msg = (
                            "The model spent its entire output token limit on thinking and produced no final answer. "
                            "Try Quick mode or increase the thinking max_tokens limit."
                        )
                    elif finish_reason == "length":
                        msg = "The model reached its output token limit before producing a response."
                    else:
                        msg = "The model returned an empty response."
                    self.error = msg
                    self._emitter.run_error(
                        code="empty_model_response",
                        message=msg,
                        recoverable=True,
                        user_message=msg,
                        detail=f"finish_reason={finish_reason!r}, reasoning_chunks={reasoning_chunks}",
                        category="runtime",
                    )
                else:
                    self._emitter.run_completed(
                        status="completed",
                        text=result_text,
                        result=self.result,
                        links=tuple(self.links),
                    )
        except ApprovalPending as exc:
            self.pending = exc
        except Redirected as exc:
            if not exc.saved:
                turns.state.save_reference_turn(self.task_id, self.full_prompt, str(exc), [],
                                                parent_turn_id=self.parent_turn_id)
            if self._emitter is not None:
                self._emitter.run_completed(status="redirected", text=str(exc))
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            self.denied = getattr(exc, "code", None) == "confirmation_denied"
            if self._emitter is not None:
                if self.cancel.is_set() or (isinstance(exc, ToolError) and exc.code == "canceled"):
                    self._emitter.run_canceled(reason=self.error)
                else:
                    self._emitter.run_error_from_exception(exc)
        finally:
            with self.changed:
                self.done = True

    def drain(self):
        with self.changed:
            delta = "".join(self.chunks)
            self.chunks.clear()
            return self.phase, delta, self.done
