import math
import sys
import tomllib
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path


class JarvisError(Exception):
    """An actionable error for the CLI."""


DEFAULT_CPU_MOE_MAX_PREFILL_TOKENS = 16384


ROLES = {
    "marketing": "Draft copy grounded in the supplied recipient, product claims and contact status. "
                 "Give a copy-ready subject and body when asked. Flag missing claims or contact data.",
    "admin": "Work from the supplied entities, dates, timezone and constraints. "
             "Give exact results, and ask about missing information that changes the result.",
    "vision": "Review supplied screen evidence. Cite exact visible labels or regions when available. "
              "Ask for evidence when none was supplied and avoid claiming to have seen a screen.",
    "spec_prep": "Turn supplied decisions into objectives, scope, constraints and acceptance tests. "
                 "Name unresolved decisions or dependencies.",
}


@dataclass(frozen=True)
class Mode:
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int | None = None


@dataclass(frozen=True)
class Endpoint:
    url: str
    model: str
    keep_alive: str = "10m"
    # Use a llama server that reports no model alias. Prompts go to whatever program answers on the port.
    allow_unidentified_server: bool = False


@dataclass(frozen=True)
class Config:
    state_dir: Path
    fixtures_dir: Path
    backend: str
    project: str
    context: int
    timeout_seconds: float
    max_history_pairs: int
    max_prompt_bytes: int
    endpoints: dict[str, Endpoint]
    modes: dict[str, Mode]
    hardware: dict
    tools: dict = field(default_factory=dict)
    config_dir: Path = field(default_factory=Path.cwd)
    knowledge_root: Path | None = None
    search: dict = field(default_factory=dict)
    vision: dict = field(default_factory=dict)
    voice: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)
    overlay: dict = field(default_factory=dict)
    hooks: dict = field(default_factory=dict)
    skills: dict = field(default_factory=dict)
    max_prefill_tokens: int | None = None
    workspace: dict = field(default_factory=dict)
    sleep: dict = field(default_factory=dict)

    @property
    def effective_max_prefill_tokens(self) -> int | None:
        """Uncached prefill token guardrail, defaulting to 16384 for CPU-offloaded MoE profiles."""
        if self.max_prefill_tokens is not None:
            return self.max_prefill_tokens
        n_cpu_moe = self.hardware.get("n_cpu_moe", 0) if isinstance(self.hardware, dict) else 0
        if type(n_cpu_moe) is int and n_cpu_moe > 0:
            return DEFAULT_CPU_MOE_MAX_PREFILL_TOKENS
        return None

    def with_context(self, context: int) -> "Config":
        """The same settings for a context window of this many tokens, with prompts and replies that fit it."""
        return replace(
            self, context=context, max_prompt_bytes=max(4096, int(round(context * 2.65))),
            modes={name: replace(mode, max_tokens=min(mode.max_tokens, max(128, context // 4)))
                   for name, mode in self.modes.items()})

    @cached_property
    def credentials(self):
        """Which credentials are set, and the process that uses them. No secret is readable from here."""
        from .credentials import Credentials

        return Credentials(self.tools, self.state_dir)

    @classmethod
    def load(cls, path: Path):
        from .credentials import seal_tools
        from .stop_hooks import validate_config

        if sys.version_info[:2] != (3, 11):
            raise JarvisError("Run this project with Python 3.11 (py -3.11 -m jarvis).")
        path = path.resolve()
        local = tomllib.loads(path.read_text(encoding="utf-8"))
        scope = local["local"]
        config = cls(
            path.parent / scope["state_dir"], path.parent / scope["fixtures_dir"],
            scope["backend"], scope["project"], scope["context"], scope["timeout_seconds"],
            scope["max_history_pairs"], scope["max_prompt_bytes"],
            {name: Endpoint(**local[name]) for name in ("llama", "ollama")},
            {name: Mode(**local["modes"][name]) for name in ("fast", "thinking")},
            local["hardware"], seal_tools(local.get("tools", {})), path.parent,
            path.parent / local["knowledge"]["source_root"] if "knowledge" in local else None,
            local.get("search", {}),
            local.get("vision", {}),
            local.get("voice", {}),
            local.get("decisions", {}),
            local.get("diagnostics", {}),
            local.get("memory", {}),
            local.get("overlay", {}),
            local.get("hooks", {}),
            local.get("skills", {}),
            scope.get("max_prefill_tokens"),
            local.get("workspace", {}),
            local.get("sleep", {}),
        )
        if config.backend not in config.endpoints or not config.project.strip():
            raise JarvisError("Set a supported backend and a nonempty project in TOML.")
        if min(config.context, config.timeout_seconds, config.max_prompt_bytes) <= 0 or config.max_history_pairs < 0:
            raise JarvisError("Set positive request limits and a nonnegative history limit in TOML.")
        if config.max_prefill_tokens is not None and (
            type(config.max_prefill_tokens) is not int or config.max_prefill_tokens <= 0
        ):
            raise JarvisError("Set [local] max_prefill_tokens to a positive integer in TOML.")
        if not isinstance(config.diagnostics.get("dump_requests", False), bool):
            raise JarvisError("Set [diagnostics] dump_requests to true or false in TOML.")
        if not isinstance(config.memory.get("suggestions", True), bool):
            raise JarvisError("Set [memory] suggestions to true or false in TOML.")
        if config.memory.get("extraction_schedule", "idle") not in {"idle", "sleep_only"}:
            raise JarvisError('Set [memory] extraction_schedule to "idle" or "sleep_only" in TOML.')
        if not isinstance(config.endpoints["llama"].allow_unidentified_server, bool):
            raise JarvisError("Set [llama] allow_unidentified_server to true or false in TOML.")
        if any(not isinstance(value, bool) for value in config.decisions.values()):
            raise JarvisError("Set each [decisions] entry to true or false in TOML.")
        if not isinstance(config.overlay.get("hotkey", ""), str):
            raise JarvisError('Set [overlay] hotkey to a key combination such as "Ctrl+Alt+J", or "off", in TOML.')
        if not isinstance(config.skills.get("root", ""), str):
            raise JarvisError("Set [skills] root to a folder in TOML.")
        if not isinstance(config.workspace, dict):
            raise JarvisError("Set [workspace] to a TOML table.")
        unknown_workspace = set(config.workspace) - {"steps", "seconds", "mode"}
        if unknown_workspace:
            raise JarvisError("Use only steps, seconds and mode under [workspace] in TOML.")
        if "steps" in config.workspace and (
            type(config.workspace["steps"]) is not int or config.workspace["steps"] <= 0
        ):
            raise JarvisError("Set [workspace] steps to a positive integer in TOML.")
        if "seconds" in config.workspace and (
            isinstance(config.workspace["seconds"], bool)
            or not isinstance(config.workspace["seconds"], (int, float))
            or not math.isfinite(config.workspace["seconds"])
            or config.workspace["seconds"] <= 0
        ):
            raise JarvisError("Set [workspace] seconds to a positive number in TOML.")
        if "mode" in config.workspace and config.workspace["mode"] not in {"fast", "thinking"}:
            raise JarvisError('Set [workspace] mode to "fast" or "thinking" in TOML.')
        if not isinstance(config.sleep, dict):
            raise JarvisError("Set [sleep] to a TOML table.")
        unknown_sleep = set(config.sleep) - {
            "enabled", "idle_seconds", "require_ac", "stale_days", "poll_seconds", "max_items", "max_threads"
        }
        if unknown_sleep:
            raise JarvisError(
                "Use only enabled, idle_seconds, require_ac, stale_days, poll_seconds, max_items and max_threads under [sleep] in TOML."
            )
        if "enabled" in config.sleep and not isinstance(config.sleep["enabled"], bool):
            raise JarvisError("Set [sleep] enabled to true or false in TOML.")
        if "require_ac" in config.sleep and not isinstance(config.sleep["require_ac"], bool):
            raise JarvisError("Set [sleep] require_ac to true or false in TOML.")
        for key in ("idle_seconds", "poll_seconds"):
            if key in config.sleep and (
                isinstance(config.sleep[key], bool)
                or not isinstance(config.sleep[key], (int, float))
                or not math.isfinite(config.sleep[key])
                or config.sleep[key] < 0
            ):
                raise JarvisError(f"Set [sleep] {key} to a nonnegative number in TOML.")
        for key in ("stale_days", "max_items", "max_threads"):
            if key in config.sleep and (type(config.sleep[key]) is not int or config.sleep[key] <= 0):
                raise JarvisError(f"Set [sleep] {key} to a positive integer in TOML.")
        validate_config(config.hooks)
        if any(mode.max_tokens <= 0 or mode.max_tokens >= config.context for mode in config.modes.values()):
            raise JarvisError("Each output budget must be positive and smaller than the context.")
        return config
