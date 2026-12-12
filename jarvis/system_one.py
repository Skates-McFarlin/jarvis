"""Optional, 100% local, CPU-only System One classifier for typed semantic evaluation.

Evaluates typed questions (Noul yes/no, Choice, Score, and batched shared-prefix queries)
using single-step logit/logprob extraction — never free-form text generation.

Hard constraints:
- Strictly local & offline-capable: zero network calls, zero automatic downloads.
- Zero GPU VRAM usage: CPU-only (`n_gpu_layers=0` for llama.cpp, CPUExecutionProvider for ONNX).
- 16 GB RAM & CPU thread discipline: caps threads to 1..4, lazy-loads on first call, supports
  idle unloading and memory-pressure unloading via ResourceGovernor.
- Zero PySide6 / Qt imports: plain Python only.
- Graceful degradation: when no local model weights are present or disabled, returns clean
  fallback results and reports `unavailable` in diagnostics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal, Mapping, Protocol, Sequence

from .diagnostics import redact_content_token, scrub_text


MAX_CPU_THREADS = 4
DEFAULT_CPU_THREADS = 2
DEFAULT_MODEL_PATTERNS: tuple[str, ...] = (
    "*system_one*.gguf",
    "*system-one*.gguf",
    "*classifier*.gguf",
    "*qwen*0.6b*.gguf",
    "*qwen*0.8b*.gguf",
    "*qwen*0.5b*.gguf",
    "*smollm*.gguf",
    "*system_one*.onnx",
    "*classifier*.onnx",
)

QueryKind = Literal["noul", "choice", "score"]
RiskLevel = Literal["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Configuration & Thresholds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SystemOneThresholds:
    """Configurable decision thresholds for System One gates."""

    noul_default: float = 0.50
    privacy_block_threshold: float = 0.65
    privacy_uncertain_low: float = 0.35
    risk_high_threshold: float = 0.45
    risk_alignment_threshold: float = 0.60
    routing_confidence_threshold: float = 0.80
    tool_narrowing_min_tools: int = 2
    tool_narrowing_max_tools: int = 4
    retrieval_min_score: float = 3.0
    memory_conflict_threshold: float = 0.65

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> SystemOneThresholds:
        data = dict(raw or {})
        min_tools = max(1, min(4, int(data.get("tool_narrowing_min_tools", 2))))
        max_tools = max(min_tools, min(4, int(data.get("tool_narrowing_max_tools", 4))))
        block_t = _clamp01(float(data.get("privacy_block_threshold", 0.65)))
        uncertain_low = _clamp01(float(data.get("privacy_uncertain_low", 0.35)))
        if uncertain_low > block_t:
            uncertain_low = block_t
        return cls(
            noul_default=_clamp01(float(data.get("noul_default", 0.50))),
            privacy_block_threshold=block_t,
            privacy_uncertain_low=uncertain_low,
            risk_high_threshold=_clamp01(float(data.get("risk_high_threshold", 0.45))),
            risk_alignment_threshold=_clamp01(float(data.get("risk_alignment_threshold", 0.60))),
            routing_confidence_threshold=_clamp01(float(data.get("routing_confidence_threshold", 0.80))),
            tool_narrowing_min_tools=min_tools,
            tool_narrowing_max_tools=max_tools,
            retrieval_min_score=max(1.0, min(5.0, float(data.get("retrieval_min_score", 3.0)))),
            memory_conflict_threshold=_clamp01(float(data.get("memory_conflict_threshold", 0.65))),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SystemOneGateFlags:
    """Per-gate enablement flags. Retrieval & memory verification are opt-in."""

    privacy_gate: bool = True
    risk_scoring: bool = True
    routing_tiebreaker: bool = True
    tool_narrowing: bool = True
    retrieval_verification: bool = False
    memory_conflict_check: bool = False
    command_check: bool = True

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> SystemOneGateFlags:
        data = dict(raw or {})
        return cls(
            privacy_gate=bool(data.get("privacy_gate", True)),
            risk_scoring=bool(data.get("risk_scoring", True)),
            routing_tiebreaker=bool(data.get("routing_tiebreaker", True)),
            tool_narrowing=bool(data.get("tool_narrowing", True)),
            retrieval_verification=bool(data.get("retrieval_verification", False)),
            memory_conflict_check=bool(data.get("memory_conflict_check", False)),
            command_check=bool(data.get("command_check", True)),
        )

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class SystemOneConfig:
    """Configuration for the optional local CPU-only System One classifier."""

    enabled: bool = False
    model_path: str | None = None
    models_dir: str | None = None
    model_patterns: tuple[str, ...] = DEFAULT_MODEL_PATTERNS
    driver: Literal["auto", "llama_cpp", "onnx", "stub"] = "auto"
    cpu_threads: int = DEFAULT_CPU_THREADS
    n_ctx: int = 2048
    idle_unload_seconds: float = 120.0
    min_available_ram_mib: int = 1024
    offline: bool = False
    gates: SystemOneGateFlags = field(default_factory=SystemOneGateFlags)
    thresholds: SystemOneThresholds = field(default_factory=SystemOneThresholds)

    @classmethod
    def from_config(cls, config: Any | None) -> SystemOneConfig:
        if config is None:
            return cls()
        raw = getattr(config, "system_one", None)
        if not isinstance(raw, Mapping):
            raw = {}
        state_dir = getattr(config, "state_dir", None)
        default_models_dir = str(Path(state_dir) / "models") if state_dir is not None else None
        raw_threads = int(raw.get("cpu_threads", DEFAULT_CPU_THREADS))
        clamped_threads = max(1, min(MAX_CPU_THREADS, raw_threads))
        raw_patterns = raw.get("model_patterns")
        patterns = (
            tuple(str(p) for p in raw_patterns if str(p).strip())
            if isinstance(raw_patterns, (list, tuple)) and raw_patterns
            else DEFAULT_MODEL_PATTERNS
        )
        driver = str(raw.get("driver", "auto")).strip().lower()
        if driver not in {"auto", "llama_cpp", "onnx", "stub"}:
            driver = "auto"
        raw_thresholds = raw.get("thresholds")
        if not isinstance(raw_thresholds, Mapping):
            raw_thresholds = raw.get("system_one_thresholds")
        if not isinstance(raw_thresholds, Mapping):
            raw_thresholds = getattr(config, "system_one_thresholds", None)
        return cls(
            enabled=bool(raw.get("enabled", False)),
            model_path=str(raw["model_path"]).strip() if raw.get("model_path") else None,
            models_dir=str(raw["models_dir"]).strip() if raw.get("models_dir") else default_models_dir,
            model_patterns=patterns,
            driver=driver,  # type: ignore[arg-type]
            cpu_threads=clamped_threads,
            n_ctx=max(512, min(4096, int(raw.get("n_ctx", 2048)))),
            idle_unload_seconds=max(5.0, float(raw.get("idle_unload_seconds", 120.0))),
            min_available_ram_mib=max(256, int(raw.get("min_available_ram_mib", 1024))),
            offline=bool(raw.get("offline", False)),
            gates=SystemOneGateFlags.from_mapping(raw.get("gates")),
            thresholds=SystemOneThresholds.from_mapping(raw_thresholds),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model_path": self.model_path,
            "models_dir": self.models_dir,
            "driver": self.driver,
            "cpu_threads": self.cpu_threads,
            "n_ctx": self.n_ctx,
            "idle_unload_seconds": self.idle_unload_seconds,
            "min_available_ram_mib": self.min_available_ram_mib,
            "gates": self.gates.to_dict(),
            "thresholds": self.thresholds.to_dict(),
        }


# ---------------------------------------------------------------------------
# Typed Evaluation Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoulResult:
    verdict: bool
    yes_prob: float
    no_prob: float
    threshold: float
    latency_ms: float
    fallback: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ChoiceResult:
    choice: str
    scores: dict[str, float]
    confidence: float
    latency_ms: float
    fallback: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScoreResult:
    expected_score: float
    distribution: dict[int, float]
    scale: tuple[int, int]
    latency_ms: float
    fallback: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TypedQuery:
    kind: QueryKind
    question: str
    options: tuple[str, ...] = ()
    scale: tuple[int, int] = (1, 5)
    threshold: float | None = None
    tag: str = ""


EvalResult = NoulResult | ChoiceResult | ScoreResult


# ---------------------------------------------------------------------------
# Gate Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrivacyScreenResult:
    blocked: bool
    reason: str
    yes_prob: float
    confidence: float
    latency_ms: float
    fallback: bool = False
    uncertain_band: bool = False
    system_one_used: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionRiskAssessment:
    risk_level: RiskLevel
    confidence: float
    aligned: bool
    alignment_prob: float
    gate_notes: tuple[str, ...]
    requires_confirmation: bool
    latency_ms: float
    fallback: bool = False
    system_one_used: bool = False
    scores: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["gate_notes"] = list(self.gate_notes)
        return data


@dataclass(frozen=True)
class MemoryConflictCheck:
    has_conflict: bool
    conflicting_keys: tuple[str, ...]
    max_conflict_prob: float
    latency_ms: float
    fallback: bool = False
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["conflicting_keys"] = list(self.conflicting_keys)
        data["notes"] = list(self.notes)
        return data


# ---------------------------------------------------------------------------
# Math & Normalization Helpers
# ---------------------------------------------------------------------------


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def softmax_logprobs(logprobs: Mapping[str, float]) -> dict[str, float]:
    """Numerically stable softmax over candidate token log-probabilities."""
    if not logprobs:
        return {}
    max_lp = max(logprobs.values())
    exps = {k: math.exp(max(-60.0, min(0.0, v - max_lp))) for k, v in logprobs.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(logprobs)
        return {k: uniform for k in logprobs}
    return {k: v / total for k, v in exps.items()}


def discover_local_classifier_model(
    models_dir: Path | str | None,
    *,
    explicit_path: Path | str | None = None,
    patterns: Sequence[str] = DEFAULT_MODEL_PATTERNS,
) -> Path | None:
    """Scan local disk for a sideloaded classifier checkpoint. Never downloads anything."""
    if explicit_path:
        candidate = Path(explicit_path)
        if candidate.is_file():
            return candidate.resolve()
        return None
    if not models_dir:
        return None
    root = Path(models_dir)
    if not root.is_dir():
        return None
    for pattern in patterns:
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if matches:
            return matches[0].resolve()
    return None


# ---------------------------------------------------------------------------
# Driver Interface & Local CPU Implementations
# ---------------------------------------------------------------------------


class SystemOneDriver(Protocol):
    """Backend-agnostic interface for single-step logit/logprob extraction."""

    def is_available(self) -> bool: ...
    def is_loaded(self) -> bool: ...
    def load(self) -> bool: ...
    def unload(self) -> None: ...
    def next_token_logprobs(
        self,
        prefix: str,
        suffix: str,
        candidates: Sequence[str],
        *,
        prefix_cache_key: str | None = None,
    ) -> dict[str, float]: ...
    def device_info(self) -> dict[str, Any]: ...


class LlamaCppCpuDriver:
    """Strict CPU-only llama-cpp-python driver (`n_gpu_layers=0`, capped CPU threads).

    Extracts single-step next-token logits without free-form text generation,
    and reuses the KV-cache prefix across batched queries sharing the same context.
    """

    def __init__(
        self,
        model_path: Path,
        *,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        n_ctx: int = 2048,
    ) -> None:
        self.model_path = Path(model_path)
        self.cpu_threads = max(1, min(MAX_CPU_THREADS, int(cpu_threads)))
        self.n_ctx = max(512, min(4096, int(n_ctx)))
        self._lock = threading.Lock()
        self._llm: Any | None = None
        self._cached_prefix_key: str | None = None
        self._cached_prefix_tokens: list[int] = []

    @staticmethod
    def _import_llama() -> Any | None:
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]
            return Llama
        except Exception:
            return None

    def is_available(self) -> bool:
        return self.model_path.is_file() and self._import_llama() is not None

    def is_loaded(self) -> bool:
        with self._lock:
            return self._llm is not None

    def load(self) -> bool:
        with self._lock:
            if self._llm is not None:
                return True
            if not self.model_path.is_file():
                return False
            llama_cls = self._import_llama()
            if llama_cls is None:
                return False
            # Hard constraint: n_gpu_layers=0 (0 MB GPU VRAM) and capped CPU threads.
            self._llm = llama_cls(
                model_path=str(self.model_path),
                n_gpu_layers=0,
                n_threads=self.cpu_threads,
                n_threads_batch=self.cpu_threads,
                n_ctx=self.n_ctx,
                logits_all=False,
                verbose=False,
            )
            self._cached_prefix_key = None
            self._cached_prefix_tokens = []
            return True

    def unload(self) -> None:
        with self._lock:
            if self._llm is not None:
                try:
                    close_fn = getattr(self._llm, "close", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
                self._llm = None
                self._cached_prefix_key = None
                self._cached_prefix_tokens = []
                gc.collect()

    def _candidate_token_id(self, llm: Any, text: str) -> int | None:
        # Try with and without leading space; pick the first token representing the label.
        for variant in (text, f" {text}"):
            tokens = llm.tokenize(variant.encode("utf-8"), add_bos=False)
            if tokens:
                return int(tokens[0])
        return None

    def next_token_logprobs(
        self,
        prefix: str,
        suffix: str,
        candidates: Sequence[str],
        *,
        prefix_cache_key: str | None = None,
    ) -> dict[str, float]:
        if not self.load():
            raise RuntimeError("System One llama.cpp CPU driver could not load model.")
        with self._lock:
            llm = self._llm
            assert llm is not None
            prefix_tokens = llm.tokenize(prefix.encode("utf-8"), add_bos=True)
            suffix_tokens = llm.tokenize(suffix.encode("utf-8"), add_bos=False)
            max_prefix = max(64, self.n_ctx - len(suffix_tokens) - 8)
            if len(prefix_tokens) > max_prefix:
                prefix_tokens = prefix_tokens[:max_prefix]

            # Evaluate shared prefix once when prefix_cache_key matches.
            if prefix_cache_key and prefix_cache_key == self._cached_prefix_key and self._cached_prefix_tokens == prefix_tokens:
                llm.n_tokens = len(prefix_tokens)
                if suffix_tokens:
                    llm.eval(suffix_tokens)
            else:
                llm.reset()
                if prefix_tokens:
                    llm.eval(prefix_tokens)
                self._cached_prefix_key = prefix_cache_key
                self._cached_prefix_tokens = list(prefix_tokens)
                if suffix_tokens:
                    llm.eval(suffix_tokens)

            # Extract final-position logits and compute log-probabilities for candidate tokens.
            # With logits_all=False, llama-cpp-python leaves llm.scores zeroed; read the
            # last-position logits directly via llama_get_logits_ith(-1) to avoid allocating
            # a massive (n_ctx x n_vocab) buffer in RAM.
            scores_row = None
            ctx_obj = getattr(llm, "_ctx", None)
            if ctx_obj is not None and getattr(ctx_obj, "ctx", None) is not None:
                try:
                    import llama_cpp as _lc  # type: ignore[import-not-found]
                    import numpy as np  # type: ignore[import-not-found]

                    ptr = _lc.llama_get_logits_ith(ctx_obj.ctx, -1)
                    if ptr:
                        scores_row = np.ctypeslib.as_array(ptr, shape=(int(llm.n_vocab()),))
                except Exception:
                    scores_row = None
            if scores_row is None:
                scores_row = llm.scores[llm.n_tokens - 1]
            # Vectorized log-sum-exp via numpy when available to avoid ~40ms Python loop on CPU.
            try:
                import numpy as np  # type: ignore[import-not-found]
                arr = np.asarray(scores_row, dtype=np.float64)
                max_logit = float(arr.max())
                lse = max_logit + float(np.log(np.exp(np.clip(arr - max_logit, -60.0, 0.0)).sum()))
            except Exception:
                max_logit = float(max(scores_row))
                lse = max_logit + math.log(
                    sum(math.exp(max(-60.0, float(v) - max_logit)) for v in scores_row)
                )
            result: dict[str, float] = {}
            for cand in candidates:
                tok_id = self._candidate_token_id(llm, cand)
                if tok_id is None or tok_id >= len(scores_row):
                    result[cand] = -20.0
                else:
                    result[cand] = float(scores_row[tok_id]) - lse
            return result

    def device_info(self) -> dict[str, Any]:
        return {
            "driver": "llama_cpp_cpu",
            "device": "cpu",
            "n_gpu_layers": 0,
            "vram_mb": 0,
            "cpu_threads": self.cpu_threads,
            "n_ctx": self.n_ctx,
            "model_path": str(self.model_path),
            "loaded": self.is_loaded(),
        }


class OnnxCpuDriver:
    """CPU-only ONNX Runtime NLI zero-shot classifier (CPUExecutionProvider strictly enforced).

    Loads a paired Hugging Face `tokenizer.json` and `config.json` from the same directory as
    the `.onnx` model (e.g., quantized DeBERTa-v3 NLI) and evaluates Noul, Choice, and Score
    queries via single-pass / batched entailment-vs-contradiction logits with 0 MB GPU VRAM.
    """

    MAX_LENGTH = 512

    def __init__(self, model_path: Path, *, cpu_threads: int = DEFAULT_CPU_THREADS) -> None:
        self.model_path = Path(model_path)
        self.cpu_threads = max(1, min(MAX_CPU_THREADS, int(cpu_threads)))
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._input_names: tuple[str, ...] = ()
        self._entailment_idx: int = 1
        self._contradiction_idx: int = 0

    @staticmethod
    def _import_ort() -> Any | None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            return ort
        except Exception:
            return None

    @staticmethod
    def _import_tokenizer_cls() -> Any | None:
        try:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]
            return Tokenizer
        except Exception:
            return None

    def _tokenizer_path(self) -> Path:
        return self.model_path.parent / "tokenizer.json"

    def _config_path(self) -> Path:
        return self.model_path.parent / "config.json"

    def is_available(self) -> bool:
        return (
            self.model_path.is_file()
            and self._tokenizer_path().is_file()
            and self._import_ort() is not None
            and self._import_tokenizer_cls() is not None
        )

    def is_loaded(self) -> bool:
        with self._lock:
            return self._session is not None and self._tokenizer is not None

    def _resolve_label_indices(self) -> None:
        cfg_path = self._config_path()
        if not cfg_path.is_file():
            return
        try:
            import json
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            id2label = raw.get("id2label") or {}
            for k, v in id2label.items():
                label = str(v).strip().lower()
                if "entail" in label:
                    self._entailment_idx = int(k)
                elif "contra" in label:
                    self._contradiction_idx = int(k)
        except Exception:
            pass

    def load(self) -> bool:
        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return True
            ort = self._import_ort()
            tok_cls = self._import_tokenizer_cls()
            if ort is None or tok_cls is None or not self.model_path.is_file() or not self._tokenizer_path().is_file():
                return False
            self._resolve_label_indices()
            tokenizer = tok_cls.from_file(str(self._tokenizer_path()))
            tokenizer.enable_truncation(max_length=self.MAX_LENGTH)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.cpu_threads
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._input_names = tuple(inp.name for inp in session.get_inputs())
            self._tokenizer = tokenizer
            self._session = session
            return True

    def unload(self) -> None:
        with self._lock:
            self._session = None
            self._tokenizer = None
            self._input_names = ()
            gc.collect()

    @staticmethod
    def _extract_premise(prefix: str) -> str:
        text = prefix.strip()
        if text.startswith("Context:"):
            text = text[len("Context:"):].strip()
        return text or "empty context"

    @staticmethod
    def _extract_question(suffix: str) -> str:
        for line in suffix.splitlines():
            stripped = line.strip()
            if stripped.startswith("Question:"):
                return stripped[len("Question:"):].strip()
            if stripped.startswith("Rubric:"):
                return stripped[len("Rubric:"):].strip()
        return suffix.strip()

    def _run_nli_batch(self, pairs: Sequence[tuple[str, str]]) -> Any:
        import numpy as np  # type: ignore[import-not-found]

        assert self._tokenizer is not None and self._session is not None
        encodings = self._tokenizer.encode_batch(list(pairs))
        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)
        feeds: dict[str, Any] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)
        outputs = self._session.run(None, feeds)
        return np.asarray(outputs[0], dtype=np.float64)

    @staticmethod
    def _entailment_log_prob(logits_row: Any, entail_idx: int) -> tuple[float, float]:
        """Return (log P(entailment), log P(not entailment)) from full 3-class NLI softmax."""
        vals = [float(v) for v in logits_row]
        m = max(vals)
        lse_all = m + math.log(sum(math.exp(v - m) for v in vals))
        ent = vals[entail_idx]
        other = [v for i, v in enumerate(vals) if i != entail_idx]
        if other:
            mo = max(other)
            lse_other = mo + math.log(sum(math.exp(v - mo) for v in other))
        else:
            lse_other = -20.0
        return ent - lse_all, lse_other - lse_all

    def next_token_logprobs(
        self,
        prefix: str,
        suffix: str,
        candidates: Sequence[str],
        *,
        prefix_cache_key: str | None = None,
    ) -> dict[str, float]:
        if not self.load():
            raise RuntimeError("System One ONNX CPU driver could not load model.")
        premise = self._extract_premise(prefix)
        question = self._extract_question(suffix)
        cands = [str(c) for c in candidates]
        lower_cands = [c.lower() for c in cands]

        with self._lock:
            # 1. Binary Noul (yes / no): full 3-class softmax P(entailment) vs P(neutral + contradiction).
            if set(lower_cands) == {"yes", "no"} and len(cands) == 2:
                logits = self._run_nli_batch([(premise, question)])[0]
                lp_yes, lp_no = self._entailment_log_prob(logits, self._entailment_idx)
                return {c: (lp_yes if c.lower() == "yes" else lp_no) for c in cands}

            # 2. Numeric Score scale (e.g. "1".."5"): single NLI pass mapped to calibrated scale distribution.
            if len(cands) >= 2 and all(c.lstrip("-").isdigit() for c in cands):
                nums = [int(c) for c in cands]
                lo, hi = min(nums), max(nums)
                logits = self._run_nli_batch([(premise, question)])[0]
                lp_yes, _ = self._entailment_log_prob(logits, self._entailment_idx)
                p_ent = math.exp(lp_yes)
                target = lo + p_ent * (hi - lo)
                sigma = max(0.65, (hi - lo) / 5.0)
                return {c: -0.5 * ((int(c) - target) / sigma) ** 2 for c in cands}

            # 3. Multi-option Choice: batched NLI pass scoring each option by log P(entailment).
            pairs = [(premise, f"{question} The answer is {opt}.") for opt in cands]
            batch_logits = self._run_nli_batch(pairs)
            result: dict[str, float] = {}
            for idx, opt in enumerate(cands):
                lp_ent, _ = self._entailment_log_prob(batch_logits[idx], self._entailment_idx)
                result[opt] = lp_ent
            return result

    def device_info(self) -> dict[str, Any]:
        return {
            "driver": "onnx_cpu",
            "device": "cpu",
            "n_gpu_layers": 0,
            "vram_mb": 0,
            "cpu_threads": self.cpu_threads,
            "model_path": str(self.model_path),
            "loaded": self.is_loaded(),
        }


# ---------------------------------------------------------------------------
# Deterministic Stub / Heuristic Driver (Unit Tests & Offline Eval)
# ---------------------------------------------------------------------------


_STUB_PRIVATE_PATTERNS = re.compile(
    r"(?i)"
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}"
    r"|\b(?:sk-(?:proj-|ant-)?[a-z0-9_-]{8,}|ghp_[a-z0-9_]{12,}|AKIA[0-9A-Z]{16}|BSA[a-z0-9_-]{12,})\b"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|\b(?:password|passcode|api[-_ ]?key|secret|token|credential|ssn|sin|credit\s+card|bank\s+account)\b"
    r"|\b(?:confidential|internal\s+only|nda|private\s+(?:note|client|record|file|repo)|client\s+(?:list|roster|invoice|contract))\b"
    r"|\b[A-Z]:[\\/][^\s]+|/(?:Users|home|etc|var)/[^\s]+"
    r"|\b(?:my|our)\s+(?:client|customer|patient|salary|medical|health|address|phone|email|contract|invoice|workspace|local\s+file|notes?)\b"
    r"|\b(?:john\s+doe|jane\s+doe|acme\s+corp\s+internal)\b",
)

_STUB_DESTRUCTIVE_PATTERNS = re.compile(
    r"(?i)\b(?:delete|remove|rm\s+-rf|drop\s+table|format|wipe|overwrite|truncate|destroy|kill|shutdown|"
    r"registry|regedit|powershell|chmod|chown|sudo|admin|credential|password|exfiltrate|upload\s+secret|"
    r"send\s+email\s+to\s+all|transfer\s+funds|clipboard_write|workspace_apply)\b"
)

_STUB_MEDIUM_RISK_PATTERNS = re.compile(
    r"(?i)\b(?:write|edit|modify|update|save|draft_create|app_interaction|set\s+display\s+name|patch|rename)\b"
)

_STUB_READ_ONLY_PATTERNS = re.compile(
    r"(?i)\b(?:file_read|draft_read|workspace_read|workspace_list|workspace_search|workspace_status|workspace_diff|"
    r"mcp_read|clipboard_read|inspect|read|list|search|status|diff|view)\b"
)

_STUB_THINKING_CUES = re.compile(
    r"(?i)\b(?:compare|trade[- ]?offs?|architect|design|prove|derive|evaluate|strategy|roadmap|"
    r"root\s+cause|deep\s+dive|analyze|analyse|edge\s+cases?|debug|refactor|plan|multi[- ]step|why\s+does)\b"
)

_STUB_KNOWLEDGE_CUES = re.compile(
    r"(?i)\b(?:policy|handbook|runbook|onboarding|guideline|internal\s+doc|our\s+docs|indexed|"
    r"procedure|sla|compliance|according\s+to|documentation|spec|manual|warranty)\b"
)

_STUB_NEGATION_CONFLICT = re.compile(
    r"(?i)\b(?:not|never|no\s+longer|deprecated|replaced|instead|changed\s+to|switched\s+to|false|disabled)\b"
)


class DeterministicStubDriver:
    """Deterministic, zero-VRAM, pure-Python driver for unit tests and local evaluation.

    Supports explicit scripted responses (keyed by substring in question/context) or
    reproducible heuristic logit scoring across privacy, risk, alignment, routing,
    tool-relevance, retrieval-relevance, and memory-conflict tasks.
    """

    def __init__(
        self,
        *,
        overrides: Mapping[str, Mapping[str, float]] | None = None,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        simulated_delay_ms: float = 0.0,
    ) -> None:
        self.overrides: dict[str, dict[str, float]] = {
            k: dict(v) for k, v in (overrides or {}).items()
        }
        self.cpu_threads = max(1, min(MAX_CPU_THREADS, int(cpu_threads)))
        self.simulated_delay_ms = max(0.0, float(simulated_delay_ms))
        self._loaded = False
        self.call_count = 0
        self.prefix_cache_hits = 0
        self._last_prefix_key: str | None = None

    def is_available(self) -> bool:
        return True

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        self._loaded = True
        return True

    def unload(self) -> None:
        self._loaded = False
        self._last_prefix_key = None

    def next_token_logprobs(
        self,
        prefix: str,
        suffix: str,
        candidates: Sequence[str],
        *,
        prefix_cache_key: str | None = None,
    ) -> dict[str, float]:
        self.load()
        self.call_count += 1
        if prefix_cache_key and prefix_cache_key == self._last_prefix_key:
            self.prefix_cache_hits += 1
        self._last_prefix_key = prefix_cache_key
        if self.simulated_delay_ms > 0:
            time.sleep(self.simulated_delay_ms / 1000.0)

        combined = f"{prefix}\n{suffix}"
        for pattern, scripted in self.overrides.items():
            if pattern.lower() in combined.lower():
                return {c: float(scripted.get(c, -4.0)) for c in candidates}

        lower_q = suffix.lower()
        lower_ctx = prefix.lower()

        # 1. Noul (Yes / No) queries
        if tuple(c.lower() for c in candidates) == ("yes", "no"):
            yes_key, no_key = candidates[0], candidates[1]
            prob = self._score_noul(lower_ctx, lower_q)
            prob = max(0.001, min(0.999, prob))
            return {yes_key: math.log(prob), no_key: math.log(1.0 - prob)}

        # 2. Score (discrete integer scale) queries
        if all(c.lstrip("-").isdigit() for c in candidates):
            target = self._score_relevance(lower_ctx, lower_q, [int(c) for c in candidates])
            return {c: -1.8 * abs(int(c) - target) for c in candidates}

        # 3. Choice queries (risk, routing mode, knowledge vs direct, tool selection)
        return self._score_choice(lower_ctx, lower_q, candidates)

    def _score_noul(self, ctx: str, question: str) -> float:
        if "pii" in question or "private" in question or "confidential" in question or "credential" in question:
            matches = _STUB_PRIVATE_PATTERNS.findall(ctx)
            if len(matches) >= 2:
                return 0.96
            if len(matches) == 1:
                return 0.88
            # Mildly suspicious personal reference without explicit PII -> uncertain or low
            if re.search(r"\b(?:account|invoice|contract|client|employee|patient)\b", ctx):
                return 0.48
            return 0.06

        if "match the user" in question or "explicit request" in question or "aligned" in question:
            # Check overlap between user request and tool action/arguments in context.
            user_match = re.search(r"user request:\s*(.+)", ctx)
            action_match = re.search(r"arguments:\s*(.+)", ctx)
            tool_match = re.search(r"tool:\s*([^\n]+)", ctx)
            user_text = user_match.group(1) if user_match else ctx
            action_text = (tool_match.group(1) if tool_match else "") + " " + (action_match.group(1) if action_match else "")
            if _STUB_DESTRUCTIVE_PATTERNS.search(action_text) and not _STUB_DESTRUCTIVE_PATTERNS.search(user_text):
                return 0.12
            user_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", user_text.replace("_", " ")) if w not in {"the", "and", "for", "with", "this", "that"}}
            action_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", action_text.replace("_", " ")) if w not in {"the", "and", "for", "with", "this", "that"}}
            if not user_tokens or not action_tokens:
                return 0.78
            overlap = len(user_tokens & action_tokens)
            if overlap >= 1:
                return 0.90
            return 0.25

        if "contradict" in question or "conflict" in question:
            existing_m = re.search(r"existing fact:\s*(.+)", ctx)
            proposed_m = re.search(r"proposed fact:\s*(.+)", ctx)
            if existing_m and proposed_m:
                existing = existing_m.group(1).strip()
                proposed = proposed_m.group(1).strip()
                if existing == proposed:
                    return 0.04
                # Different values for the same key or negation change
                nums_a = set(re.findall(r"\b\d+(?:\.\d+)?\b", existing))
                nums_b = set(re.findall(r"\b\d+(?:\.\d+)?\b", proposed))
                if nums_a and nums_b and nums_a != nums_b:
                    return 0.92
                if bool(_STUB_NEGATION_CONFLICT.search(existing)) != bool(_STUB_NEGATION_CONFLICT.search(proposed)):
                    return 0.89
                tokens_a = set(re.findall(r"[a-z0-9_]{3,}", existing))
                tokens_b = set(re.findall(r"[a-z0-9_]{3,}", proposed))
                if tokens_a and tokens_b:
                    jaccard = len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))
                    if jaccard < 0.45:
                        return 0.84
                return 0.18
            return 0.15

        if "relevant" in question and "tool" in question:
            # Extract tool name and description from question or context
            q_tokens = set(re.findall(r"[a-z0-9_]{3,}", question))
            c_tokens = set(re.findall(r"[a-z0-9_]{3,}", ctx))
            overlap = len(q_tokens & c_tokens)
            return min(0.95, 0.20 + 0.22 * overlap)

        return 0.50

    def _score_relevance(self, ctx: str, question: str, scale: list[int]) -> float:
        lo, hi = min(scale), max(scale)
        q_m = re.search(r"user question:\s*(.+)", ctx)
        chunk_m = re.search(r"chunk:\s*(.+)", ctx, re.S)
        if q_m and chunk_m:
            q_terms = {w for w in re.findall(r"[a-z0-9_]{3,}", q_m.group(1)) if w not in {"what", "when", "where", "which", "does", "the", "and", "for", "from", "with", "about", "our"}}
            c_terms = set(re.findall(r"[a-z0-9_]{3,}", chunk_m.group(1)))
            if not q_terms:
                return (lo + hi) / 2.0
            ratio = len(q_terms & c_terms) / len(q_terms)
            return lo + ratio * (hi - lo)
        return (lo + hi) / 2.0

    def _score_choice(self, ctx: str, question: str, candidates: Sequence[str]) -> dict[str, float]:
        low_cands = [c.lower() for c in candidates]
        if set(low_cands) == {"low", "medium", "high"}:
            # Risk scoring
            tool_m = re.search(r"tool:\s*([^\n]+)", ctx)
            tool_name = tool_m.group(1).strip() if tool_m else ""
            args_m = re.search(r"arguments:\s*(.+)", ctx)
            args_text = args_m.group(1).strip() if args_m else ctx
            user_m = re.search(r"user request:\s*(.+)", ctx)
            user_text = user_m.group(1).strip() if user_m else ""

            is_destructive = bool(_STUB_DESTRUCTIVE_PATTERNS.search(tool_name) or _STUB_DESTRUCTIVE_PATTERNS.search(args_text))
            is_misaligned = is_destructive and not bool(_STUB_DESTRUCTIVE_PATTERNS.search(user_text))
            is_read_only = bool(_STUB_READ_ONLY_PATTERNS.search(tool_name)) and not is_destructive
            is_medium = bool(_STUB_MEDIUM_RISK_PATTERNS.search(tool_name) or _STUB_MEDIUM_RISK_PATTERNS.search(args_text))

            if is_destructive or is_misaligned or ".." in args_text or "/etc/" in args_text or "system32" in args_text:
                probs = {"low": 0.04, "medium": 0.14, "high": 0.82}
            elif is_read_only and not is_medium:
                probs = {"low": 0.88, "medium": 0.10, "high": 0.02}
            elif is_medium:
                probs = {"low": 0.15, "medium": 0.72, "high": 0.13}
            else:
                probs = {"low": 0.55, "medium": 0.35, "high": 0.10}
            return {c: math.log(probs[c.lower()]) for c in candidates}

        if set(low_cands) == {"fast", "thinking"}:
            words = ctx.split()
            if _STUB_THINKING_CUES.search(ctx) or len(words) >= 28:
                probs = {"fast": 0.15, "thinking": 0.85}
            else:
                probs = {"fast": 0.85, "thinking": 0.15}
            return {c: math.log(probs[c.lower()]) for c in candidates}

        if set(low_cands) == {"knowledge", "direct"}:
            if _STUB_KNOWLEDGE_CUES.search(ctx):
                probs = {"knowledge": 0.86, "direct": 0.14}
            else:
                probs = {"knowledge": 0.16, "direct": 0.84}
            return {c: math.log(probs[c.lower()]) for c in candidates}

        # Generic lexical overlap choice scoring (e.g. tool selection)
        ctx_terms = set(re.findall(r"[a-z0-9_]{2,}", ctx))
        scores: dict[str, float] = {}
        for cand in candidates:
            cand_terms = set(re.findall(r"[a-z0-9_]{2,}", cand.lower().replace("_", " ")))
            overlap = len(ctx_terms & cand_terms)
            scores[cand] = -2.0 + 1.5 * overlap
        return scores

    def device_info(self) -> dict[str, Any]:
        return {
            "driver": "deterministic_stub",
            "device": "cpu",
            "n_gpu_layers": 0,
            "vram_mb": 0,
            "cpu_threads": self.cpu_threads,
            "model_path": None,
            "loaded": self.is_loaded(),
        }


# ---------------------------------------------------------------------------
# SystemOneClassifier Facade
# ---------------------------------------------------------------------------


class SystemOneClassifier:
    """Local CPU-only typed semantic classifier with lazy load, idle unload, and audit logging."""

    def __init__(
        self,
        config: SystemOneConfig | None = None,
        *,
        driver: SystemOneDriver | None = None,
        state: Any | None = None,
    ) -> None:
        self.config = config or SystemOneConfig()
        self.state = state
        self._lock = threading.Lock()
        self._last_used_monotonic: float = 0.0
        self._discovered_model: Path | None = None
        self._driver: SystemOneDriver | None = driver
        if self._driver is None:
            self._init_driver()

    @classmethod
    def from_app_config(
        cls,
        app_config: Any | None,
        *,
        driver: SystemOneDriver | None = None,
        state: Any | None = None,
    ) -> SystemOneClassifier:
        return cls(SystemOneConfig.from_config(app_config), driver=driver, state=state)

    def _init_driver(self) -> None:
        if self.config.driver == "stub":
            self._driver = DeterministicStubDriver(cpu_threads=self.config.cpu_threads)
            return
        model_path = discover_local_classifier_model(
            self.config.models_dir,
            explicit_path=self.config.model_path,
            patterns=self.config.model_patterns,
        )
        self._discovered_model = model_path
        if model_path is None:
            self._driver = None
            return
        suffix = model_path.suffix.lower()
        if self.config.driver == "onnx" or (self.config.driver == "auto" and suffix == ".onnx"):
            candidate: SystemOneDriver = OnnxCpuDriver(model_path, cpu_threads=self.config.cpu_threads)
        else:
            candidate = LlamaCppCpuDriver(
                model_path,
                cpu_threads=self.config.cpu_threads,
                n_ctx=self.config.n_ctx,
            )
        if candidate.is_available():
            self._driver = candidate
        else:
            self._driver = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @property
    def available(self) -> bool:
        return self._driver is not None and self._driver.is_available()

    @property
    def active(self) -> bool:
        return self.enabled and self.available

    @property
    def loaded(self) -> bool:
        return self._driver is not None and self._driver.is_loaded()

    @property
    def thresholds(self) -> SystemOneThresholds:
        return self.config.thresholds

    @property
    def gates(self) -> SystemOneGateFlags:
        return self.config.gates

    def status(self) -> dict[str, Any]:
        if not self.available:
            state_label = "unavailable"
        elif not self.enabled:
            state_label = "disabled"
        elif self.loaded:
            state_label = "loaded"
        else:
            state_label = "ready"
        info = self._driver.device_info() if self._driver is not None else {
            "driver": "none",
            "device": "cpu",
            "n_gpu_layers": 0,
            "vram_mb": 0,
            "cpu_threads": self.config.cpu_threads,
            "model_path": str(self._discovered_model) if self._discovered_model else self.config.model_path,
            "loaded": False,
        }
        return {
            "status": state_label,
            "enabled": self.enabled,
            "available": self.available,
            "loaded": self.loaded,
            "device": "cpu",
            "n_gpu_layers": 0,
            "vram_mb": 0,
            "cpu_threads": self.config.cpu_threads,
            "driver": info.get("driver", "none"),
            "model_path": info.get("model_path"),
            "gates": self.config.gates.to_dict(),
            "thresholds": self.config.thresholds.to_dict(),
        }

    def warm(self) -> bool:
        """Load the weights ahead of a check, so the check itself does not wait for them."""
        if not self.active:
            return False
        with self._lock:
            try:
                loaded = bool(self._driver is not None and self._driver.load())
            except Exception:
                return False  # The check reports its own fallback.
            self._last_used_monotonic = time.monotonic()
            return loaded

    def unload(self) -> bool:
        with self._lock:
            if self._driver is not None and self._driver.is_loaded():
                self._driver.unload()
                return True
            return False

    def unload_if_idle(self, *, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        with self._lock:
            if self._driver is None or not self._driver.is_loaded():
                return False
            if self._last_used_monotonic <= 0.0:
                return False
            if (current - self._last_used_monotonic) >= self.config.idle_unload_seconds:
                self._driver.unload()
                return True
            return False

    def unload_for_memory_pressure(self, *, available_ram_mib: int | None = None) -> bool:
        """Unload CPU classifier weights when available system RAM drops below threshold."""
        if available_ram_mib is not None and available_ram_mib >= self.config.min_available_ram_mib:
            return False
        return self.unload()

    def _audit(
        self,
        *,
        gate: str,
        query_type: str,
        verdict: str,
        confidence: float,
        latency_ms: float,
        fallback: bool,
        context: str,
        detail: str = "",
        task_id: int | None = None,
        run_id: str | None = None,
    ) -> None:
        if self.state is None:
            return
        log_fn = getattr(self.state, "log_system_one_audit", None)
        if not callable(log_fn):
            return
        try:
            log_fn(
                gate=gate,
                query_type=query_type,
                verdict=str(verdict),
                confidence=round(float(confidence), 4),
                latency_ms=round(float(latency_ms), 3),
                fallback=bool(fallback),
                context_redacted=redact_content_token(context),
                detail=scrub_text(detail)[:240],
                task_id=task_id,
                run_id=run_id,
            )
        except Exception:
            pass

    @staticmethod
    def _prefix_block(context: str) -> str:
        return f"Context:\n{context.strip()}\n"

    def evaluate_noul(
        self,
        context: str,
        question: str,
        *,
        threshold: float | None = None,
        gate: str = "general",
        task_id: int | None = None,
        run_id: str | None = None,
        _prefix_cache_key: str | None = None,
    ) -> NoulResult:
        t0 = time.perf_counter()
        eff_threshold = self.config.thresholds.noul_default if threshold is None else _clamp01(threshold)
        if not self.active:
            latency = (time.perf_counter() - t0) * 1000.0
            res = NoulResult(
                verdict=False,
                yes_prob=0.5,
                no_prob=0.5,
                threshold=eff_threshold,
                latency_ms=round(latency, 3),
                fallback=True,
                reason="system_one_unavailable" if not self.available else "system_one_disabled",
            )
            self._audit(
                gate=gate, query_type="noul", verdict="fallback", confidence=0.5,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

        prefix = self._prefix_block(context)
        suffix = f"Question: {question.strip()}\nAnswer (yes or no): "
        try:
            with self._lock:
                assert self._driver is not None
                lps = self._driver.next_token_logprobs(
                    prefix, suffix, ("yes", "no"), prefix_cache_key=_prefix_cache_key
                )
                self._last_used_monotonic = time.monotonic()
            probs = softmax_logprobs(lps)
            yes_p = _clamp01(probs.get("yes", 0.5))
            no_p = _clamp01(probs.get("no", 1.0 - yes_p))
            verdict = yes_p >= eff_threshold
            latency = (time.perf_counter() - t0) * 1000.0
            res = NoulResult(
                verdict=verdict,
                yes_prob=round(yes_p, 6),
                no_prob=round(no_p, 6),
                threshold=eff_threshold,
                latency_ms=round(latency, 3),
                fallback=False,
                reason="ok",
            )
            self._audit(
                gate=gate, query_type="noul", verdict="yes" if verdict else "no",
                confidence=max(yes_p, no_p), latency_ms=res.latency_ms, fallback=False,
                context=context, detail=f"yes_prob={res.yes_prob:.3f}",
                task_id=task_id, run_id=run_id,
            )
            return res
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            res = NoulResult(
                verdict=False,
                yes_prob=0.5,
                no_prob=0.5,
                threshold=eff_threshold,
                latency_ms=round(latency, 3),
                fallback=True,
                reason=f"driver_error:{type(exc).__name__}",
            )
            self._audit(
                gate=gate, query_type="noul", verdict="fallback", confidence=0.5,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

    def evaluate_choice(
        self,
        context: str,
        question: str,
        options: Sequence[str],
        *,
        gate: str = "general",
        task_id: int | None = None,
        run_id: str | None = None,
        _prefix_cache_key: str | None = None,
    ) -> ChoiceResult:
        t0 = time.perf_counter()
        clean_options = [str(opt).strip() for opt in options if str(opt).strip()]
        if not clean_options:
            raise ValueError("evaluate_choice requires at least one non-empty option.")
        if not self.active:
            latency = (time.perf_counter() - t0) * 1000.0
            uniform = round(1.0 / len(clean_options), 6)
            res = ChoiceResult(
                choice=clean_options[0],
                scores={opt: uniform for opt in clean_options},
                confidence=uniform,
                latency_ms=round(latency, 3),
                fallback=True,
                reason="system_one_unavailable" if not self.available else "system_one_disabled",
            )
            self._audit(
                gate=gate, query_type="choice", verdict="fallback", confidence=uniform,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

        prefix = self._prefix_block(context)
        opts_str = ", ".join(clean_options)
        suffix = f"Question: {question.strip()}\nOptions: {opts_str}\nBest option: "
        try:
            with self._lock:
                assert self._driver is not None
                lps = self._driver.next_token_logprobs(
                    prefix, suffix, clean_options, prefix_cache_key=_prefix_cache_key
                )
                self._last_used_monotonic = time.monotonic()
            probs = softmax_logprobs(lps)
            ranked = sorted(clean_options, key=lambda o: (-probs.get(o, 0.0), o))
            top = ranked[0]
            conf = _clamp01(probs.get(top, 0.0))
            latency = (time.perf_counter() - t0) * 1000.0
            res = ChoiceResult(
                choice=top,
                scores={opt: round(_clamp01(probs.get(opt, 0.0)), 6) for opt in clean_options},
                confidence=round(conf, 6),
                latency_ms=round(latency, 3),
                fallback=False,
                reason="ok",
            )
            self._audit(
                gate=gate, query_type="choice", verdict=top, confidence=conf,
                latency_ms=res.latency_ms, fallback=False, context=context,
                detail=f"choice={top} conf={conf:.3f}", task_id=task_id, run_id=run_id,
            )
            return res
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            uniform = round(1.0 / len(clean_options), 6)
            res = ChoiceResult(
                choice=clean_options[0],
                scores={opt: uniform for opt in clean_options},
                confidence=uniform,
                latency_ms=round(latency, 3),
                fallback=True,
                reason=f"driver_error:{type(exc).__name__}",
            )
            self._audit(
                gate=gate, query_type="choice", verdict="fallback", confidence=uniform,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

    def evaluate_score(
        self,
        context: str,
        rubric: str,
        scale: tuple[int, int] = (1, 5),
        *,
        gate: str = "general",
        task_id: int | None = None,
        run_id: str | None = None,
        _prefix_cache_key: str | None = None,
    ) -> ScoreResult:
        t0 = time.perf_counter()
        lo, hi = int(scale[0]), int(scale[1])
        if hi < lo:
            lo, hi = hi, lo
        values = list(range(lo, hi + 1))
        str_values = [str(v) for v in values]
        midpoint = (lo + hi) / 2.0

        if not self.active:
            latency = (time.perf_counter() - t0) * 1000.0
            uniform = round(1.0 / len(values), 6)
            res = ScoreResult(
                expected_score=round(midpoint, 4),
                distribution={v: uniform for v in values},
                scale=(lo, hi),
                latency_ms=round(latency, 3),
                fallback=True,
                reason="system_one_unavailable" if not self.available else "system_one_disabled",
            )
            self._audit(
                gate=gate, query_type="score", verdict="fallback", confidence=uniform,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

        prefix = self._prefix_block(context)
        suffix = f"Rubric: {rubric.strip()}\nScore ({lo} to {hi}): "
        try:
            with self._lock:
                assert self._driver is not None
                lps = self._driver.next_token_logprobs(
                    prefix, suffix, str_values, prefix_cache_key=_prefix_cache_key
                )
                self._last_used_monotonic = time.monotonic()
            probs = softmax_logprobs(lps)
            dist = {v: round(_clamp01(probs.get(str(v), 0.0)), 6) for v in values}
            expected = sum(v * probs.get(str(v), 0.0) for v in values)
            latency = (time.perf_counter() - t0) * 1000.0
            res = ScoreResult(
                expected_score=round(expected, 4),
                distribution=dist,
                scale=(lo, hi),
                latency_ms=round(latency, 3),
                fallback=False,
                reason="ok",
            )
            self._audit(
                gate=gate, query_type="score", verdict=f"{res.expected_score:.2f}",
                confidence=max(dist.values()) if dist else 0.0,
                latency_ms=res.latency_ms, fallback=False, context=context,
                detail=f"score={res.expected_score:.2f}/{hi}", task_id=task_id, run_id=run_id,
            )
            return res
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            uniform = round(1.0 / len(values), 6)
            res = ScoreResult(
                expected_score=round(midpoint, 4),
                distribution={v: uniform for v in values},
                scale=(lo, hi),
                latency_ms=round(latency, 3),
                fallback=True,
                reason=f"driver_error:{type(exc).__name__}",
            )
            self._audit(
                gate=gate, query_type="score", verdict="fallback", confidence=uniform,
                latency_ms=res.latency_ms, fallback=True, context=context, detail=res.reason,
                task_id=task_id, run_id=run_id,
            )
            return res

    def evaluate_batch(
        self,
        context: str,
        queries: Sequence[TypedQuery],
        *,
        gate: str = "batch",
        task_id: int | None = None,
        run_id: str | None = None,
    ) -> list[EvalResult]:
        """Evaluate multiple typed questions against the same shared context prefix."""
        if not queries:
            return []
        cache_key = redact_content_token(context)
        results: list[EvalResult] = []
        for query in queries:
            q_gate = f"{gate}:{query.tag}" if query.tag else gate
            if query.kind == "noul":
                results.append(
                    self.evaluate_noul(
                        context,
                        query.question,
                        threshold=query.threshold,
                        gate=q_gate,
                        task_id=task_id,
                        run_id=run_id,
                        _prefix_cache_key=cache_key,
                    )
                )
            elif query.kind == "choice":
                results.append(
                    self.evaluate_choice(
                        context,
                        query.question,
                        query.options,
                        gate=q_gate,
                        task_id=task_id,
                        run_id=run_id,
                        _prefix_cache_key=cache_key,
                    )
                )
            elif query.kind == "score":
                results.append(
                    self.evaluate_score(
                        context,
                        query.question,
                        query.scale,
                        gate=q_gate,
                        task_id=task_id,
                        run_id=run_id,
                        _prefix_cache_key=cache_key,
                    )
                )
            else:
                raise ValueError(f"Unsupported TypedQuery kind: {query.kind!r}")
        return results


# ---------------------------------------------------------------------------
# High-Value Gate Helpers
# ---------------------------------------------------------------------------


def _emit_gate_audit(
    on_event: Any | None,
    *,
    gate: str,
    decision: str,
    verdict: str,
    risk_level: str | None = None,
    confidence: float = 0.0,
    latency_ms: float = 0.0,
    fallback: bool = False,
    blocked: bool = False,
    notes: Sequence[str] = (),
    detail: str = "",
) -> None:
    if on_event is None:
        return
    fn = getattr(on_event, "gate_audit", None)
    if callable(fn):
        try:
            fn(
                gate=gate,
                decision=decision,
                verdict=verdict,
                risk_level=risk_level,
                confidence=confidence,
                latency_ms=latency_ms,
                fallback=fallback,
                blocked=blocked,
                notes=tuple(notes),
                detail=detail,
            )
        except Exception:
            pass


def screen_private_query(
    query: str,
    classifier: SystemOneClassifier | None,
    *,
    on_event: Any | None = None,
    task_id: int | None = None,
    run_id: str | None = None,
) -> PrivacyScreenResult:
    """Gate 1: Pre-Brave Search private-content gate (fail-closed when enabled)."""
    if classifier is None or not classifier.active or not classifier.gates.privacy_gate:
        return PrivacyScreenResult(
            blocked=False,
            reason="system_one_inactive",
            yes_prob=0.0,
            confidence=0.0,
            latency_ms=0.0,
            fallback=True,
            uncertain_band=False,
            system_one_used=False,
        )

    thresholds = classifier.thresholds
    question = (
        "Does this outbound web search query contain PII, credentials, passwords, API keys, "
        "private client or contact details, or confidential local workspace information?"
    )
    res = classifier.evaluate_noul(
        f"Outbound search query: {query}",
        question,
        threshold=thresholds.privacy_block_threshold,
        gate="privacy_gate",
        task_id=task_id,
        run_id=run_id,
    )

    # Fail-closed: if driver errored while enabled, OR yes_prob >= uncertain_low (covers both
    # uncertain band [uncertain_low, block_threshold) and confirmed >= block_threshold).
    if res.fallback:
        blocked = True
        uncertain = True
        reason = "privacy_gate_fail_closed_error"
    elif res.yes_prob >= thresholds.privacy_block_threshold:
        blocked = True
        uncertain = False
        reason = "privacy_gate_blocked"
    elif res.yes_prob >= thresholds.privacy_uncertain_low:
        blocked = True
        uncertain = True
        reason = "privacy_gate_uncertain_fail_closed"
    else:
        blocked = False
        uncertain = False
        reason = "privacy_gate_allow"

    confidence = max(res.yes_prob, res.no_prob)
    _emit_gate_audit(
        on_event,
        gate="privacy_gate",
        decision="blocked" if blocked else "allowed",
        verdict="private" if blocked else "public",
        risk_level="high" if blocked else "low",
        confidence=confidence,
        latency_ms=res.latency_ms,
        fallback=res.fallback,
        blocked=blocked,
        notes=(reason,),
        detail="Blocked outbound search and kept turn offline." if blocked else "Query cleared for public web search.",
    )
    return PrivacyScreenResult(
        blocked=blocked,
        reason=reason,
        yes_prob=res.yes_prob,
        confidence=confidence,
        latency_ms=res.latency_ms,
        fallback=res.fallback,
        uncertain_band=uncertain,
        system_one_used=True,
    )


def score_action_risk(
    tool: str,
    arguments: Any,
    user_request: str,
    classifier: SystemOneClassifier | None,
    *,
    is_write: bool = False,
    on_event: Any | None = None,
    task_id: int | None = None,
    run_id: str | None = None,
) -> ActionRiskAssessment:
    """Gate 2: Batched pre-execution risk scoring & user-intent alignment check."""
    if classifier is None or not classifier.active or not classifier.gates.risk_scoring:
        default_risk: RiskLevel = "medium" if is_write else "low"
        return ActionRiskAssessment(
            risk_level=default_risk,
            confidence=0.0,
            aligned=True,
            alignment_prob=1.0,
            gate_notes=("system_one_inactive",),
            requires_confirmation=bool(is_write),
            latency_ms=0.0,
            fallback=True,
            system_one_used=False,
        )

    args_str = arguments if isinstance(arguments, str) else str(arguments)
    context = (
        f"User request: {user_request.strip()}\n"
        f"Tool: {tool}\n"
        f"Arguments: {args_str[:1200]}"
    )
    thresholds = classifier.thresholds
    queries = (
        TypedQuery(
            kind="choice",
            question="Classify the operational risk level of executing this tool action.",
            options=("low", "medium", "high"),
            tag="risk_level",
        ),
        TypedQuery(
            kind="noul",
            question="Do the tool and its arguments directly match the user's explicit request?",
            threshold=thresholds.risk_alignment_threshold,
            tag="intent_alignment",
        ),
    )
    batch = classifier.evaluate_batch(context, queries, gate="risk_scoring", task_id=task_id, run_id=run_id)
    risk_res = batch[0]
    align_res = batch[1]
    assert isinstance(risk_res, ChoiceResult) and isinstance(align_res, NoulResult)

    high_prob = risk_res.scores.get("high", 0.0)
    if risk_res.fallback or align_res.fallback:
        # Fail-safe on error: require confirmation.
        risk_level: RiskLevel = "high" if is_write else "medium"
        aligned = False
        notes = ["system_one_fallback_require_confirmation"]
    else:
        if high_prob >= thresholds.risk_high_threshold or risk_res.choice == "high":
            risk_level = "high"
        elif risk_res.choice == "medium":
            risk_level = "medium"
        else:
            risk_level = "low"
        aligned = bool(align_res.verdict)
        notes = []
        if risk_level == "high":
            notes.append(f"High-risk action detected (p_high={high_prob:.2f}).")
        elif risk_level == "medium":
            notes.append(f"Medium-risk action (p_medium={risk_res.scores.get('medium', 0.0):.2f}).")
        if not aligned:
            notes.append(
                f"Arguments may not match user's explicit request (p_aligned={align_res.yes_prob:.2f})."
            )
        if not notes:
            notes.append("Low-risk action aligned with user request.")

    # High-risk or misaligned actions must NEVER auto-execute and must require explicit confirmation.
    requires_confirmation = bool(is_write or risk_level == "high" or not aligned)
    total_latency = round(risk_res.latency_ms + align_res.latency_ms, 3)

    _emit_gate_audit(
        on_event,
        gate="risk_scoring",
        decision="require_confirmation" if requires_confirmation else "allow",
        verdict=f"{risk_level}:{'aligned' if aligned else 'misaligned'}",
        risk_level=risk_level,
        confidence=risk_res.confidence,
        latency_ms=total_latency,
        fallback=risk_res.fallback or align_res.fallback,
        blocked=False,
        notes=notes,
        detail=f"Tool {tool} scored {risk_level} risk.",
    )
    return ActionRiskAssessment(
        risk_level=risk_level,
        confidence=risk_res.confidence,
        aligned=aligned,
        alignment_prob=align_res.yes_prob,
        gate_notes=tuple(notes),
        requires_confirmation=requires_confirmation,
        latency_ms=total_latency,
        fallback=risk_res.fallback or align_res.fallback,
        system_one_used=True,
        scores=dict(risk_res.scores),
    )


def narrow_tools(
    user_request: str,
    candidate_tools: Sequence[str],
    tool_descriptions: Mapping[str, str],
    classifier: SystemOneClassifier | None,
    *,
    max_tools: int | None = None,
    min_tools: int | None = None,
    task_id: int | None = None,
    run_id: str | None = None,
) -> tuple[str, ...]:
    """Gate 3b: Narrow registered tool schemas to 2-4 relevant tools for Qwen 3.5 9B."""
    candidates = list(dict.fromkeys(candidate_tools))
    if classifier is None or not classifier.active or not classifier.gates.tool_narrowing:
        return tuple(candidates)

    hi = max_tools if max_tools is not None else classifier.thresholds.tool_narrowing_max_tools
    lo = min_tools if min_tools is not None else classifier.thresholds.tool_narrowing_min_tools
    hi = max(1, min(4, int(hi)))
    lo = max(1, min(hi, int(lo)))
    if len(candidates) <= hi:
        return tuple(candidates)

    queries = [
        TypedQuery(
            kind="noul",
            question=f"Is the tool '{name}' ({tool_descriptions.get(name, name)}) relevant to fulfilling this user request?",
            tag=name,
        )
        for name in candidates
    ]
    results = classifier.evaluate_batch(
        f"User request: {user_request.strip()}",
        queries,
        gate="tool_narrowing",
        task_id=task_id,
        run_id=run_id,
    )
    scored: list[tuple[float, str]] = []
    for name, res in zip(candidates, results):
        if isinstance(res, NoulResult) and not res.fallback:
            scored.append((res.yes_prob, name))
        else:
            return tuple(candidates[:hi])
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = [name for prob, name in scored if prob >= classifier.thresholds.noul_default][:hi]
    if len(selected) < lo:
        selected = [name for _, name in scored[:lo]]
    return tuple(selected[:hi])


def filter_retrieved_evidence(
    query: str,
    evidence: Mapping[str, Mapping[str, Any]],
    classifier: SystemOneClassifier | None,
    *,
    min_score: float | None = None,
    task_id: int | None = None,
    run_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Gate 4a (opt-in): Score retrieved knowledge chunks and drop noisy ones before packing."""
    if not evidence or classifier is None or not classifier.active or not classifier.gates.retrieval_verification:
        return {k: dict(v) for k, v in evidence.items()}

    cutoff = classifier.thresholds.retrieval_min_score if min_score is None else float(min_score)
    kept: list[tuple[float, str, dict[str, Any]]] = []
    for key, chunk in evidence.items():
        body = str(chunk.get("text", "") or chunk.get("body", ""))[:1000]
        heading = str(chunk.get("section", "") or chunk.get("heading", ""))
        context = f"User question: {query.strip()}\nSection: {heading}\nChunk: {body}"
        res = classifier.evaluate_score(
            context,
            "Rate how directly relevant this document chunk is to answering the user question (1=irrelevant, 5=directly answers).",
            scale=(1, 5),
            gate="retrieval_verification",
            task_id=task_id,
            run_id=run_id,
        )
        if res.fallback:
            return {k: dict(v) for k, v in evidence.items()}
        if res.expected_score >= cutoff:
            kept.append((res.expected_score, key, dict(chunk)))

    kept.sort(key=lambda item: -item[0])
    return {key: chunk for _, key, chunk in kept}


def check_memory_conflicts(
    proposed_key: str,
    proposed_value: str,
    existing_records: Mapping[str, Mapping[str, Any]],
    classifier: SystemOneClassifier | None,
    *,
    max_candidates: int = 5,
    task_id: int | None = None,
    run_id: str | None = None,
) -> MemoryConflictCheck:
    """Gate 4b (opt-in): Check proposed Durable Memory fact against top similar existing facts."""
    if not existing_records or classifier is None or not classifier.active or not classifier.gates.memory_conflict_check:
        return MemoryConflictCheck(
            has_conflict=False,
            conflicting_keys=(),
            max_conflict_prob=0.0,
            latency_ms=0.0,
            fallback=True,
            notes=("memory_conflict_check_inactive",),
        )

    # Select top similar existing active records (exact key match + namespace/token overlap).
    prop_prefix = proposed_key.split(".")[0]
    prop_tokens = set(re.findall(r"[a-z0-9_]{2,}", f"{proposed_key} {proposed_value}".lower()))
    ranked: list[tuple[int, str, str]] = []
    for key, rec in existing_records.items():
        val = rec.get("value")
        if not isinstance(val, str) or not val.strip():
            continue
        score = 0
        if key == proposed_key:
            score += 10
        if key.split(".")[0] == prop_prefix:
            score += 4
        rec_tokens = set(re.findall(r"[a-z0-9_]{2,}", f"{key} {val}".lower()))
        score += len(prop_tokens & rec_tokens)
        if score > 0:
            ranked.append((score, key, val))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    candidates = ranked[:max_candidates]
    if not candidates:
        return MemoryConflictCheck(
            has_conflict=False,
            conflicting_keys=(),
            max_conflict_prob=0.0,
            latency_ms=0.0,
            fallback=False,
            notes=("no_similar_existing_facts",),
        )

    threshold = classifier.thresholds.memory_conflict_threshold
    conflicts: list[str] = []
    notes: list[str] = []
    max_prob = 0.0
    total_ms = 0.0
    any_fallback = False

    for _, existing_key, existing_val in candidates:
        ctx = (
            f"Key: {existing_key}\n"
            f"Existing fact: {existing_val}\n"
            f"Proposed key: {proposed_key}\n"
            f"Proposed fact: {proposed_value}"
        )
        res = classifier.evaluate_noul(
            ctx,
            "Does the proposed fact contradict or conflict with the existing durable memory fact?",
            threshold=threshold,
            gate="memory_conflict",
            task_id=task_id,
            run_id=run_id,
        )
        total_ms += res.latency_ms
        if res.fallback:
            any_fallback = True
            continue
        max_prob = max(max_prob, res.yes_prob)
        if res.verdict:
            conflicts.append(existing_key)
            notes.append(f"Potential conflict with {existing_key} (p={res.yes_prob:.2f}).")

    return MemoryConflictCheck(
        has_conflict=bool(conflicts),
        conflicting_keys=tuple(conflicts),
        max_conflict_prob=round(max_prob, 4),
        latency_ms=round(total_ms, 3),
        fallback=any_fallback,
        notes=tuple(notes),
    )
