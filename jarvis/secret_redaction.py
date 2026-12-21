"""Shared secret, PII, and local-path regexes and redaction helpers."""

from __future__ import annotations

import re

PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*?-----END [A-Z0-9 ]+-----",
    re.IGNORECASE,
)

# Common credential/token formats used across trace capture, skill error scrubbing,
# and LoRA behavior dataset filtering.
SECRET_VALUE_RE = re.compile(
    r"(?:-----BEGIN [A-Z0-9 ]+-----"
    r"|\bgh[pousr]_[A-Za-z0-9_]{10,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{10,}"
    r"|\bglpat-[A-Za-z0-9_-]{10,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bsk-[A-Za-z0-9_-]{10,}"
    r"|\bpk_(?:live|test)_[A-Za-z0-9_-]{10,}"
    r"|\bxox[abprs]-[A-Za-z0-9_-]{8,}"
    r"|\bAIza[0-9A-Za-z_-]{20,}"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?"
    r"|\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"
    r"|\bBasic\s+[A-Za-z0-9+/=]{8,})",
    re.IGNORECASE,
)

# Slightly stricter secret detector (also catches shorter GitHub/GitLab prefixes and
# credential-bearing URLs such as https://user:pass@host) for dataset safety checks.
SECRET_DATASET_RE = re.compile(
    r"(?:-----BEGIN [A-Z0-9 ]+-----"
    r"|\bgh[pousr]_[A-Za-z0-9_]{8,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{8,}"
    r"|\bglpat-[A-Za-z0-9_-]{8,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bsk-[A-Za-z0-9_-]{10,}"
    r"|\bpk_(?:live|test)_[A-Za-z0-9_-]{10,}"
    r"|\bxox[abprs]-[A-Za-z0-9_-]{8,}"
    r"|\bAIza[0-9A-Za-z_-]{20,}"
    r"|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?:\.[A-Za-z0-9_-]*)?"
    r"|\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"
    r"|\bBasic\s+[A-Za-z0-9+/=]{8,}"
    r"|[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s/@]+@)",
    re.IGNORECASE,
)

KV_SECRET_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret[_-]?key|"
    r"client[_-]?secret|private[_-]?key|password|passwd|pwd|token|secret|authorization|"
    r"cookie|session[_-]?id|app[_-]?password)\s*[:=]\s*[\"']?[^\s\"'`,;]+[\"']?",
    re.IGNORECASE,
)

KV_SECRET_MIN3_RE = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|secret[_-]?key|"
    r"client[_-]?secret|private[_-]?key|password|passwd|pwd|token|secret|authorization|"
    r"cookie|session[_-]?id|app[_-]?password)\s*[:=]\s*[\"']?[^\s\"'`,;]{3,}[\"']?",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(r"(?<!\w)([\w.+-]+)@([\w.-]+\.[A-Za-z]{2,})\b")
URL_RE = re.compile(r"(?:https?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+)", re.IGNORECASE)
WIN_PATH_RE = re.compile(r"(?:\b[A-Za-z]:\\[^\s\"'`,;]+|\\\\[^\s\"'`,;]+)")
UNIX_PATH_RE = re.compile(
    r"(?<!\w)(?:~|\.\.?)/[^\s\"'`,;]+|(?<!\w)/(?:Users|home|etc|var|tmp|mnt|opt|root|workspace)/[^\s\"'`,;]+"
)
LOCAL_PATH_RE = re.compile(
    r"(?:\b[A-Za-z]:[\\/][^\s\"'`,;]+"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"'`,;]+"
    r"|(?<!\w)/(?:Users|home|etc|var|tmp|mnt|opt|root|workspace|Volumes)/[^\s\"'`,;]+"
    r"|(?<!\w)~/[^\s\"'`,;]+"
    r"|%(?:USERPROFILE|APPDATA|LOCALAPPDATA|HOMEDRIVE|HOMEPATH)%)",
    re.IGNORECASE,
)


def scrub_sensitive_text(text: str, *, include_pii_and_paths: bool = False) -> str:
    """Replace secrets (and optionally URLs, emails, and local paths) with placeholders."""
    cleaned = PEM_BLOCK_RE.sub("<secret>", text)
    cleaned = SECRET_VALUE_RE.sub("<secret>", cleaned)
    cleaned = KV_SECRET_RE.sub(lambda m: f"{m.group(1).lower()}=<secret>", cleaned)
    if include_pii_and_paths:
        cleaned = URL_RE.sub("<url>", cleaned)
        cleaned = EMAIL_RE.sub("<email>", cleaned)
        cleaned = WIN_PATH_RE.sub("<path>", cleaned)
        cleaned = UNIX_PATH_RE.sub("<path>", cleaned)
    return cleaned
