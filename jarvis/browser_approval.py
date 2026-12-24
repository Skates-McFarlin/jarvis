"""Which browser actions need the user's approval, and how far one approval reaches."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

# A click on one of these can spend money, send something or remove it, so no earlier approval covers it.
CONSEQUENCE = re.compile(
    r"\b(?:buy|order|pay|payment|purchase|check\s?out|subscribe|donate|bid|book|reserve|rent|transfer|withdraw|deposit|"
    r"trade|sell|send|submit|post|publish|share|reply|confirm|accept|agree|approve|authori[sz]e|allow|sign|apply|"
    r"delete|remove|erase|cancel|close account|deactivate|unsubscribe|upgrade|renew|place|"
    r"acheter|commander|payer|envoyer|supprimer|comprar|pagar|enviar|eliminar|kaufen|bestellen|bezahlen|senden|löschen)\b",
    re.I)
SECRET_FIELD = re.compile(r"pass(?:word|code)|card|cvc|cvv|security code|iban|account number|routing|ssn|pin\b|otp", re.I)


def _parts(url: Any):
    try:
        parts = urlsplit(str(url or "").strip())
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return None
    return (parts, host, port) if parts.scheme in {"http", "https"} and host else None


def site_of(url: Any) -> str:
    """The host, and the port when it is not the usual one. Empty when the address is not a web page."""
    found = _parts(url)
    if found is None:
        return ""
    _, host, port = found
    return host if port in (None, 80, 443) else f"{host}:{port}"


def origin_of(url: Any) -> str:
    """The origin as the browser writes it."""
    found = _parts(url)
    if found is None:
        return ""
    parts, host, port = found
    host = f"[{host}]" if ":" in host else host
    usual = 443 if parts.scheme == "https" else 80
    return f"{parts.scheme}://{host}" + ("" if port in (None, usual) else f":{port}")


def is_local(url: Any) -> bool:
    """True for a page served from this computer."""
    found = _parts(url)
    return found is not None and (found[1] in {"localhost", "127.0.0.1", "::1"} or found[1].endswith(".localhost"))


def named_by_user(url: str, request: str) -> bool:
    """True when the user wrote this exact address, so opening it carries nothing they did not choose."""
    wanted = str(url).strip().rstrip("/")
    written = {word.strip("<>()[]\"'`,;.!?").rstrip("/") for word in str(request).split()}
    return bool(wanted) and wanted in written


def click_rule(target: dict[str, Any]) -> str:
    """The always-allow rule for a click, or empty when this click must be asked about every time."""
    site, label = site_of(target.get("url")), str(target.get("label") or "").strip()
    if not site or not label or CONSEQUENCE.search(label):
        return ""
    if str(target.get("type") or "").lower() == "submit" and not is_local(target.get("url")):
        return ""
    return f"browser_click:{site}"


def type_rule(target: dict[str, Any], selector: str) -> str:
    """The always-allow rule for typing, or empty for a field that holds a secret or cannot be identified."""
    site = site_of(target.get("url"))
    field = f"{selector} {target.get('label') or ''} {target.get('type') or ''}"
    return f"browser_type:{site}" if site and target.get("tag") and not SECRET_FIELD.search(field) else ""


def visible_tabs(listed: dict[str, Any]) -> dict[str, Any]:
    """The tab list for the model. Titles and addresses of other sites can hold private details, so they are left out."""
    tabs = [tab if is_local(tab.get("url")) else
            {"id": tab.get("id"), "site": site_of(tab.get("url")), "active": bool(tab.get("active"))}
            for tab in listed.get("tabs") or () if isinstance(tab, dict)]
    return {**listed, "tabs": tabs}
