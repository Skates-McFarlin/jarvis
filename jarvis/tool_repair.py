"""Deterministic repair of small syntax and type slips in model-written tool proposals.

A proposal is parsed strictly first. If that fails it gets one repair pass with no model call, and the result must
pass the same strict parser and Pydantic schema. Only slips with a single reading are repaired. Duplicate keys,
unterminated strings, unclosed brackets, several values, unknown fields and out-of-range values still fail.

Used only for model output. Arguments the user supplies and frames from MCP servers stay strict.
"""

import json
import re
from types import NoneType, UnionType
from typing import Annotated, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from .tool_schema import ENVELOPE, ENVELOPE_MODELS, TOOLS, ToolError, parse_envelope, strict_json, validate_arguments

MAX_CHARS = 65536
THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
WORD = re.compile(r"[A-Za-z0-9_.+-]+")
NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WORDS = {"true": "true", "false": "false", "null": "null", "True": "true", "False": "false", "None": "null"}
CLOSERS = {"{": "}", "[": "]"}


def _string(text, start):
    """Re-encode one quoted string as JSON. Returns (token, end), or None when it has no single reading."""
    quote, index, parts = text[start], start + 1, []
    stray = control_escape = False
    while index < len(text):
        char = text[index]
        if char == quote:
            # In "C:\Users\notes", \n may be a newline or part of the path, so a mix is refused.
            return None if stray and control_escape else ('"' + "".join(parts) + '"', index + 1)
        if char == "\\":
            following = text[index + 1:index + 2]
            if following in {'"', "\\", "/"}:
                parts.append(char + following)
                index += 2
            elif following == "'":
                parts.append("'")
                index += 2
            elif following in set("bfnrt") or re.match(r"u[0-9a-fA-F]{4}", text[index + 1:index + 6]):
                control_escape = True
                parts.append(char + following)
                index += 2
            else:
                stray = True
                parts.append("\\\\")
                index += 1
            continue
        parts.append(json.dumps(char)[1:-1] if char == '"' or char < " " else char)
        index += 1
    return None


def normalize_json(raw):
    """Rewrite near-JSON as JSON text, or return None when the slip is not one this module repairs.

    Handles a single leading <think>...</think> block, a code fence, trailing commas, single quotes, unquoted keys,
    Python literals, raw line breaks and stray backslashes in strings, and extra closing brackets at the end.
    Unclosed brackets mean the text may have been cut off, and closing them would run the call with the missing
    fields at their defaults, so they are refused.
    """
    if len(raw) > MAX_CHARS:
        return None
    text = raw.strip().removeprefix("\ufeff").strip()
    thought = THINK.match(text)
    if thought:
        text = text[thought.end():]
    fenced = FENCE.fullmatch(text)
    if fenced:
        text = fenced[1]
    out, stack, last, index = [], [], None, 0
    while index < len(text):
        char = text[index]
        if char in " \t\r\n":
            index += 1
            continue
        if out and not stack:
            # The value is complete: only surplus closing brackets may follow.
            if char not in "}]":
                return None
            index += 1
            continue
        if char in "}]":
            if not stack or CLOSERS[stack[-1]] != char or last == "colon":
                return None
            if last == "comma":
                out.pop()
            stack.pop()
            token, last, index = char, "value", index + 1
        elif char in ",:":
            if last != "value":
                return None
            token, last, index = char, "comma" if char == "," else "colon", index + 1
        elif last == "value":
            return None
        elif char in "{[":
            stack.append(char)
            token, last, index = char, "open", index + 1
        elif char in "\"'":
            found = _string(text, index)
            if found is None:
                return None
            token, index = found
            last = "value"
        else:
            word = WORD.match(text, index)
            if word is None:
                return None
            token, index = word[0], word.end()
            if (stack and stack[-1] == "{" and last in {"open", "comma"} and KEY.fullmatch(token)
                    and text[index:].lstrip().startswith(":")):
                token = f'"{token}"'
            elif token in WORDS:
                token = WORDS[token]
            elif not NUMBER.fullmatch(token):
                return None
            last = "value"
        out.append(token)
    return None if stack else "".join(out) or None


def load(raw):
    """Parse strictly, then once more after repair. Raises the strict parser's error when repair does not help."""
    try:
        return strict_json(raw)
    except ToolError:
        fixed = normalize_json(raw)
        if fixed is None:
            raise
        return strict_json(fixed)


def coerce(expected, value):
    """Fix unambiguous type slips for a schema annotation. Anything else is returned unchanged for Pydantic to judge."""
    origin = get_origin(expected)
    if origin is Annotated:
        return coerce(get_args(expected)[0], value)
    if origin in {Union, UnionType}:
        options = [option for option in get_args(expected) if option is not NoneType]
        return value if value is None or len(options) != 1 else coerce(options[0], value)
    if origin is Literal:
        if isinstance(value, str) and value not in get_args(expected):
            matches = [option for option in get_args(expected)
                       if isinstance(option, str) and option == value.strip().lower()]
            return matches[0] if matches else value
        return value
    if origin is list:
        item = get_args(expected)[0]
        if get_origin(get_args(item)[0] if get_origin(item) is Annotated else item) is list:
            return value  # Wrapping would guess where one command ends and the next begins.
        if isinstance(value, str):
            text = value.strip()
            nested = _nested(text, "[", list)
            value = [] if not text else [value] if nested is None else nested
        elif isinstance(value, dict):
            value = [value]
        return [coerce(item, entry) for entry in value] if isinstance(value, list) else value
    if isinstance(expected, type) and issubclass(expected, BaseModel):
        if value is None and not expected.model_fields:
            return {}
        if isinstance(value, str):
            nested = _nested(value.strip(), "{", dict)
            value = value if nested is None else nested
        if not isinstance(value, dict):
            return value
        result = {}
        for key, entry in value.items():
            field = expected.model_fields.get(key)
            if field is None:
                result[key] = entry
            elif entry is None and not field.is_required() and NoneType not in get_args(field.annotation):
                continue  # null for an optional field means its default.
            else:
                result[key] = coerce(field.annotation, entry)
        return result
    if expected is int:
        if isinstance(value, str) and re.fullmatch(r"\s*-?[0-9]{1,9}\s*", value):
            return int(value)
        if isinstance(value, float) and value.is_integer():
            return int(value)
    if expected is bool and isinstance(value, str):
        return {"true": True, "false": False}.get(value.strip().lower(), value)
    return value


def _nested(text, opener, kind):
    """Decode a list or object that the model wrote as a JSON string, or return None."""
    if not text.startswith(opener):
        return None
    try:
        value = load(text)
    except ToolError:
        return None
    return value if isinstance(value, kind) else None


def heal_arguments(name, raw):
    """Return (validated arguments, whether a repair was needed) for a model-written call to a known tool."""
    try:
        return validate_arguments(name, raw), False
    except ToolError as exc:
        original = exc
    schema = TOOLS[name].schema
    try:
        return schema.model_validate(coerce(schema, load(raw))), True
    except (ToolError, ValidationError):
        raise original from None


def heal_envelope(raw):
    """Return (validated envelope, whether a repair was needed) for a model-written action envelope."""
    try:
        return parse_envelope(raw), False
    except ToolError as exc:
        original = exc
    try:
        value = load(raw)
        if isinstance(value, dict) and isinstance(value.get("action"), str):
            model = ENVELOPE_MODELS.get(value["action"].strip().lower())
            if model is not None:
                value = coerce(model, value)
        return ENVELOPE.validate_python(value), True
    except (ToolError, ValidationError):
        raise original from None
