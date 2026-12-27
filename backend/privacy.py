"""Keeps the computer's own file paths (and the user name in them) out of anything sent to an online
AI, and out of messages shown about dropped files and folders.

Files dropped on the window are read from disk by their full paths, but only their names, or their
place inside the dropped folder ("project/src/app.py"), are stored and shown. As a last check, every
request to an online AI (NVIDIA) goes through `clean_request`, which replaces paths like
/Users/harsh/Library/... or C:\\Users\\harsh\\... with "~" before the request leaves the computer."""
import json
import os
import re
import tempfile

import httpx

_HOME = os.path.expanduser("~")
_TEMP = os.path.realpath(tempfile.gettempdir())

# home folders (macOS, Linux, Windows) and macOS's per-user temporary folders
_PATTERNS = [
    (re.compile(r"\b[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\\/\s\"'<>:]+", re.IGNORECASE), "~"),
    (re.compile(r"(?<![\w.-])(?:/private)?/var/folders/[^/\s\"'<>]+/[^/\s\"'<>]+(?:/[TC](?=/|\b))?"), "<temp>"),
    (re.compile(r"(?<![\w.-])/(?:Users|home)/[^/\s\"'<>:]+"), "~"),   # not part of a web address
]


def hide_paths(text: str) -> str:
    """The text with this computer's file paths shortened to "~/..." (user name left out)."""
    if not text or not isinstance(text, str):
        return text
    for exact, short in ((_TEMP, "<temp>"), (_HOME, "~")):
        if exact and len(exact) > 8 and exact in text:     # not "/tmp" or "/root"
            text = text.replace(exact, short)
    for pattern, short in _PATTERNS:
        text = pattern.sub(short, text)
    return text


def _looks_like_data(s: str) -> bool:
    """Pictures sent as base64 (they can contain "/Users/" by chance, and must not be changed)."""
    return s.startswith("data:") or (len(s) > 512 and not any(c in s[:512] for c in " \n\t"))


def _clean(value):
    if isinstance(value, str):
        return value if _looks_like_data(value) else hide_paths(value)
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    return value


def clean_body(raw: bytes) -> bytes:
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw
    cleaned = _clean(data)
    return raw if cleaned == data else json.dumps(cleaned, ensure_ascii=False).encode("utf-8")


def clean_request(request: httpx.Request) -> None:
    """httpx request hook for online AI services: JSON bodies are cleaned of file paths first.
    (A hook, not a transport, so proxies set up on the computer keep working.)"""
    if "json" not in request.headers.get("content-type", ""):
        return
    raw = request.read()
    body = clean_body(raw)
    if body is not raw:
        request.stream = httpx.ByteStream(body)
        request._content = body
        request.headers["Content-Length"] = str(len(body))
