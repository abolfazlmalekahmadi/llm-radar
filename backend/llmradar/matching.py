"""Match OpenRouter model names to llm-stats leaderboard rows (fuzzy, tolerant).

OpenRouter says "Anthropic: Claude Opus 5.5"; llm-stats says "Claude Opus 5.5".
We compare provider-stripped, punctuation-free keys, with a family key that also
drops a trailing version/date so dated variants still match.
"""

from __future__ import annotations

import re
from typing import Any

_PAREN = re.compile(r"\(.*?\)")
_NOISE = re.compile(r"\b(preview|free|beta|latest|instruct|chat|reasoning|thinking|high|low)\b")
_NONALNUM = re.compile(r"[^a-z0-9]+")
_DATE = re.compile(r"\d{6,8}$")


def _strip_provider(name: str) -> str:
    s = (name or "").lower()
    if ":" in s:
        s = s.split(":", 1)[1]
    elif "/" in s:
        s = s.split("/", 1)[1]
    return s


def _clean(name: str) -> str:
    s = _strip_provider(name)
    s = _PAREN.sub(" ", s)
    s = _NOISE.sub(" ", s)
    return s


def key_full(name: str) -> str:
    return _NONALNUM.sub("", _clean(name))


def key_family(name: str) -> str:
    return _NONALNUM.sub("", _DATE.sub(" ", _clean(name).strip()))


def build_index(entries: list[Any]) -> dict[str, Any]:
    """Map both keys of every leaderboard entry to the entry (best index wins)."""
    index: dict[str, Any] = {}
    for e in entries:
        for k in (key_full(getattr(e, "name", "")), key_family(getattr(e, "name", ""))):
            if not k:
                continue
            cur = index.get(k)
            if cur is None or (getattr(e, "index_general", None) or 0) > (getattr(cur, "index_general", None) or 0):
                index[k] = e
    return index


def match(name: str, index: dict[str, Any]) -> Any:
    for k in (key_full(name), key_family(name)):
        if k and k in index:
            return index[k]
    return None


def importance_tier(rank: int | None) -> int:
    """0=unknown, 1=notable, 2=strong, 3=top-of-the-board."""
    if not rank:
        return 0
    if rank <= 3:
        return 3
    if rank <= 10:
        return 2
    if rank <= 30:
        return 1
    return 0
