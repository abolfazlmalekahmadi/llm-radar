from __future__ import annotations

import datetime as dt
import re
from typing import Any

# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
# OpenRouter returns prices as decimal strings *per token* (e.g. "0.000002").
# The UI works in USD per 1,000,000 tokens. Everything crossing that boundary
# goes through these helpers so the math lives in exactly one place.

_PER_MILLION = 1_000_000
_VALID_PRICE_KEYS = (
    "prompt",
    "completion",
    "image",
    "image_output",
    "audio",
    "audio_output",
    "input_audio_cache",
    "input_cache_read",
    "input_cache_write",
    "input_cache_write_1h",
    "web_search",
    "internal_reasoning",
    "request",
)


def per_token_to_per_million(value: Any) -> float | None:
    """Convert a per-token price string/number to USD per 1M tokens.

    Rounded to 6 decimal places — the natural unit for USD per 1M tokens (a
    fraction of a cent) — which also keeps history diffs stable against float
    noise. Returns None when the value is missing or not a finite number. Never
    fabricates a number from nothing (spec §2).
    """
    if value is None or value == "":
        return None
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    if n != n or n in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return round(n * _PER_MILLION, 6)


def price_table_per_million(pricing: dict[str, Any] | None) -> dict[str, float]:
    """Project a raw OpenRouter pricing dict into a per-1M USD dict.

    Only keys the API actually returned are included; `overrides` and `discount`
    are passed through untouched so nothing is lost.
    """
    out: dict[str, float] = {}
    if not pricing:
        return out
    for key, raw in pricing.items():
        if key == "overrides":
            continue
        if key == "discount":
            continue
        per_m = per_token_to_per_million(raw)
        if per_m is not None:
            out[key] = per_m
    return out


# ---------------------------------------------------------------------------
# Model names
# ---------------------------------------------------------------------------

_DATE_SUFFIX = re.compile(r"[-_]?(\d{8}|\d{6}|\d{4}-\d{2}-\d{2}|\d{4})$")


def normalize_model_name(name: str) -> str:
    """Lowercase, unify separators, collapse repeats. Used as a matching key."""
    if not name:
        return ""
    s = name.strip().lower()
    s = s.replace("_", "-")
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"-+", "-", s)
    s = s.strip("-")
    return s


def model_family_key(name: str) -> str:
    """normalize_model_name with a trailing version/date suffix removed.

    'DeepSeek V4.1 Flash 1017' -> 'deepseek-v4.1-flash'
    so a dated release still matches its family.
    """
    s = normalize_model_name(name)
    return _DATE_SUFFIX.sub("", s).strip("-")


# ---------------------------------------------------------------------------
# Architecture / capabilities
# ---------------------------------------------------------------------------

_MODALITY_SPLIT = re.compile(r"\s*\+\s*")


def parse_modality(modality: str | None) -> tuple[list[str], list[str]]:
    """'text+image+file+audio+video->text' -> (['text','image',...], ['text'])."""
    if not modality or "->" not in modality:
        return ([], [])
    left, right = modality.split("->", 1)
    inputs = [p for p in _MODALITY_SPLIT.split(left.strip()) if p]
    outputs = [p for p in _MODALITY_SPLIT.split(right.strip()) if p]
    return (inputs, outputs)


def is_free_model(model_id: str, pricing: dict[str, Any] | None = None) -> bool:
    if model_id.endswith(":free"):
        return True
    if pricing:
        prompt = per_token_to_per_million(pricing.get("prompt"))
        completion = per_token_to_per_million(pricing.get("completion"))
        if prompt == 0 and completion == 0:
            return True
    return False


def cap_bool(model: dict[str, Any], param: str) -> bool:
    """True when a model advertises a given supported_parameter."""
    return param in (model.get("supported_parameters") or [])


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def from_epoch(ts: int | None) -> dt.datetime | None:
    if not ts:
        return None
    return dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc)
