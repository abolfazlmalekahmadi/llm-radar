"""English → Persian translation of news, cached on disk.

The news sources are English; the Metis Radar UI is Persian-first. This module translates
headlines/summaries with the configured OpenAI-compatible chat gateway, batches the
requests, and caches every translation by a hash of the source text so we never pay for
the same string twice. A missing/failing gateway just leaves the English text in place.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .config import get_settings
from .logging_setup import get_logger

log = get_logger("llmradar.translate")

TARGET = "fa"
BATCH = 6  # strings per request — small so a slow gateway still answers in time
CONCURRENCY = 4  # batches in flight
_SYSTEM = (
    "You are a precise news translator. Translate each string in the JSON array into "
    "natural, fluent Persian (فارسی). Keep model/brand names, product names, numbers, URLs and "
    "code exactly as they are (do not translate proper nouns like GPT-5, Claude, Gemini, H100). "
    "Return ONLY a JSON array of the same length, one Persian string per input. No commentary, no markdown."
)


def _hash(text: str) -> str:
    return hashlib.sha1((TARGET + ":" + text).encode("utf-8")).hexdigest()


def cache_path(settings: Any = None) -> Path:
    return Path((settings or get_settings()).translate_cache_file)


def load_cache(settings: Any = None, path: Path | str | None = None) -> dict[str, str]:
    p = Path(path) if path else cache_path(settings)
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cache(cache: dict[str, str], path: Path | str | None = None, settings: Any = None) -> Path:
    p = Path(path) if path else cache_path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False)
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return p


def translate_cached(
    texts: list[str | None], settings: Any = None, path: Path | str | None = None
) -> list[str | None]:
    """Return the cached Persian for each text (None when unknown). No network."""
    cache = load_cache(settings, path)
    return [cache.get(_hash(t)) if t else None for t in texts]


def fa(text: str | None, cache: dict[str, str] | None = None) -> str | None:
    """Cached Persian for a single string (None if not translated yet)."""
    if not text:
        return None
    c = cache if cache is not None else load_cache()
    return c.get(_hash(text))


def _parse_array(content: str) -> list[str]:
    s = (content or "").strip()
    if not s:
        return []
    a = s.find("[")
    b = s.rfind("]")
    if a >= 0 and b > a:
        s = s[a : b + 1]
    try:
        data = json.loads(s)
        return [str(x) for x in data] if isinstance(data, list) else []
    except ValueError:
        return []


async def translate_batch(
    texts: list[str | None],
    *,
    settings: Any = None,
    cache_file: Path | str | None = None,
) -> list[str | None]:
    """Translate any uncached texts, persist them, and return the full result list."""
    settings = settings or get_settings()
    cache = load_cache(settings, cache_file)
    out: list[str | None] = []
    todo: list[str] = []
    todo_at: list[int] = []
    for i, t in enumerate(texts):
        if not t or not t.strip():
            out.append(None)
            continue
        hit = cache.get(_hash(t))
        if hit:
            out.append(hit)
        else:
            out.append(None)
            todo.append(t)
            todo_at.append(i)
    if not todo:
        return out

    base = (settings.chat_base_url or "").rstrip("/")
    key = settings.chat_api_key
    model = settings.chat_model
    if not (base and key and model):
        log.info("translate: no chat endpoint configured; leaving %d strings in English", len(todo))
        return out

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    # Translation needs a much longer per-request budget than the crawler's 30s default,
    # and a few batches in flight keep a slow gateway from stalling the whole pass.
    timeout = max(float(getattr(settings, "chat_timeout", 120) or 120), 180.0)
    sem = asyncio.Semaphore(CONCURRENCY)

    async with httpx.AsyncClient(timeout=timeout) as client:

        async def _one(start: int, chunk: list[str]) -> None:
            payload = {
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": json.dumps(chunk, ensure_ascii=False)},
                ],
            }
            async with sem:
                try:
                    resp = await client.post(
                        f"{base}/chat/completions", json=payload, headers=headers
                    )
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
                    log.warning("translate: batch failed: %s", exc)
                    return
            fa = _parse_array(content)
            if len(fa) != len(chunk):
                log.warning("translate: got %d translations for %d strings", len(fa), len(chunk))
            for j, src in enumerate(chunk):
                if j < len(fa) and fa[j].strip():
                    cache[_hash(src)] = fa[j].strip()
                    out[todo_at[start + j]] = fa[j].strip()
            save_cache(cache, cache_file, settings)

        await asyncio.gather(
            *(_one(start, todo[start : start + BATCH]) for start in range(0, len(todo), BATCH))
        )
    return out


async def translate_recent_news(
    session: Any, *, settings: Any = None, limit: int | None = None
) -> dict[str, int]:
    """Translate the newest news titles+summaries that aren't cached yet."""
    from sqlalchemy import func, select

    from .models import RawItem, Source

    settings = settings or get_settings()
    limit = limit or getattr(settings, "translate_batch", 40)
    rows = session.execute(
        select(RawItem.title, RawItem.summary)
        .join(Source, Source.id == RawItem.source_id)
        .where(Source.category.in_(["news", "official", "community", "hubs"]))
        .order_by(func.coalesce(RawItem.published_at, RawItem.first_seen_at).desc())
        .limit(limit)
    ).all()
    texts: list[str | None] = []
    for title, summary in rows:
        texts.extend([title, summary])
    before = len(load_cache(settings))
    await translate_batch(texts, settings=settings)
    after = len(load_cache(settings))
    return {"considered": len([t for t in texts if t]), "new": max(0, after - before)}
