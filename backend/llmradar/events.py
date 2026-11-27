"""Deterministic event engine (spec §5).

Turns raw ingest results into Event rows: NEW_MODEL, PRICE_CHANGE,
CONTEXT_CHANGE, MAJOR_NEWS, NORMAL_NEWS. Keyword + rule based for now; the LLM
classifier plugs in here later without changing the callers.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .models import Event, EventSource, Model, ModelHistory, RawItem
from .normalize import now_utc

BIG_LABS = {
    "openai", "anthropic", "google", "deepmind", "meta-llama", "meta", "mistralai",
    "mistral", "x-ai", "xai", "deepseek", "qwen", "moonshotai", "z-ai", "zai",
    "minimax", "nvidia", "microsoft", "amazon", "cohere", "ai21", "allenai",
    "ibm-granite", "tencent", "baidu", "bytedance", "stepfun", "perplexity",
    "inclusionai", "upstage", "liquid", "nousresearch",
}

NEW_MODEL_WORDS = (
    "introducing", "launch", "releas", "announc", "now available", "available now",
    "unveil", "ships", "debut", "معرفی", "رونمایی", "منتشر", "عرضه",
)
MAJOR_WORDS = (
    "acquisition", "acquire", "regulat", "ban", "lawsuit", "billion", "funding",
    "raises", "partnership", "open-source", "open source", "open-weight",
    "open weights", "record", "state-of-the-art", "sota", "benchmark",
    "تصاحب", "قانون", "میلیارد", "سرمایه", "تحریم", "رکورد",
)


def big_lab(provider: str) -> bool:
    return (provider or "").lower() in BIG_LABS


# A model that was already released more than this many days ago is a catalogue
# back-fill (an old model that only just showed up in a source), not a new drop —
# so it must not raise a NEW_MODEL alert (e.g. Kimi K2 0711 appearing today).
NEW_MODEL_MAX_AGE_DAYS = 60


def _is_fresh_release(created: Any) -> bool:
    """True when a model's release is recent (or unknown, which we cannot rule out)."""
    if created is None:
        return True
    if isinstance(created, str):
        raw = created.strip().replace("Z", "+00:00")
        try:
            created = dt.datetime.fromisoformat(raw)
        except ValueError:
            return True
    if not isinstance(created, dt.datetime):
        if isinstance(created, dt.date):
            created = dt.datetime(created.year, created.month, created.day, tzinfo=dt.timezone.utc)
        else:
            return True
    if created.tzinfo is None:
        created = created.replace(tzinfo=dt.timezone.utc)
    age = (now_utc() - created).days
    return age <= NEW_MODEL_MAX_AGE_DAYS


def _pct(old: Any, new: Any) -> float | None:
    try:
        o, n = float(old), float(new)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return (n - o) / o * 100.0


def _exists(session: Session, key: str) -> bool:
    return session.scalars(select(Event.id).where(Event.dedup_key == key)).first() is not None


def _add(
    session: Session, *, type_: str, severity: str, dedup_key: str, model_id: str | None = None,
    title: str = "", summary_fa: str | None = None, summary_en: str | None = None,
    payload: dict[str, Any] | None = None, is_confirmed: bool = True, trust: int = 10,
    source_id: str = "openrouter_models", raw_item_id: int | None = None, url: str | None = None,
    created_at: Any | None = None,
) -> Event | None:
    if _exists(session, dedup_key):
        return None
    ev = Event(
        type=type_, severity=severity, status="CONFIRMED" if is_confirmed else "UNCONFIRMED",
        dedup_key=dedup_key, model_id=model_id, title=title, summary_fa=summary_fa,
        summary_en=summary_en, payload=payload, is_confirmed=is_confirmed, sources_count=1,
        confidence=1.0 if is_confirmed else 0.5, created_at=created_at or now_utc(),
    )
    session.add(ev)
    session.flush()
    session.add(
        EventSource(event_id=ev.id, source_id=source_id, raw_item_id=raw_item_id, url=url,
                    trust=trust, is_primary=True)
    )
    return ev


def _model_summary(m: Model) -> str:
    pm = m.pricing_per_million or {}
    bits = [f'{m.provider} released "{m.canonical_name}".']
    if m.context_length:
        bits.append(f"context: {m.context_length:,} tokens")
    if pm.get("prompt") is not None or pm.get("completion") is not None:
        bits.append(f"pricing ${pm.get('prompt', '?')} / ${pm.get('completion', '?')} per 1M")
    caps = m.supported_parameters or []
    cap_words = [c for c in ("tools", "reasoning", "structured_outputs") if c in caps]
    if cap_words:
        bits.append("capabilities: " + ", ".join(cap_words))
    return " ".join(bits)


def generate_new_model_events(session: Session, model_ids: Iterable[str], alert: bool = True) -> list[Event]:
    if not alert:
        return []
    out: list[Event] = []
    for mid in model_ids:
        m = session.get(Model, mid)
        if m is None:
            continue
        if not _is_fresh_release(m.created):
            continue  # an old model that only just entered the catalogue
        if big_lab(m.provider) or m.is_open_weight:
            sev = "CRITICAL"
        elif (m.context_length or 0) >= 200_000:
            sev = "MAJOR"
        else:
            sev = "NORMAL"
        payload = {
            "model_id": mid, "name": m.canonical_name, "provider": m.provider,
            "context_length": m.context_length, "pricing_per_million": m.pricing_per_million or {},
            "is_free": m.is_free, "is_open_weight": m.is_open_weight,
            "capabilities": [c for c in ("tools", "reasoning", "structured_outputs") if c in (m.supported_parameters or [])],
        }
        ev = _add(
            session, type_="NEW_MODEL", severity=sev, dedup_key=f"NEW_MODEL:{mid}", model_id=mid,
            title=f"New model: {m.canonical_name}", summary_en=_model_summary(m), payload=payload,
        )
        if ev:
            out.append(ev)
    session.flush()
    return out


def generate_history_events(session: Session, history: Iterable[ModelHistory]) -> list[Event]:
    out: list[Event] = []
    for h in history:
        m = session.get(Model, h.model_id)
        name = m.canonical_name if m else h.model_id
        if h.field.startswith("pricing."):
            if h.new_value is None:
                continue
            pct = _pct(h.old_value, h.new_value)
            sev = "MAJOR" if (pct is not None and abs(pct) >= 25) else "NORMAL"
            key = f"PRICE_CHANGE:{h.model_id}:{h.field}:{h.new_value}"
            fld = h.field.replace("pricing.", "")
            direction = "up" if (pct or 0) >= 0 else "down"
            summary = (
                f"{fld}: ${h.old_value} → ${h.new_value} "
                + (f"({direction} {abs(pct):.1f}%)" if pct is not None else "")
            )
            ev = _add(
                session, type_="PRICE_CHANGE", severity=sev, dedup_key=key, model_id=h.model_id,
                title=f"Price change: {name}",
                summary_en=summary,
                payload={"model_id": h.model_id, "field": h.field, "old": h.old_value, "new": h.new_value,
                         "percent": pct, "name": name, "provider": m.provider if m else None},
            )
            if ev:
                out.append(ev)
        elif h.field == "context_length":
            key = f"CONTEXT_CHANGE:{h.model_id}:{h.new_value}"
            ev = _add(
                session, type_="CONTEXT_CHANGE", severity="NORMAL", dedup_key=key, model_id=h.model_id,
                title=f"Context change: {name}",
                summary_en=f"{h.old_value} → {h.new_value} tokens",
                payload={"model_id": h.model_id, "old": h.old_value, "new": h.new_value, "name": name},
            )
            if ev:
                out.append(ev)
        elif h.field == "active" and h.new_value is False:
            ev = _add(
                session, type_="MODEL_REMOVED", severity="MAJOR", dedup_key=f"MODEL_REMOVED:{h.model_id}",
                model_id=h.model_id, title=f"Model removed: {name}",
                summary_en="Removed from the OpenRouter catalogue.",
                payload={"model_id": h.model_id, "name": name},
            )
            if ev:
                out.append(ev)
    session.flush()
    return out


def generate_news_events(session: Session, raw_items: Iterable[RawItem]) -> list[Event]:
    out: list[Event] = []
    for ri in raw_items:
        text = f"{ri.title or ''} {ri.summary or ''}".lower()
        is_model = any(k in text for k in NEW_MODEL_WORDS)
        is_major = any(k in text for k in MAJOR_WORDS)
        if is_model or is_major:
            type_, sev = "MAJOR_NEWS", "MAJOR"
        else:
            type_, sev = "NORMAL_NEWS", "NORMAL"
        key = f"NEWS:{ri.external_id or ri.content_hash}"
        ev = _add(
            session, type_=type_, severity=sev, dedup_key=key, title=ri.title or "News",
            summary_fa=(ri.summary or "")[:500] or None,
            payload={"url": ri.url, "source": ri.source_id,
                     "published_at": ri.published_at.isoformat() if ri.published_at else None},
            is_confirmed=False, trust=7, source_id=ri.source_id, raw_item_id=ri.id, url=ri.url,
            created_at=ri.published_at,
        )
        if ev:
            out.append(ev)
    session.flush()
    return out


def is_bootstrapped(session: Session) -> bool:
    """True once the catalogue already had models before this run."""
    return (session.scalar(select(func.count()).select_from(Model)) or 0) > 0


# Leaderboard orgs we treat as "famous" for signal purposes.
KNOWN_ORGS = {
    "openai", "anthropic", "google", "google deepmind", "meta", "deepseek",
    "alibaba cloud / qwen team", "qwen", "mistral ai", "xai", "z.ai", "zhipu ai",
    "moonshot ai", "minimax", "nvidia", "microsoft", "amazon", "cohere", "baidu",
    "tencent", "bytedance", "inclusionai", "upstage", "ibm", "ai21 labs", "allenai",
}


def _org_known(org: str | None) -> bool:
    return (org or "").strip().lower() in KNOWN_ORGS


def generate_leaderboard_events(session: Session, changes: Iterable[dict[str, Any]]) -> list[Event]:
    """Rank #1 change or a jump of >= 3 places (spec §5)."""
    out: list[Event] = []
    for c in changes:
        prev, new = c.get("prev_rank"), c.get("new_rank")
        if not prev or not new or prev == new:
            continue
        delta = prev - new
        if new == 1 and prev != 1:
            sev, title = "CRITICAL", f"Leaderboard #1: {c['name']}"
        elif abs(delta) >= 3:
            sev, title = "MAJOR", f"Ranking jump: {c['name']}"
        else:
            continue
        direction = "up" if delta > 0 else "down"
        ev = _add(
            session, type_="LEADERBOARD_SHIFT", severity=sev,
            dedup_key=f"LEADERBOARD_SHIFT:{c['model_key']}:{new}", title=title,
            summary_en=f"moved {direction} from #{prev} to #{new} · index {c.get('index_general')}",
            payload={
                "model_key": c["model_key"], "name": c["name"], "organization": c.get("organization"),
                "prev_rank": prev, "new_rank": new, "index_general": c.get("index_general"),
                "is_open_weight": c.get("is_open_weight"),
            },
            is_confirmed=True, trust=8, source_id="llm_stats_leaderboard",
        )
        if ev:
            out.append(ev)
    session.flush()
    return out


def generate_board_new_model_events(session: Session, entries: Iterable[dict[str, Any]]) -> list[Event]:
    """A brand-new board row from a famous org, an open-weight drop, or a dark-horse lab."""
    out: list[Event] = []
    for e in entries:
        dark = bool(e.get("dark_horse"))
        if not (e.get("is_open_weight") or _org_known(e.get("organization")) or dark):
            continue
        # A back-filled old model is not a new drop (dark horses we always surface).
        if not dark and not _is_fresh_release(e.get("release_date")):
            continue
        rank = e.get("rank_overall")
        tag = "open-weight" if e.get("is_open_weight") else "proprietary"
        if dark:
            sev = "CRITICAL" if (rank or 9999) <= 10 else "MAJOR"
            title = f"Dark horse: {e['name']}"
            summary = f"{tag} · unknown lab «{e.get('organization') or '?'}» · llm-stats #{rank} · index {e.get('index_general')}"
        else:
            sev = "MAJOR"
            title = f"New model (leaderboard signal): {e['name']}"
            summary = f"{tag} · {e.get('organization') or '?'} · index {e.get('index_general')}"
        ev = _add(
            session, type_="NEW_MODEL", severity=sev,
            dedup_key=f"NEW_MODEL_SIGNAL:{e['model_key']}",
            title=title,
            summary_en=summary,
            payload={
                "model_key": e["model_key"], "name": e["name"], "organization": e.get("organization"),
                "license": e.get("license"), "is_open_weight": e.get("is_open_weight"),
                "index_general": e.get("index_general"), "rank_overall": rank,
                "params": e.get("params"), "dark_horse": dark, "unconfirmed": True, "from": "llm-stats",
            },
            is_confirmed=False, trust=8, source_id="llm_stats_leaderboard",
        )
        if ev:
            out.append(ev)
    session.flush()
    return out
