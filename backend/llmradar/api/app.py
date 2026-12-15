from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .. import chat as advisor
from .. import gpu as gpu_catalog
from .. import gpu_live
from .. import translate as translator
from ..config import get_settings
from ..db import get_db, get_sessionmaker
from ..families import family_of
from ..logging_setup import get_logger, setup_logging
from ..matching import build_index, importance_tier, match
from ..models import Event, LeaderboardEntry, Model, ModelEndpoint, ModelHistory, RawItem, Source
from ..normalize import price_table_per_million
from .docs_limits import FREE_TIER_NOTE

log = get_logger("llmradar.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
LB_SOURCE = "llm_stats_leaderboard"
FAMOUS_FAMILIES = {"ChatGPT", "Claude", "Gemini", "Grok", "Llama", "DeepSeek", "Qwen", "Z.ai / Kimi", "Mistral"}


def _importance(rank: int | None, fam: str, is_open_weight: bool | None) -> int:
    t = importance_tier(rank)
    if t == 0 and (is_open_weight or fam in FAMOUS_FAMILIES):
        t = 1
    return t


def _lb_domains(e: LeaderboardEntry | None) -> dict[str, float]:
    """Per-domain indices for a leaderboard row, keyed without the 'index_' prefix."""
    idx = (e.indices if e else None) or {}
    return {
        k[len("index_"):]: round(float(v), 2)
        for k, v in idx.items()
        if k.startswith("index_") and isinstance(v, (int, float))
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    log.info("LLM Radar API starting")
    yield
    log.info("LLM Radar API stopping")


app = FastAPI(title="LLM Radar API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


# ---------------------------------------------------------------------------
# serializers
# ---------------------------------------------------------------------------


def _iso(v: Any) -> Any:
    return v.isoformat() if isinstance(v, dt.datetime) else v


def _elo(m: Model) -> float | None:
    b = m.benchmarks or {}
    best = None
    for arr in b.values():
        if isinstance(arr, list):
            for item in arr:
                if isinstance(item, dict) and isinstance(item.get("elo"), (int, float)):
                    best = item["elo"] if best is None else max(best, item["elo"])
    return best


def serialize_model(m: Model, *, full: bool = False) -> dict[str, Any]:
    caps = m.supported_parameters or []
    out: dict[str, Any] = {
        "id": m.id,
        "name": m.canonical_name,
        "provider": m.provider,
        "openrouter_id": m.openrouter_id,
        "canonical_slug": m.canonical_slug,
        "created": _iso(m.created),
        "first_seen_at": _iso(m.first_seen_at),
        "last_seen_at": _iso(m.last_seen_at),
        "context_length": m.context_length,
        "max_completion_tokens": m.max_completion_tokens,
        "is_free": m.is_free,
        "is_open_weight": m.is_open_weight,
        "active": m.active,
        "modality": m.modality,
        "input_modalities": m.input_modalities,
        "output_modalities": m.output_modalities,
        "expiration_date": m.expiration_date,
        "knowledge_cutoff": m.knowledge_cutoff,
        "hugging_face_id": m.hugging_face_id,
        "pricing_per_million": m.pricing_per_million or price_table_per_million(m.pricing),
        "capabilities": {
            "tools": "tools" in caps,
            "reasoning": "reasoning" in caps,
            "structured_outputs": "structured_outputs" in caps,
            "response_format": "response_format" in caps,
            "supported_parameters": caps,
        },
    }
    if full:
        out.update(
            {
                "description": m.description,
                "tokenizer": m.tokenizer,
                "instruct_type": m.instruct_type,
                "is_moderated": m.is_moderated,
                "top_provider": m.top_provider,
                "reasoning": m.reasoning,
                "benchmarks": m.benchmarks,
                "alias_target": m.alias_target,
                "default_parameters": m.default_parameters,
                "supported_voices": m.supported_voices,
                "architecture": m.architecture_raw,
                "pricing": m.pricing,
                "raw_payload": m.raw_payload,
                "endpoints": [serialize_endpoint(e) for e in m.endpoints],
                "free_tier_note": FREE_TIER_NOTE if m.is_free else None,
            }
        )
    return out


def serialize_endpoint(e: ModelEndpoint) -> dict[str, Any]:
    return {
        "name": e.endpoint_name,
        "provider_name": e.provider_name,
        "tag": e.tag,
        "service_tier": e.service_tier,
        "quantization": e.quantization,
        "context_length": e.context_length,
        "max_completion_tokens": e.max_completion_tokens,
        "max_prompt_tokens": e.max_prompt_tokens,
        "pricing_per_million": e.pricing_per_million or price_table_per_million(e.pricing),
        "pricing": e.pricing,
        "discount": e.discount,
        "status": e.status,
        "uptime_last_5m": e.uptime_last_5m,
        "uptime_last_30m": e.uptime_last_30m,
        "uptime_last_1d": e.uptime_last_1d,
        "latency_last_30m": e.latency_last_30m,
        "throughput_last_30m": e.throughput_last_30m,
        "supported_parameters": e.supported_parameters,
        "supports_tool_choice": e.supports_tool_choice,
        "supports_implicit_caching": e.supports_implicit_caching,
    }


def _norm_name(s: str | None) -> str:
    """Lowercase letters+digits only, so 'DeepSeek-V4.1-Flash-1214' == 'deepseek v4.1 flash 1214'."""
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def annotate_new_model_events(session: Session, rows: list[Event]) -> dict[int, dict[str, Any]]:
    """Tell the UI whether a NEW_MODEL event is in our catalogue and whether its weights are out.

    The radars plot catalogue rows (OpenRouter); a model that only exists as a leaderboard or
    Hugging Face signal never appears there. These flags let the sidebar say why: "not on
    OpenRouter yet" or "weights not released yet", instead of looking like a radar bug.
    """
    targets = [e for e in rows if e.type == "NEW_MODEL"]
    if not targets:
        return {}
    catalog = session.execute(
        select(Model.id, Model.canonical_name, Model.hugging_face_id).where(Model.active.is_(True))
    ).all()
    names = []
    for e in targets:
        p = e.payload or {}
        nm = p.get("name") or p.get("model_key") or e.title
        if nm and len(_norm_name(nm)) >= 6:
            names.append(nm)
    hf_urls: list[str] = []
    if names:
        # Exact-ish lookup: 14k HF rows exist, so never take an arbitrary slice of them.
        pats = [RawItem.url.ilike(f"%{n}%") for n in names[:30]]
        hf_urls = [
            u for (u,) in session.execute(
                select(RawItem.url).where(RawItem.url.ilike("%huggingface.co%")).where(or_(*pats))
            ).all() if u
        ]
    out: dict[int, dict[str, Any]] = {}
    for e in targets:
        p = e.payload or {}
        needle = _norm_name(p.get("model_key") or p.get("name") or e.title)
        if len(needle) < 6:
            continue
        hit = None
        for mid, name, hf_id in catalog:
            hay = _norm_name(name) + "|" + _norm_name(hf_id)
            if needle in hay or _norm_name(mid) == needle:
                hit = mid
                break
        cands = [u for u in hf_urls if needle in _norm_name(u)]
        hf_url = min(cands, key=len) if cands else None  # the base repo, not a GGUF fork
        out[e.id] = {"in_catalog": hit is not None, "catalog_id": hit, "hf_url": hf_url}
    return out


def serialize_event(e: Event) -> dict[str, Any]:
    return {
        "id": e.id, "type": e.type, "severity": e.severity, "status": e.status,
        "title": e.title, "summary_fa": e.summary_fa, "summary_en": e.summary_en,
        "model_id": e.model_id, "confidence": e.confidence, "sources_count": e.sources_count,
        "payload": e.payload, "created_at": _iso(e.created_at),
        "sources": [
            {"source_id": s.source_id, "url": s.url, "trust": s.trust, "is_primary": s.is_primary}
            for s in e.sources
        ],
    }


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health(session: Session = Depends(get_db)) -> dict[str, Any]:
    return {
        "status": "ok",
        "models": session.scalar(select(func.count()).select_from(Model)) or 0,
        "sources": session.scalar(select(func.count()).select_from(Source)) or 0,
    }


@app.get("/api/v1/stats")
def stats(session: Session = Depends(get_db)) -> dict[str, Any]:
    return {
        "models": session.scalar(select(func.count()).select_from(Model)) or 0,
        "active_models": session.scalar(select(func.count()).select_from(Model).where(Model.active.is_(True))) or 0,
        "free_models": session.scalar(select(func.count()).select_from(Model).where(Model.is_free.is_(True))) or 0,
        "endpoints": session.scalar(select(func.count()).select_from(ModelEndpoint)) or 0,
        "history_rows": session.scalar(select(func.count()).select_from(ModelHistory)) or 0,
        "events": session.scalar(select(func.count()).select_from(Event)) or 0,
        "critical_events": session.scalar(
            select(func.count()).select_from(Event).where(Event.severity == "CRITICAL")
        ) or 0,
        "sources": session.scalar(select(func.count()).select_from(Source)) or 0,
        "leaderboard_entries": session.scalar(
            select(func.count()).select_from(LeaderboardEntry)
        ) or 0,
        "open_weight_models": session.scalar(
            select(func.count()).select_from(LeaderboardEntry).where(LeaderboardEntry.is_open_weight.is_(True))
        ) or 0,
        "unhealthy_sources": session.scalar(
            select(func.count()).select_from(Source).where(Source.healthy.is_(False))
        ) or 0,
    }


@app.get("/api/v1/overview")
def overview(session: Session = Depends(get_db)) -> dict[str, Any]:
    last_event = session.scalar(select(func.max(Event.created_at)))
    last_fetch = session.scalar(select(func.max(Source.last_success_at)))
    return {
        "stats": stats(session),
        "last_event_at": _iso(last_event),
        "last_fetch_at": _iso(last_fetch),
        "generated_at": _iso(dt.datetime.now(dt.timezone.utc)),
    }


@app.get("/api/v1/models")
def list_models(
    session: Session = Depends(get_db),
    provider: str | None = None,
    q: str | None = None,
    free: bool | None = None,
    open_weight: bool | None = None,
    active: bool = True,
    sort: str = Query("created", pattern="^(created|context|name|prompt_price)$"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    stmt = select(Model)
    if active:
        stmt = stmt.where(Model.active.is_(True))
    if provider:
        stmt = stmt.where(Model.provider == provider)
    if free is not None:
        stmt = stmt.where(Model.is_free.is_(free))
    if open_weight is not None:
        stmt = stmt.where(Model.is_open_weight.is_(open_weight))
    if q:
        like = f"%{q.lower()}%"
        stmt = stmt.where(func.lower(Model.canonical_name).like(like) | func.lower(Model.id).like(like))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    order = {
        "created": Model.created.desc(),
        "context": Model.context_length.desc(),
        "name": Model.canonical_name.asc(),
        "prompt_price": Model.canonical_name.asc(),
    }[sort]
    rows = session.scalars(stmt.order_by(order).limit(limit).offset(offset)).all()
    return {"total": total, "count": len(rows), "items": [serialize_model(m) for m in rows]}


def signal_models(session: Session, days: int = 120, limit: int = 40) -> list[dict[str, Any]]:
    """NEW_MODEL signals that are not in the catalogue yet, shaped like radar items.

    The radars plot catalogue rows only, so a model that exists just as a leaderboard or
    Hugging Face signal would silently vanish from them. These come back flagged
    ``signal: True`` (plus ``hf_url``) so the UI can draw a hollow dot instead of hiding it.
    """
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    rows = session.scalars(
        select(Event)
        .where(Event.type == "NEW_MODEL", Event.created_at >= cutoff)
        .order_by(Event.created_at.desc())
        .limit(200)
    ).all()
    flags = annotate_new_model_events(session, list(rows))
    out: dict[str, dict[str, Any]] = {}
    for e in rows:
        f = flags.get(e.id) or {}
        if f.get("in_catalog"):
            continue
        p = e.payload or {}
        name = p.get("name") or p.get("model_key")
        key = _norm_name(name)
        if not key or key in out:
            continue
        org = p.get("organization") or p.get("provider") or "signal"
        fam, color = family_of(org)
        rank = p.get("rank_overall")
        out[key] = {
            "id": f"signal:{p.get('model_key') or key}", "name": name, "provider": org,
            "family": fam, "family_color": color,
            "context_length": p.get("context_length"),
            "created": _iso(e.created_at), "discovered": _iso(e.created_at),
            "announced": _iso(e.created_at),
            "prompt": None, "completion": None, "is_free": False,
            "is_open_weight": p.get("is_open_weight"),
            "lb_rank": rank, "lb_index": p.get("index_general"),
            "lb_params": p.get("params"), "lb_org": org, "lb_license": p.get("license"),
            "importance": _importance(rank, fam, p.get("is_open_weight")),
            "signal": True, "hf_url": f.get("hf_url"),
        }
    return list(out.values())[:limit]


@app.get("/api/v1/radar")
def radar(session: Session = Depends(get_db), limit: int = Query(400, ge=1, le=1000)) -> dict[str, Any]:
    """Compact model list for the radar/galaxy visualisations."""
    rows = session.scalars(
        select(Model).where(Model.active.is_(True)).order_by(Model.created.desc()).limit(limit)
    ).all()
    lb_entries = session.scalars(
        select(LeaderboardEntry).where(LeaderboardEntry.source_id == LB_SOURCE)
    ).all()
    lb_index = build_index(lb_entries)
    ann_rows = session.execute(
        select(Event.model_id, func.max(Event.created_at))
        .where(Event.type == "NEW_MODEL", Event.model_id.is_not(None))
        .group_by(Event.model_id)
    ).all()
    announced = {mid: ts for mid, ts in ann_rows}
    items = []
    for m in rows:
        pm = m.pricing_per_million or {}
        fam, color = family_of(m.provider)
        alias = m.alias_target if isinstance(m.alias_target, dict) else None
        alias_name = (alias or {}).get("name")
        e = match(m.canonical_name, lb_index) or (match(alias_name, lb_index) if alias_name else None)
        lb_rank = e.rank_overall if e else None
        arch = m.architecture_raw or {}
        items.append({
            "id": m.id, "name": m.canonical_name, "provider": m.provider,
            "family": fam, "family_color": color,
            "context_length": m.context_length, "created": _iso(m.created),
            "discovered": _iso(m.first_seen_at), "announced": _iso(announced.get(m.id)),
            "prompt": pm.get("prompt"), "completion": pm.get("completion"),
            "is_free": m.is_free, "is_open_weight": m.is_open_weight,
            "score": _elo(m), "modality": m.modality,
            "supported_parameters": m.supported_parameters,
            "alias_of": alias_name, "arch": arch,
            "tokenizer": m.tokenizer or arch.get("tokenizer"),
            "instruct_type": m.instruct_type or arch.get("instruct_type"),
            "knowledge_cutoff": m.knowledge_cutoff, "max_out": m.max_completion_tokens,
            "hugging_face_id": m.hugging_face_id,
            "lb_rank": lb_rank, "lb_index": e.index_general if e else None,
            "lb_open": e.is_open_weight if e else None,
            "lb_params": e.params if e else None,
            "lb_org": e.organization if e else None, "lb_license": e.license if e else None,
            "lb_domains": _lb_domains(e),
            "importance": _importance(lb_rank, fam, m.is_open_weight),
        })
    providers = sorted({i["provider"] for i in items if i["provider"]})
    families = sorted({i["family"] for i in items})
    # Signals (not in the catalogue yet) ride along as hollow dots instead of disappearing.
    items.extend(signal_models(session))
    return {"count": len(items), "providers": providers, "families": families, "items": items}


@app.get("/api/v1/ticker")
def ticker(session: Session = Depends(get_db), limit: int = Query(60, ge=1, le=200)) -> dict[str, Any]:
    """Recent price changes for the bottom ticker (spec §6c)."""
    rows = session.scalars(
        select(ModelHistory)
        .where(ModelHistory.field.like("pricing.%"))
        .order_by(ModelHistory.changed_at.desc())
        .limit(limit)
    ).all()
    items = []
    for h in rows:
        old, new = h.old_value, h.new_value
        pct = None
        try:
            if old is not None and float(old) != 0:
                pct = (float(new) - float(old)) / float(old) * 100.0
        except (TypeError, ValueError):
            pct = None
        m = session.get(Model, h.model_id)
        items.append({
            "model_id": h.model_id, "name": m.canonical_name if m else h.model_id,
            "provider": m.provider if m else None, "field": h.field.replace("pricing.", ""),
            "old": old, "new": new, "percent": pct, "changed_at": _iso(h.changed_at),
        })
    return {"count": len(items), "items": items}


@app.get("/api/v1/events")
def list_events(
    session: Session = Depends(get_db),
    severity: str | None = None,
    type: str | None = None,
    important: bool = False,
    limit: int = Query(60, ge=1, le=500),
) -> dict[str, Any]:
    stmt = select(Event)
    if severity:
        stmt = stmt.where(Event.severity == severity)
    if type:
        stmt = stmt.where(Event.type == type)
    if important:
        stmt = stmt.where(
            or_(
                Event.severity.in_(["CRITICAL", "MAJOR"]),
                Event.type.in_(["NEW_MODEL", "PRICE_CHANGE", "CONTEXT_CHANGE", "MODEL_REMOVED"]),
            )
        )
    rows = session.scalars(stmt.order_by(Event.created_at.desc(), Event.id.desc()).limit(limit)).all()
    signals = annotate_new_model_events(session, list(rows))
    items = []
    for e in rows:
        d = serialize_event(e)
        if e.id in signals:
            d.update(signals[e.id])
        items.append(d)
    return {"count": len(rows), "items": items}


@app.get("/api/v1/news")
def list_news(
    session: Session = Depends(get_db),
    category: str | None = None,
    limit: int = Query(40, ge=1, le=200),
) -> dict[str, Any]:
    stmt = (
        select(RawItem, Source)
        .join(Source, Source.id == RawItem.source_id)
        .where(Source.category.in_(["news", "official", "community", "hubs"]))
    )
    if category:
        stmt = stmt.where(Source.category == category)
    stmt = stmt.order_by(func.coalesce(RawItem.published_at, RawItem.first_seen_at).desc()).limit(limit)
    tc = translator.load_cache()
    items = []
    for ri, src in session.execute(stmt).all():
        items.append({
            "source_id": ri.source_id, "category": src.category, "title": ri.title,
            "title_fa": translator.fa(ri.title, tc),
            "url": ri.url, "summary": ri.summary,
            "summary_fa": translator.fa(ri.summary, tc),
            "published_at": _iso(ri.published_at),
            "first_seen_at": _iso(ri.first_seen_at),
        })
    return {"count": len(items), "items": items}


_MONTHS = ["january", "february", "march", "april", "may", "june",
           "july", "august", "september", "october", "november", "december"]
_UPCOMING_WORDS = (
    "coming", "upcoming", "will launch", "to launch", "expected to", "expects to",
    "plans to release", "planned for", "scheduled for", "release date", "release on",
    "teases", "teaser", "rumor", "rumour", "reportedly", "next week", "next month",
    "tomorrow", "will be released", "unveil", "announc", "arriving",
)
_MODEL_WORDS = (
    "model", "llm", "gpt", "claude", "gemini", "grok", "llama", "qwen", "deepseek",
    "mistral", "kimi", "glm", "phi", "gemma", "opus", "sonnet", "haiku",
    "open-source", "open source", "weights", "checkpoint", "parameter", "multimodal",
    "ai lab", "openai", "anthropic", "deepmind", "meta ai", "xai", "reasoning",
)


def _month_idx(name: str) -> int | None:
    n = (name or "").strip().lower()[:3]
    for i, m in enumerate(_MONTHS, start=1):
        if m.startswith(n):
            return i
    return None


def _extract_date(text: str) -> tuple[str | None, str | None]:
    """Best-effort: pull a release date out of a headline. Returns (iso, matched_text)."""
    t = text or ""
    today = dt.date.today()
    m = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", t)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat(), m.group(0)
        except ValueError:
            pass
    mp = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
          r"aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
    m = re.search(rf"\b({mp})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(20\d{{2}}))?\b", t, re.I)
    if m and _month_idx(m.group(1)):
        y = int(m.group(3)) if m.group(3) else today.year
        try:
            return dt.date(y, _month_idx(m.group(1)), int(m.group(2))).isoformat(), m.group(0)
        except ValueError:
            pass
    m = re.search(rf"\b(\d{{1,2}})\s+({mp})\.?(?:,?\s*(20\d{{2}}))?\b", t, re.I)
    if m and _month_idx(m.group(2)):
        y = int(m.group(3)) if m.group(3) else today.year
        try:
            return dt.date(y, _month_idx(m.group(2)), int(m.group(1))).isoformat(), m.group(0)
        except ValueError:
            pass
    m = re.search(r"\bin\s+(\d{1,2})\s+(day|week|month)s?\b", t, re.I)
    if m:
        n, unit = int(m.group(1)), m.group(2).lower()
        return (today + dt.timedelta(days=n * {"day": 1, "week": 7, "month": 30}[unit])).isoformat(), m.group(0)
    for pat, add, label in ((r"\btomorrow\b", 1, "tomorrow"), (r"\bnext week\b", 7, "next week"), (r"\bnext month\b", 30, "next month")):
        if re.search(pat, t, re.I):
            return (today + dt.timedelta(days=add)).isoformat(), label
    return None, None


_SCOUT_EXCLUDE = {
    "openrouter_models", "openrouter_endpoints", "openrouter_rankings", "hf_new_models", "hf_trending",
    "models_dev", "litellm_prices", "together_models", "modelscope", "replicate_explore",
    "gh_llamacpp", "gh_vllm", "gh_ollama", "gh_transformers",
}
_RELEASE_WORDS = (
    "released", "release", "launch", "launched", "now available", "available now", "open-sourced",
    "open sourced", "open weights", "open-weight", "weights released", "dropped", "shipped",
    "is here", "goes live", "rolled out", "introduc", "unveil", "now live", "publicly available",
)
_RUMOR_WORDS = ("leak", "leaked", "rumor", "rumour", "reportedly", "allegedly", "spotted", "circulating", "teaser")
_OPEN_WORDS = (
    "open-source", "open source", "open-sourced", "open sourced", "open weights", "open-weight",
    "apache 2", "apache-2", "mit license", "gguf", "weights released", "released the weights",
    "released its weights", "the weights are", "weights are now", "hugging face", "huggingface",
    "on ollama", "safetensors", "checkpoints released",
)
_FAMILY_RE = re.compile(
    r"\b(gpt[-\s]?\d[\w.]*|claude[\s-][a-z0-9.]{2,12}|gemini[\s-]\d[\w.]*|grok[\s-]?\d?[\w.]*|"
    r"llama[\s-]?\d[\w.]*|qwen[\d.]*|deepseek[\w.\-]*|mistral[\s-]?[a-z]*[\d.]*|kimi[\s-]?k?[\d.]*|"
    r"glm[\s-]?\d[\w.]*|phi[\s-]?\d[\w.]*|gemma[\s-]?\d[\w.]*|minimax[\w.\-]*|ernie[\s-][\w.]*|"
    r"doubao[\w.\-]*|hunyuan[\w.\-]*|falcon[\d.\-]*|command[\s-]r[\w.]*|nova[\s-][a-z]+|granite[\s-]?[\d.]*|"
    r"olmo[\d.\-]*|nemotron[\w.\-]*|reka[\w.\-]*|aya[\s-]?[\w.]*|ling[\s-]?\d[\w.]*|step[\s-]?\d[\w.]*)\b",
    re.I,
)
_PARAM_RE = re.compile(r"(?<![\$\w.])(\d{1,4}(?:\.\d+)?)\s?[Bb](?![a-zA-Z])")
_SCOUT_DENY = re.compile(r"\b(llm-[a-z]+|roundup|panel|dashboard|benchmark suite|weekly)\b", re.I)


def _scout_scan(session: Session, days: int, limit: int) -> list[dict[str, Any]]:
    """Read *every* source (news, official blogs, reddit/HN) and surface model signals,
    independently of llm-stats — so we can get ahead of the leaderboard."""
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    stmt = (
        select(RawItem, Source)
        .join(Source, Source.id == RawItem.source_id)
        .where(Source.category.in_(["news", "official", "community", "hubs"]))
        .where(func.coalesce(RawItem.published_at, RawItem.first_seen_at) >= since)
        .order_by(func.coalesce(RawItem.published_at, RawItem.first_seen_at).desc())
        .limit(1500)
    )
    found: dict[str, dict[str, Any]] = {}
    now = dt.datetime.now(dt.timezone.utc)
    for ri, src in session.execute(stmt).all():
        if ri.source_id in _SCOUT_EXCLUDE:
            continue
        title = (ri.title or "").strip()
        if not title or title.lower().endswith("snapshot"):
            continue
        text = f"{title} {ri.summary or ''}"
        low = text.lower()
        if _SCOUT_DENY.search(title):
            continue
        fam_t = _FAMILY_RE.search(title)
        param_t = _PARAM_RE.search(title)
        param = param_t or _PARAM_RE.search(text)
        rel = any(w in low for w in _RELEASE_WORDS)
        up = any(w in low for w in _UPCOMING_WORDS)
        rum = any(w in low for w in _RUMOR_WORDS)
        ow = any(w in low for w in _OPEN_WORDS)
        # the model must be the *subject*: named in the title (or a size like "80B")
        if not (fam_t or param_t):
            continue
        if not (rel or up or rum):
            continue
        kind = "upcoming" if (up and not rel) else ("rumor" if (rum and not rel) else "released")
        iso, when = _extract_date(text)
        model = fam_t.group(0).strip() if fam_t else None
        params = None
        if param:
            try:
                params = float(param.group(1)) * 1e9
            except ValueError:
                params = None
        pub = ri.published_at or ri.first_seen_at
        if pub and pub.tzinfo is None:
            pub = pub.replace(tzinfo=dt.timezone.utc)
        age_days = max(0.0, (now - pub).total_seconds() / 86400) if pub else 30.0
        score = float(src.trust) + 4 + (2.5 if rel else 0) + (2.5 if up else 0) + (1 if rum else 0)
        score += max(0.0, 14 - age_days) * 0.35
        if iso:
            score += 1.5
        if param_t:
            score += 1.5
        if ow:
            score += 1.5  # an open-weight drop is what we most want to catch first
        key = (model or title[:48]).lower()
        if key in found and found[key]["score"] >= score:
            continue
        found[key] = {
            "kind": kind, "title": title, "url": ri.url, "source_id": ri.source_id, "trust": src.trust,
            "date": iso, "date_text": when, "model": model,
            "params": params, "open_weight": ow, "score": round(score, 2), "published_at": _iso(pub),
        }
    out = sorted(found.values(), key=lambda x: x["score"], reverse=True)
    return out[:limit]


@app.get("/api/v1/scout")
def scout(
    session: Session = Depends(get_db),
    days: int = Query(21, ge=1, le=365),
    limit: int = Query(30, ge=1, le=100),
) -> dict[str, Any]:
    """Early-warning feed across every source: released / upcoming / rumored models."""
    items = _scout_scan(session, days, limit)
    return {"count": len(items), "items": items}


@app.get("/api/v1/upcoming")
def list_upcoming(
    session: Session = Depends(get_db),
    limit: int = Query(12, ge=1, le=50),
    days: int = Query(60, ge=1, le=365),
) -> dict[str, Any]:
    """Announcements that look like a model is *coming* (with a date if we can find one)."""
    items = [x for x in _scout_scan(session, days, max(limit * 3, 30)) if x["kind"] == "upcoming"]
    return {"count": len(items[:limit]), "items": items[:limit]}


# --- Radar Advisor (agentic chat) ----------------------------------------- #
class ChatConfigIn(BaseModel):
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


class ChatIn(BaseModel):
    messages: list[dict[str, Any]]
    config: ChatConfigIn | None = None


class ChatModelsIn(BaseModel):
    config: ChatConfigIn | None = None


@app.get("/api/v1/chat/config")
def chat_config() -> dict[str, Any]:
    """Whether the server has a default advisor endpoint.

    The endpoint URL, model id and key are intentionally never returned: they may point at
    private infrastructure. Callers only learn *that* a default exists and use it implicitly.
    """
    s = get_settings()
    return {
        "has_default": bool(s.chat_base_url and s.chat_model),
        "has_key": bool(s.chat_api_key),
    }


@app.post("/api/v1/chat/models")
def chat_models(body: ChatModelsIn | None = None) -> dict[str, Any]:
    """List the model ids the configured (or overridden) endpoint offers."""
    cfg = body.config.model_dump() if (body and body.config) else None
    try:
        return {"models": advisor.list_endpoint_models(cfg)}
    except advisor.ChatError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/v1/chat")
def chat_route(body: ChatIn, session: Session = Depends(get_db)) -> dict[str, Any]:
    """Ask the Radar Advisor which model to switch to."""
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages is required")
    cfg = body.config.model_dump() if body.config else None
    signals = None
    try:
        sig = _scout_scan(session, 21, 12)
        if sig:
            signals = "; ".join(
                f"{x.get('model') or x['title'][:36]} ({x['kind']})" for x in sig[:12]
            )
    except Exception:  # signals are a bonus; never block the answer
        signals = None
    try:
        return advisor.run_chat(session, body.messages, cfg, signals=signals)
    except advisor.ChatError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/v1/chat/watch")
def chat_watch(
    name: str = Query(..., min_length=1),
    days: int = Query(14, ge=1, le=3650),
    min_gain: float = Query(1.0, ge=0),
    limit: int = Query(8, ge=1, le=30),
    domain: str | None = Query(None),
    open_weight: bool | None = Query(None),
    session: Session = Depends(get_db),
) -> dict[str, Any]:
    """Deterministic 'anything better than my model lately?' — powers the Advisor's Watch.

    domain (reasoning, math, code, ...) watches a single skill; open_weight=true watches only
    open-weight/open-source models.
    """
    rows = advisor._catalogue(session)
    return advisor.better_than(
        rows, name, since_days=days, min_gain=min_gain, limit=limit,
        domain=domain, open_weight=open_weight,
    )


@app.get("/api/v1/models/{model_id:path}/history")
def get_model_history(
    model_id: str,
    session: Session = Depends(get_db),
    field: str | None = None,
    limit: int = Query(200, ge=1, le=1000),
) -> dict[str, Any]:
    stmt = select(ModelHistory).where(ModelHistory.model_id == model_id)
    if field:
        stmt = stmt.where(ModelHistory.field == field)
    rows = session.scalars(stmt.order_by(ModelHistory.changed_at.desc()).limit(limit)).all()
    return {
        "model_id": model_id,
        "count": len(rows),
        "items": [
            {"field": r.field, "old": r.old_value, "new": r.new_value, "changed_at": _iso(r.changed_at)}
            for r in rows
        ],
    }


@app.get("/api/v1/models/{model_id:path}")
def get_model(model_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    m = session.get(Model, model_id)
    if m is None:
        raise HTTPException(status_code=404, detail=f"model {model_id!r} not found")
    data = serialize_model(m, full=True)
    # Enrich with llm-stats specs (params, index, rank, license) — resolving aliases.
    entries = session.scalars(
        select(LeaderboardEntry).where(LeaderboardEntry.source_id == LB_SOURCE)
    ).all()
    lb_index = build_index(entries)
    alias = m.alias_target if isinstance(m.alias_target, dict) else None
    names = [m.canonical_name] + ([alias["name"]] if alias and alias.get("name") else [])
    e = None
    for n in names:
        e = match(n, lb_index)
        if e is not None:
            break
    if e is not None:
        data["leaderboard"] = {
            "name": e.name, "organization": e.organization, "license": e.license,
            "params": e.params, "context": e.context, "release_date": e.release_date,
            "index_general": e.index_general, "rank_overall": e.rank_overall,
            "is_open_weight": e.is_open_weight, "indices": _lb_domains(e),
        }
    return data


@app.get("/api/v1/sources")
def list_sources(session: Session = Depends(get_db)) -> dict[str, Any]:
    rows = session.scalars(select(Source).order_by(Source.category, Source.id)).all()
    return {
        "count": len(rows),
        "items": [
            {
                "id": s.id, "category": s.category, "url": s.url, "method": s.method,
                "interval": s.interval, "trust": s.trust, "enabled": s.enabled,
                "healthy": s.healthy, "consecutive_failures": s.consecutive_failures,
                "last_success_at": _iso(s.last_success_at), "last_error": s.last_error, "note": s.note,
            }
            for s in rows
        ],
    }


@app.get("/api/v1/gpu")
def gpu_rentals(
    q: str | None = Query(None, description="free-text over provider/GPU/region/notes"),
    gpu: str | None = Query(None, description="GPU name substring, e.g. H100"),
    category: str | None = Query(None),
    max_price: float | None = Query(None, ge=0, description="max $/GPU-hour"),
    eu: bool | None = Query(None, description="only EU-domiciled providers"),
    on_demand: bool | None = Query(None, description="only rentable right now"),
    priced_only: bool = Query(False),
    sort: str = Query("price", pattern="^(price|gpu|provider|vram|flops)$"),
) -> dict[str, Any]:
    """GPU rental offers (H100/H200/B200 family) with specs, hourly price and sources.

    A curated, source-linked snapshot — see ``gpu_catalog.yaml``. Not crawled live.
    """
    return gpu_catalog.list_offers(
        q=q, gpu=gpu, category=category, max_price=max_price,
        eu=eu, on_demand=on_demand, priced_only=priced_only, sort=sort,
    )


_gpu_refresh_lock = asyncio.Lock()


@app.post("/api/v1/gpu/refresh")
async def gpu_refresh() -> dict[str, Any]:
    """Fetch live GPU prices (Shadeform API, configured scrapes, ...) and update the cache."""
    if _gpu_refresh_lock.locked():
        raise HTTPException(status_code=409, detail="a GPU refresh is already running")
    async with _gpu_refresh_lock:
        try:
            return await gpu_live.refresh()
        except Exception as exc:  # noqa: BLE001 — surface as a clean API error
            raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/v1/leaderboard")
def leaderboard(
    session: Session = Depends(get_db),
    source_id: str = "llm_stats_leaderboard",
    open_weight: bool | None = None,
    organization: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    stmt = select(LeaderboardEntry).where(LeaderboardEntry.source_id == source_id)
    if open_weight is not None:
        stmt = stmt.where(LeaderboardEntry.is_open_weight.is_(open_weight))
    if organization:
        stmt = stmt.where(func.lower(LeaderboardEntry.organization).like(f"%{organization.lower()}%"))
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = session.scalars(
        stmt.order_by(LeaderboardEntry.index_general.desc()).limit(limit).offset(offset)
    ).all()
    return {
        "total": total,
        "count": len(rows),
        "items": [
            {
                "model_key": e.model_key, "name": e.name, "organization": e.organization,
                "license": e.license, "is_open_weight": e.is_open_weight, "params": e.params,
                "context": e.context, "release_date": e.release_date,
                "input_price": e.input_price, "output_price": e.output_price,
                "throughput": e.throughput, "latency": e.latency,
                "index_general": e.index_general, "rank_overall": e.rank_overall,
                "prev_rank_overall": e.prev_rank_overall,
                "scores": e.scores, "indices": e.indices,
                "family": family_of(e.organization)[0], "family_color": family_of(e.organization)[1],
                "snapshot_at": _iso(e.snapshot_at),
            }
            for e in rows
        ],
    }


@app.get("/api/v1/leaderboard/summary")
def leaderboard_summary(session: Session = Depends(get_db),
                        source_id: str = "llm_stats_leaderboard") -> dict[str, Any]:
    total = session.scalar(
        select(func.count()).select_from(LeaderboardEntry).where(LeaderboardEntry.source_id == source_id)
    ) or 0
    ow = session.scalar(
        select(func.count()).select_from(LeaderboardEntry).where(
            LeaderboardEntry.source_id == source_id, LeaderboardEntry.is_open_weight.is_(True)
        )
    ) or 0
    top = session.scalars(
        select(LeaderboardEntry).where(LeaderboardEntry.source_id == source_id)
        .order_by(LeaderboardEntry.index_general.desc()).limit(10)
    ).all()
    top_open = session.scalars(
        select(LeaderboardEntry).where(
            LeaderboardEntry.source_id == source_id, LeaderboardEntry.is_open_weight.is_(True)
        ).order_by(LeaderboardEntry.index_general.desc()).limit(10)
    ).all()

    def brief(e: LeaderboardEntry) -> dict[str, Any]:
        return {"name": e.name, "organization": e.organization, "license": e.license,
                "index_general": e.index_general, "params": e.params}

    return {"total": total, "open_weight": ow,
            "top_overall": [brief(e) for e in top], "top_open_weight": [brief(e) for e in top_open]}


@app.get("/api/v1/whats-new")
def whats_new(session: Session = Depends(get_db), hours: int = Query(48, ge=1, le=8760)) -> dict[str, Any]:
    """The 'what's new' strip: recently released models + recent open-weight board rows."""
    now = dt.datetime.now(dt.timezone.utc)
    cut = now - dt.timedelta(hours=hours)
    rows = session.scalars(
        select(Model).where(Model.active.is_(True), Model.created >= cut).order_by(Model.created.desc()).limit(50)
    ).all()
    models = []
    lb_index = build_index(session.scalars(
        select(LeaderboardEntry).where(LeaderboardEntry.source_id == LB_SOURCE)
    ).all())
    for m in rows:
        pm = m.pricing_per_million or {}
        fam, color = family_of(m.provider)
        e = match(m.canonical_name, lb_index)
        models.append({
            "id": m.id, "name": m.canonical_name, "provider": m.provider,
            "family": fam, "family_color": color, "created": _iso(m.created),
            "context_length": m.context_length, "prompt": pm.get("prompt"),
            "completion": pm.get("completion"), "is_open_weight": m.is_open_weight, "is_free": m.is_free,
            "lb_rank": e.rank_overall if e else None, "lb_index": e.index_general if e else None,
            "lb_params": e.params if e else None,
            "importance": _importance(e.rank_overall if e else None, fam, m.is_open_weight),
        })
    cut_date = (now - dt.timedelta(days=60)).date().isoformat()
    board = session.scalars(
        select(LeaderboardEntry).where(
            LeaderboardEntry.is_open_weight.is_(True),
            LeaderboardEntry.release_date.isnot(None),
            LeaderboardEntry.release_date >= cut_date,
        ).order_by(LeaderboardEntry.index_general.desc()).limit(20)
    ).all()
    return {
        "window_hours": hours,
        "count": len(models),
        "models": models,
        "open_weight_board": [
            {"name": e.name, "organization": e.organization, "license": e.license,
             "index_general": e.index_general, "release_date": e.release_date,
             "family": family_of(e.organization)[0], "family_color": family_of(e.organization)[1]}
            for e in board
        ],
    }


@app.get("/api/v1/stream")
async def stream() -> StreamingResponse:
    """SSE feed of new events (spec §6b). Heartbeat keeps the connection warm."""

    async def gen():
        sessionmaker = get_sessionmaker()
        with sessionmaker() as s:
            last_id = s.scalar(select(func.coalesce(func.max(Event.id), 0))) or 0
        yield f"event: hello\ndata: {json.dumps({'last_event_id': last_id})}\n\n"
        while True:
            await asyncio.sleep(4)
            try:
                with sessionmaker() as s:
                    rows = s.scalars(select(Event).where(Event.id > last_id).order_by(Event.id)).all()
                    for r in rows:
                        last_id = r.id
                        yield f"event: event\ndata: {json.dumps(serialize_event(r), ensure_ascii=False)}\n\n"
            except Exception as exc:  # never kill the stream
                log.warning("stream error: %s", exc)
            yield ": heartbeat\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
