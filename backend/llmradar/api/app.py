from __future__ import annotations

import asyncio
import datetime as dt
import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db, get_sessionmaker
from ..logging_setup import get_logger, setup_logging
from ..models import Event, Model, ModelEndpoint, ModelHistory, Source
from ..normalize import price_table_per_million
from .docs_limits import FREE_TIER_NOTE

log = get_logger("llmradar.api")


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


@app.get("/", include_in_schema=False)
def index(session: Session = Depends(get_db)) -> HTMLResponse:
    """Tiny landing page so bringing the stack up shows something useful."""
    models = session.scalar(select(func.count()).select_from(Model)) or 0
    endpoints = session.scalar(select(func.count()).select_from(ModelEndpoint)) or 0
    sources = session.scalar(select(func.count()).select_from(Source)) or 0
    events = session.scalar(select(func.count()).select_from(Event)) or 0
    html = f"""<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Radar</title>
<style>
 body{{margin:0;background:#05070d;color:#dbe4f0;font:15px/1.7 system-ui,Vazirmatn,sans-serif}}
 .w{{max-width:760px;margin:0 auto;padding:48px 20px}}
 h1{{font-size:26px;margin:0 0 4px}} .sub{{color:#7c8aa0;margin-bottom:28px}}
 .n{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:26px}}
 .c{{background:#0c1220;border:1px solid #172036;border-radius:12px;padding:14px 18px;min-width:120px}}
 .c b{{display:block;font:600 24px ui-monospace,monospace;color:#57e6d9}}
 .c span{{color:#7c8aa0;font-size:12px}}
 a{{color:#8ad7ff;text-decoration:none}} a:hover{{text-decoration:underline}}
 ul{{list-style:none;padding:0}} li{{padding:6px 0;border-bottom:1px solid #101828}}
 code{{background:#0c1220;border:1px solid #172036;border-radius:6px;padding:1px 6px;font-size:12px}}
</style></head><body><div class="w">
<h1>🛰️ LLM Radar</h1><div class="sub">ایستگاه فرماندهی زندهٔ دنیای LLM — backend بالا آمد.</div>
<div class="n">
 <div class="c"><b>{models}</b><span>models</span></div>
 <div class="c"><b>{endpoints}</b><span>provider endpoints</span></div>
 <div class="c"><b>{sources}</b><span>sources</span></div>
 <div class="c"><b>{events}</b><span>events</span></div>
</div>
<ul>
 <li><a href="/docs">/docs</a> — OpenAPI</li>
 <li><a href="/health">/health</a> · <a href="/api/v1/stats">/api/v1/stats</a></li>
 <li><a href="/api/v1/models?limit=20">/api/v1/models</a> · <a href="/api/v1/models?free=true">free models</a></li>
 <li><a href="/api/v1/sources">/api/v1/sources</a> · <a href="/api/v1/events">/api/v1/events</a></li>
 <li><a href="/api/v1/stream">/api/v1/stream</a> — SSE</li>
</ul>
<p class="sub">یک مدل: <code>/api/v1/models/&lt;author&gt;/&lt;slug&gt;</code></p>
</div></body></html>"""
    return HTMLResponse(html)


# ---------------------------------------------------------------------------
# serializers
# ---------------------------------------------------------------------------


def _iso(v: Any) -> Any:
    return v.isoformat() if isinstance(v, dt.datetime) else v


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
                "pricing": m.pricing,  # raw, per-token, exactly as OpenRouter returned
                "raw_payload": m.raw_payload,  # every field, verbatim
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
        # rate_limit intentionally absent: OpenRouter returns none, we never invent it.
    }


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health(session: Session = Depends(get_db)) -> dict[str, Any]:
    models = session.scalar(select(func.count()).select_from(Model)) or 0
    sources = session.scalar(select(func.count()).select_from(Source)) or 0
    return {"status": "ok", "models": models, "sources": sources}


@app.get("/api/v1/stats")
def stats(session: Session = Depends(get_db)) -> dict[str, Any]:
    return {
        "models": session.scalar(select(func.count()).select_from(Model)) or 0,
        "active_models": session.scalar(select(func.count()).select_from(Model).where(Model.active.is_(True))) or 0,
        "free_models": session.scalar(select(func.count()).select_from(Model).where(Model.is_free.is_(True))) or 0,
        "endpoints": session.scalar(select(func.count()).select_from(ModelEndpoint)) or 0,
        "history_rows": session.scalar(select(func.count()).select_from(ModelHistory)) or 0,
        "events": session.scalar(select(func.count()).select_from(Event)) or 0,
        "sources": session.scalar(select(func.count()).select_from(Source)) or 0,
        "unhealthy_sources": session.scalar(
            select(func.count()).select_from(Source).where(Source.healthy.is_(False))
        ) or 0,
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
    stmt = stmt.order_by(order).limit(limit).offset(offset)
    rows = session.scalars(stmt).all()
    return {"total": total, "count": len(rows), "items": [serialize_model(m) for m in rows]}


@app.get("/api/v1/models/{model_id:path}")
def get_model(model_id: str, session: Session = Depends(get_db)) -> dict[str, Any]:
    m = session.get(Model, model_id)
    if m is None:
        raise HTTPException(status_code=404, detail=f"model {model_id!r} not found")
    return serialize_model(m, full=True)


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
    stmt = stmt.order_by(ModelHistory.changed_at.desc()).limit(limit)
    rows = session.scalars(stmt).all()
    return {
        "model_id": model_id,
        "count": len(rows),
        "items": [
            {"field": r.field, "old": r.old_value, "new": r.new_value, "changed_at": _iso(r.changed_at)}
            for r in rows
        ],
    }


@app.get("/api/v1/events")
def list_events(
    session: Session = Depends(get_db),
    severity: str | None = None,
    type: str | None = None,
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    stmt = select(Event)
    if severity:
        stmt = stmt.where(Event.severity == severity)
    if type:
        stmt = stmt.where(Event.type == type)
    stmt = stmt.order_by(Event.created_at.desc()).limit(limit)
    rows = session.scalars(stmt).all()
    return {
        "count": len(rows),
        "items": [
            {
                "id": r.id, "type": r.type, "severity": r.severity, "status": r.status,
                "title": r.title, "summary_fa": r.summary_fa, "model_id": r.model_id,
                "confidence": r.confidence, "sources_count": r.sources_count,
                "created_at": _iso(r.created_at),
            }
            for r in rows
        ],
    }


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
                "last_success_at": _iso(s.last_success_at), "last_error": s.last_error,
                "note": s.note,
            }
            for s in rows
        ],
    }


@app.get("/api/v1/stream")
async def stream() -> StreamingResponse:
    """SSE feed of new events (spec §6b). Heartbeat keeps the connection warm."""

    async def gen():
        sessionmaker = get_sessionmaker()
        last_id = 0
        with sessionmaker() as s:
            last_id = s.scalar(select(func.coalesce(func.max(Event.id), 0))) or 0
        yield f"event: hello\ndata: {json.dumps({'last_event_id': last_id})}\n\n"
        while True:
            await asyncio.sleep(5)
            with sessionmaker() as s:
                rows = s.scalars(select(Event).where(Event.id > last_id).order_by(Event.id)).all()
                for r in rows:
                    last_id = r.id
                    payload = {
                        "id": r.id, "type": r.type, "severity": r.severity,
                        "model_id": r.model_id, "title": r.title,
                        "summary_fa": r.summary_fa, "created_at": _iso(r.created_at),
                    }
                    yield f"event: {r.type.lower()}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield ": heartbeat\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
