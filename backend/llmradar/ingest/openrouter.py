from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import events as event_engine
from ..config import Settings, get_settings
from ..hashing import sha256_hex
from ..http import Fetcher
from ..logging_setup import get_logger
from ..models import FetchRun, Model, ModelEndpoint, ModelHistory, RawItem, Source
from ..normalize import (
    from_epoch,
    is_free_model,
    now_utc,
    parse_modality,
    price_table_per_million,
)
from ..sources import SourceSpec, load_sources

log = get_logger("llmradar.ingest.openrouter")

# Scalar fields tracked for the model_history table (field-name -> attribute).
_TRACKED_SCALARS = (
    "canonical_name",
    "canonical_slug",
    "context_length",
    "max_completion_tokens",
    "is_moderated",
    "expiration_date",
    "knowledge_cutoff",
    "modality",
    "hugging_face_id",
)


@dataclass
class IngestReport:
    source_id: str = "openrouter_models"
    status: str = "ok"  # ok|not_modified|error
    models_seen: int = 0
    new_model_ids: list[str] = field(default_factory=list)
    updated_models: int = 0
    removed_model_ids: list[str] = field(default_factory=list)
    history_rows: int = 0
    endpoints_fetched: int = 0
    endpoint_rows: int = 0
    events_created: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "status": self.status,
            "models_seen": self.models_seen,
            "new_models": len(self.new_model_ids),
            "new_model_ids": self.new_model_ids,
            "updated_models": self.updated_models,
            "removed_models": len(self.removed_model_ids),
            "history_rows": self.history_rows,
            "endpoints_fetched": self.endpoints_fetched,
            "endpoint_rows": self.endpoint_rows,
            "events_created": self.events_created,
            "errors": self.errors,
        }


def sync_sources(session: Session, specs: list[SourceSpec] | None = None) -> int:
    """Mirror sources.yaml into the `sources` table (idempotent)."""
    specs = specs or load_sources()
    count = 0
    for spec in specs:
        row = session.get(Source, spec.id)
        if row is None:
            row = Source(id=spec.id)
            session.add(row)
        row.category = spec.category
        row.url = spec.url
        row.method = spec.method
        row.interval = spec.interval
        row.trust = spec.trust
        row.note = spec.note
        count += 1
    session.flush()
    return count


class OpenRouterIngestor:
    """Pulls the OpenRouter model catalogue and per-provider endpoints.

    Source of truth for models & prices (spec §2). One pass = one /models fetch
    plus a budgeted number of /endpoints fetches.
    """

    def __init__(
        self,
        session: Session,
        fetcher: Fetcher | None = None,
        settings: Settings | None = None,
    ):
        self.session = session
        self.settings = settings or get_settings()
        self.fetcher = fetcher or Fetcher(self.settings)
        self.base = self.settings.openrouter_base_url.rstrip("/")
        self._history: list[ModelHistory] = []

    # -- public ------------------------------------------------------------

    async def ingest(
        self,
        *,
        fetch_endpoints: bool = True,
        endpoint_budget: int | None = None,
        force: bool = False,
    ) -> IngestReport:
        report = IngestReport()
        source = self._ensure_source("openrouter_models")
        run = self._start_run(source)
        had_models = event_engine.is_bootstrapped(self.session)
        self._history = []
        try:
            res = await self.fetcher.fetch(
                f"{self.base}/models",
                etag=source.last_etag,
                last_modified=source.last_modified,
            )
        except Exception as exc:  # defensive: never let one source kill the run
            return self._fail(source, run, report, f"{type(exc).__name__}: {exc}")

        if res.error or not res.ok:
            return self._fail(source, run, report, res.error or f"HTTP {res.status}")

        if res.not_modified and not force:
            report.status = "not_modified"
            self._finish_run(source, run, status="not_modified", http_status=304)
            self.session.commit()
            return report

        try:
            payload = res.json()
        except Exception as exc:
            return self._fail(source, run, report, f"invalid JSON: {exc}")

        models = payload.get("data") or []
        report.models_seen = len(models)
        content_hash = sha256_hex(_canonical_json(models))

        source.last_etag = res.etag
        source.last_modified = res.last_modified
        if not force and source.content_hash == content_hash and source.last_success_at:
            report.status = "not_modified"
            self._finish_run(source, run, status="not_modified", http_status=res.status)
            self.session.commit()
            return report
        source.content_hash = content_hash

        self._store_raw(source, run, "OpenRouter models snapshot", models, res.content)

        seen_ids: set[str] = set()
        for m in models:
            mid = m.get("id")
            if not mid:
                continue
            seen_ids.add(mid)
            _, is_new, hist = self._upsert_model(m)
            report.history_rows += hist
            if is_new:
                report.new_model_ids.append(mid)
            else:
                report.updated_models += 1

        report.removed_model_ids = self._mark_removed(seen_ids)

        # Flush so the endpoint-selection query below sees the models just added
        # (autoflush is disabled on the app/CLI session).
        self.session.flush()

        if fetch_endpoints:
            budget = self.settings.openrouter_endpoints_budget if endpoint_budget is None else endpoint_budget
            await self._ingest_endpoints(report, budget, force)

        # event engine (spec §5): bootstrap never alerts; later runs do.
        new_events = event_engine.generate_new_model_events(
            self.session, report.new_model_ids, alert=had_models
        )
        new_events += event_engine.generate_history_events(self.session, self._history)
        report.events_created = len(new_events)

        self._finish_run(
            source, run, status="ok", http_status=res.status,
            items_found=len(models), new_items=len(report.new_model_ids),
        )
        self.session.commit()
        log.info(
            "openrouter ingest: %d models, %d new, %d history, %d endpoint fetches",
            report.models_seen, len(report.new_model_ids), report.history_rows, report.endpoints_fetched,
        )
        return report

    # -- models ------------------------------------------------------------

    def _upsert_model(self, m: dict[str, Any]) -> tuple[Model, bool, int]:
        mid = m["id"]
        pricing = m.get("pricing") or {}
        pricing_pm = price_table_per_million(pricing)
        arch = m.get("architecture") or {}
        inputs, outputs = parse_modality(arch.get("modality"))
        tp = m.get("top_provider") or {}
        hf_id = m.get("hugging_face_id") or None
        desc = m.get("description") or ""

        values = {
            "canonical_name": m.get("name") or mid,
            "name_key": _name_key(m.get("name") or mid),
            "provider": mid.split("/", 1)[0],
            "canonical_slug": m.get("canonical_slug"),
            "hugging_face_id": hf_id,
            "description": desc,
            "created": from_epoch(m.get("created")),
            "context_length": tp.get("context_length") or m.get("context_length"),
            "max_completion_tokens": tp.get("max_completion_tokens"),
            "is_moderated": tp.get("is_moderated"),
            "knowledge_cutoff": m.get("knowledge_cutoff"),
            "expiration_date": m.get("expiration_date"),
            "is_free": is_free_model(mid, pricing),
            "is_open_weight": bool(hf_id) or "open-weight" in desc.lower() or "open weights" in desc.lower(),
            "modality": arch.get("modality"),
            "input_modalities": arch.get("input_modalities") or inputs,
            "output_modalities": arch.get("output_modalities") or outputs,
            "tokenizer": arch.get("tokenizer"),
            "instruct_type": arch.get("instruct_type"),
        }
        json_values = {
            "pricing": pricing,
            "pricing_per_million": pricing_pm,
            "supported_parameters": m.get("supported_parameters") or [],
            "default_parameters": m.get("default_parameters"),
            "reasoning": m.get("reasoning"),
            "benchmarks": m.get("benchmarks"),
            "top_provider": tp,
            "alias_target": m.get("alias_target"),
            "supported_voices": m.get("supported_voices"),
            "architecture_raw": arch,
            "raw_payload": m,
        }

        existing = self.session.get(Model, mid)
        is_new = existing is None
        history_rows = 0

        if is_new:
            row = Model(id=mid, openrouter_id=mid, active=True, **values, **json_values)
            self.session.add(row)
            return row, True, 0

        # diff tracked scalars
        for fld in _TRACKED_SCALARS:
            old, new = getattr(existing, fld), values.get(fld)
            if _norm_cmp(old) != _norm_cmp(new):
                history_rows += self._add_history(existing, fld, old, new)

        # diff prices (per-1M, key by key)
        old_pm = existing.pricing_per_million or {}
        for key in sorted(set(old_pm) | set(pricing_pm)):
            if old_pm.get(key) != pricing_pm.get(key):
                history_rows += self._add_history(
                    existing, f"pricing.{key}", old_pm.get(key), pricing_pm.get(key)
                )

        for fld, val in values.items():
            setattr(existing, fld, val)
        for fld, val in json_values.items():
            setattr(existing, fld, val)
        existing.active = True
        existing.last_seen_at = now_utc()
        return existing, False, history_rows

    def _mark_removed(self, seen_ids: set[str]) -> list[str]:
        removed: list[str] = []
        for row in self.session.scalars(select(Model).where(Model.active.is_(True))).all():
            if row.id not in seen_ids:
                row.active = False
                removed.append(row.id)
                self._add_history(row, "active", True, False)
        return removed

    def _add_history(self, model: Model, fld: str, old: Any, new: Any) -> int:
        row = ModelHistory(
            model_id=model.id, field=fld, old_value=old, new_value=new, source_id="openrouter_models"
        )
        self.session.add(row)
        self._history.append(row)
        return 1

    # -- endpoints ---------------------------------------------------------

    async def _ingest_endpoints(self, report: IngestReport, budget: int, force: bool) -> None:
        source = self._ensure_source("openrouter_endpoints")
        candidates = self._endpoint_candidates(budget)
        for model in candidates:
            url = f"{self.base}/models/{model.openrouter_id}/endpoints"
            try:
                res = await self.fetcher.fetch(url)
            except Exception as exc:
                report.errors.append(f"{model.id}: {type(exc).__name__}: {exc}")
                continue
            if res.error or not res.ok:
                report.errors.append(f"{model.id}: {res.error or f'HTTP {res.status}'}")
                continue
            try:
                data = res.json().get("data") or {}
            except Exception as exc:
                report.errors.append(f"{model.id}: invalid JSON: {exc}")
                continue
            report.endpoints_fetched += 1
            report.endpoint_rows += self._upsert_endpoints(model, data)
            self._store_raw(
                source, None, f"OpenRouter endpoints: {model.id}", data, res.content,
                external_id=model.id,
            )

        if report.endpoints_fetched:
            source.last_success_at = now_utc()
        self.session.flush()

    def _endpoint_candidates(self, budget: int) -> list[Model]:
        rows = self.session.scalars(
            select(Model).where(Model.active.is_(True)).order_by(Model.created.desc())
        ).all()
        if not budget or budget <= 0:
            return list(rows)
        # new/first-seen rows have no endpoints yet -> prioritise them
        with_eps = {
            e.model_id
            for e in self.session.scalars(select(ModelEndpoint.model_id).distinct()).all()
            if e
        }
        fresh = [r for r in rows if r.id not in with_eps]
        rest = [r for r in rows if r.id in with_eps]
        return (fresh + rest)[:budget]

    def _upsert_endpoints(self, model: Model, data: dict[str, Any]) -> int:
        count = 0
        for ep in data.get("endpoints") or []:
            name = ep.get("name") or f"{ep.get('provider_name')}|{ep.get('tag')}"
            pricing = ep.get("pricing") or {}
            row = self.session.scalars(
                select(ModelEndpoint).where(
                    ModelEndpoint.model_id == model.id,
                    ModelEndpoint.endpoint_name == name,
                )
            ).first()
            if row is None:
                row = ModelEndpoint(model_id=model.id, endpoint_name=name)
                self.session.add(row)
            row.provider_name = ep.get("provider_name") or ""
            row.tag = ep.get("tag")
            row.service_tier = ep.get("service_tier")
            row.quantization = ep.get("quantization")
            row.context_length = ep.get("context_length")
            row.max_completion_tokens = ep.get("max_completion_tokens")
            row.max_prompt_tokens = ep.get("max_prompt_tokens")
            row.pricing = pricing
            row.pricing_per_million = price_table_per_million(pricing)
            row.discount = _as_float(pricing.get("discount"))
            row.status = ep.get("status")
            row.uptime_last_5m = _as_float(ep.get("uptime_last_5m"))
            row.uptime_last_30m = _as_float(ep.get("uptime_last_30m"))
            row.uptime_last_1d = _as_float(ep.get("uptime_last_1d"))
            row.latency_last_30m = _as_float(ep.get("latency_last_30m"))
            row.throughput_last_30m = _as_float(ep.get("throughput_last_30m"))
            row.supported_parameters = ep.get("supported_parameters") or []
            row.supports_tool_choice = ep.get("supports_tool_choice")
            row.supports_implicit_caching = ep.get("supports_implicit_caching")
            row.native_tools = ep.get("native_tools")
            row.supports_voice_cloning = ep.get("supports_voice_cloning")
            row.supports_multiple_audio_references = ep.get("supports_multiple_audio_references")
            row.supports_image_reference = ep.get("supports_image_reference")
            row.supports_diarization = ep.get("supports_diarization")
            row.raw_payload = ep
            row.last_seen_at = now_utc()
            count += 1
        return count

    # -- bookkeeping -------------------------------------------------------

    def _ensure_source(self, sid: str) -> Source:
        row = self.session.get(Source, sid)
        if row is None:
            row = Source(id=sid, category="hubs", url=f"{self.base}/models", method="api", interval=180, trust=10)
            self.session.add(row)
            self.session.flush()
        return row

    def _start_run(self, source: Source) -> FetchRun:
        run = FetchRun(source_id=source.id, started_at=now_utc(), status="running")
        self.session.add(run)
        self.session.flush()
        return run

    def _finish_run(
        self, source: Source, run: FetchRun, *, status: str, http_status: int | None = None,
        items_found: int = 0, new_items: int = 0, error: str | None = None,
    ) -> None:
        run.finished_at = now_utc()
        run.status = status
        run.http_status = http_status
        run.items_found = items_found
        run.new_items = new_items
        run.error = error
        run.duration_ms = int((run.finished_at - run.started_at).total_seconds() * 1000)
        if status == "ok":
            source.last_success_at = run.finished_at
            source.healthy = True
            source.consecutive_failures = 0
            source.last_error = None
        elif status == "error":
            source.consecutive_failures = (source.consecutive_failures or 0) + 1
            source.last_error = error
            if source.consecutive_failures >= self.settings.circuit_breaker_threshold:
                source.healthy = False

    def _fail(self, source: Source, run: FetchRun, report: IngestReport, error: str) -> IngestReport:
        report.status = "error"
        report.errors.append(error)
        self._finish_run(source, run, status="error", error=error)
        self.session.commit()
        log.warning("openrouter ingest failed: %s", error)
        return report

    def _store_raw(
        self, source: Source, run: FetchRun | None, title: str,
        data: Any, content: bytes = b"", external_id: str = "",
    ) -> None:
        blob = _canonical_json(data)
        chash = sha256_hex(content or blob)
        self.session.flush()  # make pending inserts visible to the existence check
        exists = self.session.scalars(
            select(RawItem.id).where(
                RawItem.source_id == source.id,
                RawItem.external_id == external_id,
                RawItem.content_hash == chash,
            )
        ).first()
        if exists:
            return
        self.session.add(
            RawItem(
                source_id=source.id, external_id=external_id, title=title, content_hash=chash,
                raw=data if isinstance(data, dict) else {"items": data},
            )
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _name_key(name: str) -> str:
    from ..normalize import normalize_model_name

    return normalize_model_name(name)


def _norm_cmp(v: Any) -> Any:
    """Normalise a value for equality comparison (treat '' and None the same)."""
    if v is None or v == "":
        return None
    return v


def _as_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
