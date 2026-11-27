"""llm-stats ingestion (spec §3 leaderboards).

llm-stats is a Next.js app: the whole leaderboard (456 models with license,
params, prices and ~21 benchmark scores + composite indices) is embedded in the
page's React Server Component flight payload. So we need no browser — one GET
plus a parse. This is what makes "don't miss the next open-weight release" fast.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import events as event_engine
from ..config import Settings, get_settings
from ..hashing import sha256_hex
from ..http import Fetcher
from ..logging_setup import get_logger
from ..models import FetchRun, LeaderboardEntry, RawItem, Source
from ..normalize import now_utc
from ..sources import load_sources

log = get_logger("llmradar.ingest.lmstats")

DEFAULT_SOURCE_ID = "llm_stats_leaderboard"
DEFAULT_URL = "https://llm-stats.com/leaderboards/llm-leaderboard"

_PUSH = re.compile(r'self\.__next_f\.push\(\[1,(".*?")\]\)', re.S)
_PROPRIETARY = {"proprietary", "closed", "unknown", "none", ""}


def is_open_weight(license_: Any) -> bool:
    return bool(license_) and str(license_).strip().lower() not in _PROPRIETARY


def _f(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def extract_models(html: str) -> list[dict[str, Any]]:
    """Pull the model rows out of the Next.js flight payload."""
    parts: list[str] = []
    for chunk in _PUSH.findall(html):
        try:
            parts.append(json.loads(chunk))
        except (ValueError, TypeError):
            continue
    blob = "".join(parts)
    dec = json.JSONDecoder()
    out: list[dict[str, Any]] = []
    i = 0
    while True:
        j = blob.find('"index_general"', i)
        if j < 0:
            break
        start = blob.rfind('{"', 0, j)
        if start < 0:
            break
        try:
            obj, end = dec.raw_decode(blob, start)
        except ValueError:
            i = j + 10
            continue
        if isinstance(obj, dict) and "index_general" in obj:
            out.append(obj)
            i = end
        else:
            i = j + 10
    return out


@dataclass
class LmStatsReport:
    source_id: str = DEFAULT_SOURCE_ID
    status: str = "ok"  # ok|not_modified|error
    entries: int = 0
    open_weight: int = 0
    rank_changes: int = 0
    events_created: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id, "status": self.status, "entries": self.entries,
            "open_weight": self.open_weight, "rank_changes": self.rank_changes,
            "events_created": self.events_created, "errors": self.errors,
        }


class LmStatsIngestor:
    def __init__(self, session: Session, fetcher: Fetcher | None = None,
                 settings: Settings | None = None, source_id: str = DEFAULT_SOURCE_ID):
        self.session = session
        self.settings = settings or get_settings()
        self.fetcher = fetcher or Fetcher(self.settings)
        self.source_id = source_id

    async def ingest(self, url: str | None = None, force: bool = False) -> LmStatsReport:
        report = LmStatsReport(source_id=self.source_id)
        spec = next((s for s in load_sources() if s.id == self.source_id), None)
        url = url or (spec.url if spec else DEFAULT_URL)
        source = self._ensure_source(spec)
        run = self._start_run(source)
        had = (self.session.scalar(
            select(func.count()).select_from(LeaderboardEntry).where(
                LeaderboardEntry.source_id == self.source_id
            )
        ) or 0) > 0

        res = await self.fetcher.fetch(url, etag=source.last_etag)
        if res.error or not res.ok:
            return self._fail(source, run, report, res.error or f"HTTP {res.status}")
        if res.not_modified and not force:
            report.status = "not_modified"
            self._finish(source, run, "not_modified", http_status=304)
            self.session.commit()
            return report

        entries = extract_models(res.text)
        if not entries:
            return self._fail(source, run, report, "no model rows parsed (page format changed?)")

        chash = sha256_hex(json.dumps(
            sorted((e.get("model_id") or e.get("name") or "") for e in entries)
        ))
        source.last_etag = res.etag
        source.last_modified = res.last_modified
        source.content_hash = chash
        self._store_raw(source, entries)

        report.entries = len(entries)
        ranked = sorted(
            [e for e in entries if _f(e.get("index_general")) is not None],
            key=lambda e: _f(e.get("index_general")) or 0.0, reverse=True,
        )
        rank_map = {self._key(e): idx + 1 for idx, e in enumerate(ranked)}

        changes: list[dict[str, Any]] = []
        signals: list[dict[str, Any]] = []
        for e in entries:
            key = self._key(e)
            row = self.session.scalars(
                select(LeaderboardEntry).where(
                    LeaderboardEntry.source_id == self.source_id, LeaderboardEntry.model_key == key
                )
            ).first()
            is_new = row is None
            if is_new:
                row = LeaderboardEntry(source_id=self.source_id, model_key=key, name=e.get("name") or key)
                self.session.add(row)

            prev_rank = row.rank_overall
            new_rank = rank_map.get(key)
            ow = is_open_weight(e.get("license"))

            if had and prev_rank and new_rank and prev_rank != new_rank:
                changes.append({
                    "model_key": key, "name": e.get("name") or key, "organization": e.get("organization"),
                    "prev_rank": prev_rank, "new_rank": new_rank,
                    "index_general": _f(e.get("index_general")), "is_open_weight": ow,
                })
            if had and is_new:
                org = e.get("organization")
                idx = _f(e.get("index_general"))
                dark = (not event_engine._org_known(org)) and (((new_rank or 9999) <= 40) or ((idx or 0) >= 55))
                signals.append({
                    "model_key": key, "name": e.get("name") or key, "organization": org,
                    "license": e.get("license"), "is_open_weight": ow,
                    "index_general": idx,
                    "rank_overall": new_rank, "params": _i(e.get("params")),
                    "release_date": e.get("release_date"),
                    "dark_horse": dark,
                })

            self._assign(row, e, ow, new_rank, prev_rank)

        self.session.flush()
        events = []
        if had:
            events += event_engine.generate_leaderboard_events(self.session, changes)
            events += event_engine.generate_board_new_model_events(self.session, signals)

        report.open_weight = sum(1 for e in entries if is_open_weight(e.get("license")))
        report.rank_changes = len(changes)
        report.events_created = len(events)
        self._finish(source, run, "ok", http_status=res.status, items_found=len(entries))
        self.session.commit()
        log.info("llm-stats: %s", report.as_dict())
        return report

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _key(e: dict[str, Any]) -> str:
        return str(e.get("canonical_model_id") or e.get("model_id") or e.get("name") or "")[:300]

    def _assign(self, row: LeaderboardEntry, e: dict[str, Any], ow: bool,
                new_rank: int | None, prev_rank: int | None) -> None:
        row.name = (e.get("name") or row.model_key)[:300]
        row.organization = e.get("organization")
        row.organization_id = e.get("organization_id")
        row.organization_country = e.get("organization_country")
        row.license = e.get("license")
        row.is_open_weight = ow
        row.params = _i(e.get("params"))
        row.training_tokens = _i(e.get("training_tokens"))
        row.context = _i(e.get("context"))
        row.release_date = e.get("release_date")
        row.announcement_date = e.get("announcement_date")
        row.multimodal = e.get("multimodal")
        row.is_moe = e.get("is_moe")
        row.knowledge_cutoff = e.get("knowledge_cutoff")
        row.input_price = _f(e.get("input_price"))
        row.output_price = _f(e.get("output_price"))
        row.throughput = _f(e.get("throughput"))
        row.latency = _f(e.get("latency"))
        row.scores = {k: v for k, v in e.items() if k.endswith("_score")}
        row.indices = {k: v for k, v in e.items() if k.startswith("index_")}
        row.index_general = _f(e.get("index_general"))
        row.prev_rank_overall = prev_rank
        row.rank_overall = new_rank
        row.rank_updated_at = now_utc()
        row.snapshot_at = now_utc()
        row.raw_payload = e

    def _ensure_source(self, spec) -> Source:
        row = self.session.get(Source, self.source_id)
        if row is None:
            row = Source(id=self.source_id, category="leaderboards",
                         url=(spec.url if spec else DEFAULT_URL), method="html", interval=600, trust=8)
            self.session.add(row)
            self.session.flush()
        return row

    def _start_run(self, source: Source) -> FetchRun:
        run = FetchRun(source_id=source.id, started_at=now_utc(), status="running")
        self.session.add(run)
        self.session.flush()
        return run

    def _finish(self, source: Source, run: FetchRun, status: str, *, http_status: int | None = None,
                items_found: int = 0, error: str | None = None) -> None:
        run.finished_at = now_utc()
        run.status = status
        run.http_status = http_status
        run.items_found = items_found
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

    def _fail(self, source: Source, run: FetchRun, report: LmStatsReport, error: str) -> LmStatsReport:
        report.status = "error"
        report.errors.append(error)
        self._finish(source, run, "error", error=error)
        self.session.commit()
        log.warning("llm-stats ingest failed: %s", error)
        return report

    def _store_raw(self, source: Source, entries: list[dict[str, Any]]) -> None:
        chash = sha256_hex(json.dumps(entries, sort_keys=True, ensure_ascii=False, default=str))
        exists = self.session.scalars(
            select(RawItem.id).where(
                RawItem.source_id == source.id, RawItem.external_id == "", RawItem.content_hash == chash
            )
        ).first()
        if exists:
            return
        self.session.add(RawItem(source_id=source.id, external_id="", title="llm-stats leaderboard snapshot",
                                 content_hash=chash, raw={"count": len(entries)}))
