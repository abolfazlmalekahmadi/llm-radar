"""Generic feed ingester for RSS/Atom and simple JSON APIs (spec §3, §4).

Stores only title / short summary / date / link per item (spec §4.5) as RawItem
rows, then hands the new items to the event engine. HTML/headless sources are
handled in a later pass.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

import feedparser
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..hashing import sha256_hex
from ..http import Fetcher
from ..logging_setup import get_logger
from ..models import FetchRun, RawItem, Source
from ..normalize import now_utc
from ..quality import is_junk_hf_model, is_junk_text
from ..sources import SourceSpec, load_sources

log = get_logger("llmradar.ingest.feed")

# These hubs have their own dedicated ingester, or are huge non-news JSON blobs.
SKIP_IDS = {"openrouter_models", "openrouter_endpoints", "openrouter_rankings",
            "openrouter_announcements", "models_dev", "litellm_prices", "together_models"}

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def strip_html(text: str | None, limit: int = 500) -> str | None:
    if not text:
        return None
    plain = _WS.sub(" ", _TAG.sub(" ", text)).strip()
    return plain[:limit] or None


@dataclass
class FeedReport:
    sources_run: int = 0
    sources_ok: int = 0
    sources_error: int = 0
    items_found: int = 0
    new_items: int = 0
    new_raw_items: list[RawItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sources_run": self.sources_run, "sources_ok": self.sources_ok,
            "sources_error": self.sources_error, "items_found": self.items_found,
            "new_items": self.new_items, "errors": self.errors[:20],
        }


@dataclass
class _Item:
    external_id: str
    url: str | None
    title: str | None
    summary: str | None
    published_at: dt.datetime | None


class FeedIngestor:
    def __init__(self, session: Session, fetcher: Fetcher | None = None, settings: Settings | None = None):
        self.session = session
        self.settings = settings or get_settings()
        self.fetcher = fetcher or Fetcher(self.settings)

    async def ingest(
        self, *, categories: set[str] | None = None, limit: int | None = None,
        only_ids: set[str] | None = None,
    ) -> FeedReport:
        report = FeedReport()
        specs = load_sources()
        for spec in specs:
            if spec.is_template or spec.method not in ("rss", "api") or spec.id in SKIP_IDS:
                continue
            if categories and spec.category not in categories:
                continue
            if only_ids and spec.id not in only_ids:
                continue
            if limit is not None and report.sources_run >= limit:
                break
            await self._run_source(spec, report)
            # Commit per source: keeps SQLite write transactions short so the API
            # and other ingest jobs are never locked out for a whole pass.
            self.session.commit()
        self.session.flush()
        log.info("feeds: %s", report.as_dict())
        return report

    async def _run_source(self, spec: SourceSpec, report: FeedReport) -> None:
        source = self.session.get(Source, spec.id)
        if source is None:
            source = Source(id=spec.id, category=spec.category, url=spec.url, method=spec.method,
                            interval=spec.interval, trust=spec.trust)
            self.session.add(source)
            self.session.flush()
        if not source.enabled:
            return
        report.sources_run += 1
        run = FetchRun(source_id=spec.id, started_at=now_utc(), status="running")
        self.session.add(run)
        self.session.flush()

        try:
            res = await self.fetcher.fetch(spec.url, etag=source.last_etag, last_modified=source.last_modified)
        except Exception as exc:
            self._finish(source, run, "error", error=f"{type(exc).__name__}: {exc}")
            report.sources_error += 1
            report.errors.append(f"{spec.id}: {exc}")
            return

        if res.error or not res.ok:
            err = res.error or f"HTTP {res.status}"
            self._finish(source, run, "error", http_status=res.status, error=err)
            report.sources_error += 1
            report.errors.append(f"{spec.id}: {err}")
            return

        if res.not_modified:
            self._finish(source, run, "not_modified", http_status=304)
            return

        source.last_etag = res.etag
        source.last_modified = res.last_modified

        try:
            items = self._parse(spec, res)
        except Exception as exc:
            self._finish(source, run, "error", http_status=res.status, error=f"parse: {exc}")
            report.sources_error += 1
            report.errors.append(f"{spec.id}: parse {exc}")
            return

        report.items_found += len(items)
        seen: set[tuple[str, str]] = set()
        for it in items:
            if is_junk_text(it.title):
                continue
            ext = (it.external_id or it.url or it.title or "")[:400]
            chash = sha256_hex(f"{ext}|{it.url}|{it.title}|{it.summary}")
            if (ext, chash) in seen:
                continue
            seen.add((ext, chash))
            if self._store_item(spec.id, ext, chash, it):
                report.new_items += 1
                report.new_raw_items.append(
                    self.session.scalars(
                        select(RawItem).where(
                            RawItem.source_id == spec.id, RawItem.external_id == ext,
                            RawItem.content_hash == chash,
                        )
                    ).first()
                )

        self._finish(source, run, "ok", http_status=res.status, items_found=len(items),
                     new_items=report.new_items)
        report.sources_ok += 1

    def _store_item(self, source_id: str, ext: str, chash: str, it: _Item) -> bool:
        exists = self.session.scalars(
            select(RawItem.id).where(
                RawItem.source_id == source_id, RawItem.external_id == ext, RawItem.content_hash == chash
            )
        ).first()
        if exists:
            return False
        self.session.add(
            RawItem(source_id=source_id, external_id=ext, url=it.url, title=it.title,
                    summary=it.summary, published_at=it.published_at, content_hash=chash, raw={})
        )
        self.session.flush()
        return True

    # -- parsers -----------------------------------------------------------

    def _parse(self, spec: SourceSpec, res) -> list[_Item]:
        url = spec.url
        if spec.method == "rss" or "arxiv.org" in url or "feed" in url or url.endswith((".xml", ".rss", ".atom")):
            return self._parse_feed(res.content)
        if "huggingface.co/api/models" in url:
            return self._parse_hf_models(res.json())
        if "hn.algolia.com" in url:
            return self._parse_hn(res.json())
        # unknown JSON API (models.dev, litellm, together...): keep raw, no items
        return []

    def _parse_feed(self, content: bytes) -> list[_Item]:
        parsed = feedparser.parse(content)
        out: list[_Item] = []
        for e in parsed.entries[:100]:
            published = None
            for k in ("published_parsed", "updated_parsed"):
                tm = e.get(k)
                if tm:
                    published = dt.datetime(*tm[:6], tzinfo=dt.timezone.utc)
                    break
            out.append(
                _Item(
                    external_id=e.get("id") or e.get("link") or e.get("title") or "",
                    url=e.get("link"),
                    title=strip_html(e.get("title"), 300),
                    summary=strip_html(e.get("summary") or e.get("description"), 500),
                    published_at=published,
                )
            )
        return out

    def _parse_hf_models(self, data: Any) -> list[_Item]:
        out: list[_Item] = []
        for m in (data if isinstance(data, list) else [])[:100]:
            if is_junk_hf_model(m):
                continue
            mid = m.get("id") or m.get("modelId")
            if not mid:
                continue
            created = m.get("createdAt") or m.get("lastModified")
            published = None
            if created:
                try:
                    published = dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
                except ValueError:
                    published = None
            out.append(
                _Item(
                    external_id=mid,
                    url=f"https://huggingface.co/{mid}",
                    title=mid,
                    summary=strip_html(
                        f"likes={m.get('likes', 0)} downloads={m.get('downloads', 0)} "
                        f"pipeline={m.get('pipeline_tag', '')}",
                        300,
                    ),
                    published_at=published,
                )
            )
        return out

    def _parse_hn(self, data: Any) -> list[_Item]:
        out: list[_Item] = []
        for h in (data.get("hits") or [])[:100]:
            out.append(
                _Item(
                    external_id=str(h.get("objectID") or h.get("url") or ""),
                    url=h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID')}",
                    title=strip_html(h.get("title"), 300),
                    summary=strip_html(h.get("story_text"), 300),
                    published_at=None,
                )
            )
        return out

    # -- bookkeeping -------------------------------------------------------

    def _finish(self, source: Source, run: FetchRun, status: str, *, http_status: int | None = None,
                items_found: int = 0, new_items: int = 0, error: str | None = None) -> None:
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
                source.enabled = False  # circuit breaker parks it (spec §4.7)
