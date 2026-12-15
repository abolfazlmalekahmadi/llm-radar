from __future__ import annotations

import asyncio

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from . import events as event_engine
from . import gpu_live
from . import translate as translate_news
from .config import get_settings
from .db import Base, get_sessionmaker, make_engine, make_sessionmaker, session_scope
from .http import Fetcher
from .ingest.feed import FeedIngestor
from .ingest.lmstats import LmStatsIngestor
from .ingest.openrouter import OpenRouterIngestor, sync_sources
from .logging_setup import get_logger, setup_logging
from .sources import load_sources

log = get_logger("llmradar.scheduler")

MODELS_JOB = "openrouter_models"
ENDPOINTS_JOB = "openrouter_endpoints"
FEEDS_JOB = "feeds_hourly"
LEADERBOARD_JOB = "llm_stats_leaderboard"
GPU_JOB = "gpu_prices"
TRANSLATE_JOB = "translate_news"

# Only one ingest writer at a time — SQLite (local dev) locks on concurrent writes.
_LOCK = asyncio.Lock()


async def job_openrouter_models() -> None:
    async with _LOCK:
        sessionmaker = get_sessionmaker()
        async with Fetcher() as fetcher:
            with sessionmaker() as session:
                report = await OpenRouterIngestor(session, fetcher=fetcher).ingest(fetch_endpoints=False)
                log.info("openrouter_models: %s", report.as_dict())


async def job_openrouter_endpoints() -> None:
    async with _LOCK:
        sessionmaker = get_sessionmaker()
        async with Fetcher() as fetcher:
            with sessionmaker() as session:
                report = await OpenRouterIngestor(session, fetcher=fetcher).ingest(force=True)
                log.info("openrouter_endpoints: %s", report.as_dict())


async def job_feeds() -> None:
    """The hourly agent: pull news/official/community feeds and classify them."""
    async with _LOCK:
        sessionmaker = get_sessionmaker()
        async with Fetcher() as fetcher:
            with sessionmaker() as session:
                ing = FeedIngestor(session, fetcher=fetcher)
                report = await ing.ingest(categories={"news", "official", "community", "hubs"})
                new_events = event_engine.generate_news_events(session, report.new_raw_items)
                session.commit()
                log.info("feeds: %s | news events: %d", report.as_dict(), len(new_events))


# Backwards-friendly alias.
job_feeds_hourly = job_feeds


async def job_leaderboards() -> None:
    async with _LOCK:
        sessionmaker = get_sessionmaker()
        async with Fetcher() as fetcher:
            with sessionmaker() as session:
                report = await LmStatsIngestor(session, fetcher=fetcher).ingest()
                log.info("llm-stats: %s", report.as_dict())


async def job_gpu_prices() -> None:
    """Refresh live GPU rental prices. Uses its own Fetcher (no DB), but shares _LOCK."""
    async with _LOCK:
        try:
            report = await gpu_live.refresh()
            log.info("gpu prices: %d live offers from %d sources",
                     report.get("live", 0), len(report.get("sources", [])))
        except Exception as exc:  # never let a price refresh take the scheduler down
            log.warning("gpu price refresh failed: %s", exc)


async def job_translate_news() -> None:
    """Translate the newest news into Persian (cached) for the Metis Radar UI."""
    if not get_settings().translate_enabled:
        return
    async with _LOCK:
        try:
            sessionmaker = get_sessionmaker()
            with sessionmaker() as session:
                rep = await translate_news.translate_recent_news(session)
            log.info("translate news: %s", rep)
        except Exception as exc:  # translation is best-effort
            log.warning("translate news failed: %s", exc)


class Runner:
    def __init__(self) -> None:
        engine = make_engine()
        Base.metadata.create_all(engine)
        make_sessionmaker(engine)
        with session_scope() as session:
            sync_sources(session)
        self.scheduler = AsyncIOScheduler()

    def register(self) -> None:
        specs = {s.id: s for s in load_sources()}
        models_iv = specs[MODELS_JOB].interval if MODELS_JOB in specs else 300
        eps_iv = specs[ENDPOINTS_JOB].interval if ENDPOINTS_JOB in specs else 900
        self.scheduler.add_job(job_openrouter_models, IntervalTrigger(seconds=models_iv),
                               id=MODELS_JOB, max_instances=1, coalesce=True)
        self.scheduler.add_job(job_openrouter_endpoints, IntervalTrigger(seconds=eps_iv),
                               id=ENDPOINTS_JOB, max_instances=1, coalesce=True)
        # The hourly self-update the product promises: models + news every hour.
        self.scheduler.add_job(job_feeds, IntervalTrigger(seconds=3600),
                               id=FEEDS_JOB, max_instances=1, coalesce=True)
        lb_iv = specs[LEADERBOARD_JOB].interval if LEADERBOARD_JOB in specs else 600
        self.scheduler.add_job(job_leaderboards, IntervalTrigger(seconds=lb_iv),
                               id=LEADERBOARD_JOB, max_instances=1, coalesce=True)
        gpu_iv = get_settings().gpu_refresh_interval
        self.scheduler.add_job(job_gpu_prices, IntervalTrigger(seconds=gpu_iv),
                               id=GPU_JOB, max_instances=1, coalesce=True)
        cfg = get_settings()
        if cfg.translate_enabled:
            self.scheduler.add_job(job_translate_news, IntervalTrigger(seconds=cfg.translate_interval),
                                   id=TRANSLATE_JOB, max_instances=1, coalesce=True)

    async def serve(self) -> None:
        self.register()
        # first pass shortly after boot so the dashboard has news + live GPU prices
        self.scheduler.add_job(job_feeds, id="feeds_boot", misfire_grace_time=None)
        self.scheduler.add_job(job_gpu_prices, id="gpu_boot", misfire_grace_time=None)
        self.scheduler.add_job(job_translate_news, id="translate_boot", misfire_grace_time=None)
        self.scheduler.start()
        log.info("scheduler started with %d jobs", len(self.scheduler.get_jobs()))
        try:
            await asyncio.Event().wait()
        finally:
            self.scheduler.shutdown(wait=False)


def main() -> None:
    setup_logging()
    asyncio.run(Runner().serve())


if __name__ == "__main__":
    main()
