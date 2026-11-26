from __future__ import annotations

import asyncio

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger

from .db import Base, get_sessionmaker, make_engine, make_sessionmaker, session_scope
from .ingest.openrouter import OpenRouterIngestor, sync_sources
from .logging_setup import get_logger, setup_logging
from .sources import load_sources

log = get_logger("llmradar.scheduler")


# Ingesters wired so far. The remaining source methods (rss/html/headless) land
# in later stages and register here as they are implemented.
async def job_openrouter_models() -> None:
    from .http import Fetcher

    sm = get_sessionmaker()
    async with Fetcher() as fetcher:
        with sm() as session:
            ing = OpenRouterIngestor(session, fetcher=fetcher)
            report = await ing.ingest(fetch_endpoints=False)
            log.info("openrouter_models: %s", report.as_dict())


async def job_openrouter_endpoints() -> None:
    from .http import Fetcher

    sm = get_sessionmaker()
    async with Fetcher() as fetcher:
        with sm() as session:
            ing = OpenRouterIngestor(session, fetcher=fetcher)
            report = await ing.ingest(force=True)
            log.info("openrouter_endpoints: %s", report.as_dict())


class Runner:
    def __init__(self) -> None:
        engine = make_engine()
        Base.metadata.create_all(engine)
        make_sessionmaker(engine)
        with session_scope() as session:
            sync_sources(session)
        self.scheduler = AsyncIOScheduler()

    def register(self) -> None:
        for spec in load_sources():
            if spec.id == "openrouter_models":
                self.scheduler.add_job(
                    job_openrouter_models,
                    IntervalTrigger(seconds=spec.interval),
                    id=spec.id, max_instances=1, coalesce=True,
                )
            elif spec.id == "openrouter_endpoints":
                self.scheduler.add_job(
                    job_openrouter_endpoints,
                    IntervalTrigger(seconds=spec.interval),
                    id=spec.id, max_instances=1, coalesce=True,
                )
            # else: not implemented yet (stage 3+)

    async def serve(self) -> None:
        self.register()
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
