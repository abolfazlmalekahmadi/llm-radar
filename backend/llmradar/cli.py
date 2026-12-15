from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .config import get_settings
from .db import Base, make_engine, make_sessionmaker, session_scope
from .ingest.openrouter import OpenRouterIngestor, sync_sources
from .logging_setup import get_logger, setup_logging
from .sources import load_sources

log = get_logger("llmradar.cli")


def cmd_init_db(_args: argparse.Namespace) -> int:
    engine = make_engine()
    Base.metadata.create_all(engine)
    with session_scope() as session:
        n = sync_sources(session)
    print(f"Database ready. {n} sources synced from {get_settings().sources_file}")
    return 0


def cmd_ingest_openrouter(args: argparse.Namespace) -> int:
    from .http import Fetcher

    async def _run() -> int:
        engine = make_engine()
        Base.metadata.create_all(engine)
        sm = make_sessionmaker(engine)
        async with Fetcher() as fetcher:
            with sm() as session:
                sync_sources(session)
                ing = OpenRouterIngestor(session, fetcher=fetcher)
                report = await ing.ingest(
                    fetch_endpoints=not args.no_endpoints,
                    endpoint_budget=args.endpoint_budget,
                    force=args.force,
                )
        import json

        print(json.dumps(report.as_dict(), indent=2, ensure_ascii=False))
        return 0 if report.status != "error" else 1

    return asyncio.run(_run())


def cmd_ingest_feeds(args: argparse.Namespace) -> int:
    from . import events as event_engine
    from .http import Fetcher
    from .ingest.feed import FeedIngestor

    async def _run() -> int:
        engine = make_engine()
        Base.metadata.create_all(engine)
        sm = make_sessionmaker(engine)
        cats = set(args.category.split(",")) if args.category else None
        async with Fetcher() as fetcher:
            with sm() as session:
                sync_sources(session)
                rep = await FeedIngestor(session, fetcher=fetcher).ingest(categories=cats, limit=args.limit)
                evs = event_engine.generate_news_events(session, rep.new_raw_items)
                session.commit()
        import json

        print(json.dumps({**rep.as_dict(), "news_events": len(evs)}, indent=2, ensure_ascii=False))
        return 0

    return asyncio.run(_run())


def cmd_ingest_leaderboards(args: argparse.Namespace) -> int:
    from .http import Fetcher
    from .ingest.lmstats import LmStatsIngestor

    async def _run() -> int:
        engine = make_engine()
        Base.metadata.create_all(engine)
        sm = make_sessionmaker(engine)
        async with Fetcher() as fetcher:
            with sm() as session:
                sync_sources(session)
                rep = await LmStatsIngestor(session, fetcher=fetcher).ingest(force=args.force)
        import json

        print(json.dumps(rep.as_dict(), indent=2, ensure_ascii=False))
        return 0 if rep.status != "error" else 1

    return asyncio.run(_run())


def cmd_ingest_all(args: argparse.Namespace) -> int:
    from . import events as event_engine
    from .http import Fetcher
    from .ingest.feed import FeedIngestor

    async def _run() -> int:
        engine = make_engine()
        Base.metadata.create_all(engine)
        sm = make_sessionmaker(engine)
        async with Fetcher() as fetcher:
            with sm() as session:
                sync_sources(session)
                orx = await OpenRouterIngestor(session, fetcher=fetcher).ingest(
                    fetch_endpoints=not args.no_endpoints, endpoint_budget=args.endpoint_budget
                )
            with sm() as session:
                ing = FeedIngestor(session, fetcher=fetcher)
                feeds = await ing.ingest(categories={"news", "official", "community", "hubs"})
                news_events = event_engine.generate_news_events(session, feeds.new_raw_items)
                session.commit()
        import json

        print(json.dumps(
            {"openrouter": orx.as_dict(), "feeds": feeds.as_dict(), "news_events": len(news_events)},
            indent=2, ensure_ascii=False,
        ))
        return 0

    return asyncio.run(_run())


def cmd_refresh_gpu(_args: argparse.Namespace) -> int:
    """Fetch live GPU rental prices (Shadeform API + configured scrapes) into the cache."""
    import json

    from . import gpu_live
    from .http import Fetcher

    async def _run() -> int:
        async with Fetcher() as fetcher:
            report = await gpu_live.refresh(fetcher)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return asyncio.run(_run())


def cmd_translate_news(_args: argparse.Namespace) -> int:
    """Translate the newest news into Persian (cached in news_i18n.json)."""
    import json

    from . import translate as T

    async def _run() -> int:
        engine = make_engine()
        Base.metadata.create_all(engine)
        sm = make_sessionmaker(engine)
        with sm() as session:
            rep = await T.translate_recent_news(session)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    return asyncio.run(_run())


def cmd_sources_list(args: argparse.Namespace) -> int:
    specs = load_sources()
    if args.category:
        specs = [s for s in specs if s.category == args.category]
    for s in specs:
        flag = " (template)" if s.is_template else ""
        print(f"{s.category:13s} {s.id:28s} {s.method:8s} every {s.interval:>6d}s  trust={s.trust}{flag}")
    print(f"\n{len(specs)} sources")
    return 0


def cmd_sources_validate(args: argparse.Namespace) -> int:
    from .http import Fetcher

    specs = load_sources()
    if args.category:
        specs = [s for s in specs if s.category == args.category]
    if args.limit:
        specs = specs[: args.limit]
    if args.no_fetch:
        print(f"Parsed {len(specs)} sources (no fetch).")
        return 0

    async def _run() -> int:
        sem = asyncio.Semaphore(args.concurrency)
        results: list[tuple[str, str, str]] = []
        async with Fetcher() as fetcher:
            async def check(spec) -> None:
                if spec.is_template:
                    results.append((spec.id, "skip", "template url"))
                    return
                async with sem:
                    r = await fetcher.fetch(spec.url, method="HEAD" if args.head else "GET")
                if r.error:
                    results.append((spec.id, "ERR", r.error))
                elif r.status in (200, 204, 304):
                    results.append((spec.id, "OK", f"HTTP {r.status} ({len(r.content)}B)"))
                else:
                    results.append((spec.id, "WARN", f"HTTP {r.status} -> {r.final_url}"))

            await asyncio.gather(*(check(s) for s in specs))

        bad = 0
        for sid, state, msg in sorted(results):
            if state == "ERR":
                bad += 1
            print(f"{state:5s} {sid:28s} {msg}")
        print(f"\n{len(results)} checked, {bad} errored.")
        return 0

    return asyncio.run(_run())


def cmd_sources_add(args: argparse.Namespace) -> int:
    """Detect method/feed for a URL and append a YAML line."""
    import httpx

    url = args.url
    headers = {"User-Agent": get_settings().user_agent}
    method = "html"
    try:
        resp = httpx.get(url, headers=headers, timeout=20, follow_redirects=True)
        ctype = resp.headers.get("content-type", "").lower()
        body = resp.text[:200_000]
        if "application/json" in ctype:
            method = "api"
        elif "xml" in ctype or "<rss" in body[:500].lower() or "<feed" in body[:500].lower():
            method = "rss"
        else:
            from selectolax.parser import HTMLParser

            tree = HTMLParser(body)
            link = tree.css_first('link[rel="alternate"]')
            if link is not None:
                type_ = (link.attributes.get("type") or "").lower()
                href = link.attributes.get("href")
                if href and ("rss" in type_ or "atom" in type_ or "xml" in type_):
                    method = "rss"
                    print(f"Discovered feed: {href}")
        status = resp.status_code
    except Exception as exc:
        print(f"Could not probe {url}: {exc}", file=sys.stderr)
        status = 0

    src_id = args.id or _slug_id(url)
    line = (
        f'  - {{id: {src_id}, url: "{url}", method: {method}, '
        f"interval: {args.interval}, trust: {args.trust}}}"
    )
    cat = args.category or "hubs"
    print(f"# probed HTTP {status}; detected method={method}")
    print(f"# append under '{cat}:' in sources.yaml:\n{line}")
    if args.write:
        path = Path(get_settings().sources_file)
        text = path.read_text(encoding="utf-8")
        marker = f"{cat}:\n"
        if marker not in text:
            print(f"category {cat!r} not found in {path}", file=sys.stderr)
            return 1
        idx = text.index(marker) + len(marker)
        text = text[:idx] + line + "\n" + text[idx:]
        path.write_text(text, encoding="utf-8")
        print(f"written to {path}")
    return 0


def _slug_id(url: str) -> str:
    from urllib.parse import urlsplit

    host = urlsplit(url).netloc.replace("www.", "").split(".")[0]
    return f"{host}_{abs(hash(url)) % 10**6:06d}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmradar", description="LLM Radar CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="create tables and sync sources.yaml").set_defaults(func=cmd_init_db)

    sub.add_parser("refresh-gpu", help="refresh live GPU rental prices into the cache").set_defaults(
        func=cmd_refresh_gpu
    )

    sub.add_parser("translate-news", help="translate the latest news into Persian").set_defaults(
        func=cmd_translate_news
    )

    ing = sub.add_parser("ingest", help="run ingesters")
    ing_sub = ing.add_subparsers(dest="target", required=True)
    orx = ing_sub.add_parser("openrouter", help="ingest OpenRouter models + endpoints")
    orx.add_argument("--no-endpoints", action="store_true", help="skip per-provider endpoints")
    orx.add_argument("--endpoint-budget", type=int, default=None, help="max models to fetch endpoints for")
    orx.add_argument("--force", action="store_true", help="ignore content-hash/ETag short-circuit")
    orx.set_defaults(func=cmd_ingest_openrouter)

    fdp = ing_sub.add_parser("feeds", help="ingest RSS/JSON news feeds")
    fdp.add_argument("--category", help="comma-separated categories: news,official,community,hubs")
    fdp.add_argument("--limit", type=int, help="max sources this pass")
    fdp.set_defaults(func=cmd_ingest_feeds)

    alp = ing_sub.add_parser("all", help="OpenRouter + news feeds in one pass")
    alp.add_argument("--no-endpoints", action="store_true")
    alp.add_argument("--endpoint-budget", type=int, default=None)
    alp.set_defaults(func=cmd_ingest_all)

    lb = ing_sub.add_parser("leaderboards", help="ingest llm-stats leaderboard")
    lb.add_argument("--force", action="store_true")
    lb.set_defaults(func=cmd_ingest_leaderboards)

    src = sub.add_parser("sources", help="manage sources.yaml")
    src_sub = src.add_subparsers(dest="action", required=True)

    sl = src_sub.add_parser("list")
    sl.add_argument("--category")
    sl.set_defaults(func=cmd_sources_list)

    sv = src_sub.add_parser("validate")
    sv.add_argument("--category")
    sv.add_argument("--limit", type=int)
    sv.add_argument("--concurrency", type=int, default=8)
    sv.add_argument("--head", action="store_true", help="use HEAD instead of GET")
    sv.add_argument("--no-fetch", action="store_true", help="only parse the YAML")
    sv.set_defaults(func=cmd_sources_validate)

    sa = src_sub.add_parser("add", help="detect method for a URL and print/append a source line")
    sa.add_argument("url")
    sa.add_argument("--id")
    sa.add_argument("--category", default="hubs")
    sa.add_argument("--interval", type=int, default=900)
    sa.add_argument("--trust", type=int, default=5)
    sa.add_argument("--write", action="store_true", help="append to sources.yaml")
    sa.set_defaults(func=cmd_sources_add)

    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
