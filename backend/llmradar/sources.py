from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .config import get_settings

CATEGORIES = ("hubs", "official", "leaderboards", "news", "community")
METHODS = ("api", "rss", "sitemap", "html", "headless")


@dataclass
class SourceSpec:
    id: str
    category: str
    url: str
    method: str
    interval: int
    trust: int
    note: str | None = None

    @property
    def host(self) -> str:
        return urlsplit(self.url).netloc

    @property
    def is_template(self) -> bool:
        """True for URLs with {author}/{slug} placeholders (per-model endpoints)."""
        return "{" in self.url


class SourceConfigError(ValueError):
    pass


def load_sources(path: Path | str | None = None) -> list[SourceSpec]:
    path = Path(path) if path else get_settings().sources_file
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    specs: list[SourceSpec] = []
    seen: set[str] = set()
    for category, items in raw.items():
        if category not in CATEGORIES:
            continue
        for item in items or []:
            sid = item.get("id")
            if not sid:
                raise SourceConfigError(f"source in category {category!r} is missing an id")
            if sid in seen:
                raise SourceConfigError(f"duplicate source id: {sid}")
            seen.add(sid)
            method = item.get("method", "api")
            if method not in METHODS:
                raise SourceConfigError(f"source {sid}: unknown method {method!r}")
            specs.append(
                SourceSpec(
                    id=sid,
                    category=category,
                    url=item["url"],
                    method=method,
                    interval=int(item.get("interval", 900)),
                    trust=int(item.get("trust", 5)),
                    note=item.get("note"),
                )
            )
    return specs


def sources_by_id(specs: list[SourceSpec]) -> dict[str, SourceSpec]:
    return {s.id: s for s in specs}
