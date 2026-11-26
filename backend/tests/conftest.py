from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from llmradar.db import Base
from llmradar.http import FetchResult

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@dataclass
class FakeFetcher:
    """Stands in for Fetcher in tests: no network, deterministic responses."""

    responses: dict[str, Any] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    async def fetch(self, url: str, *, etag: str | None = None,
                    last_modified: str | None = None, method: str = "GET") -> FetchResult:
        self.calls.append(url)
        data = self.responses.get(url)
        if data is None:
            return FetchResult(url=url, status=404, error="HTTP 404")
        if isinstance(data, bytes):
            content = data
        else:
            content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        return FetchResult(url=url, status=200, final_url=url, content=content, headers={})

    async def __aenter__(self) -> FakeFetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def close(self) -> None:
        return None


@pytest.fixture
def engine():
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine) -> Session:
    sm = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)
    s = sm()
    yield s
    s.close()
