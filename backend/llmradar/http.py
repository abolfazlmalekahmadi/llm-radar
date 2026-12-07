from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import Settings, get_settings
from .logging_setup import get_logger

log = get_logger("llmradar.http")


@dataclass
class FetchResult:
    url: str
    status: int = 0
    final_url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    content: bytes = b""
    not_modified: bool = False
    etag: str | None = None
    last_modified: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and 200 <= self.status < 300

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", "replace")

    def json(self) -> Any:
        import json

        return json.loads(self.content.decode("utf-8", "replace"))


class Fetcher:
    """HTTP client honouring the crawling rules (spec §4.2, §4.6):

    - explicit User-Agent
    - ETag / If-Modified-Since conditional requests
    - per-host rate limit (default 1 request / 2s)
    - retries with exponential backoff on 429/5xx/timeouts
    """

    def __init__(self, settings: Settings | None = None, client: httpx.AsyncClient | None = None):
        self.settings = settings or get_settings()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            headers={"User-Agent": self.settings.user_agent, "Accept": "*/*"},
            timeout=self.settings.http_timeout,
            follow_redirects=True,
        )
        self._last_hit: dict[str, float] = {}
        self._host_locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> Fetcher:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _throttle(self, host: str) -> None:
        interval = self.settings.domain_min_interval
        if interval <= 0:
            return
        lock = self._host_locks.setdefault(host, asyncio.Lock())
        async with lock:
            last = self._last_hit.get(host, 0.0)
            wait = interval - (time.monotonic() - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_hit[host] = time.monotonic()

    async def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        method: str = "GET",
        json_body: Any | None = None,
    ) -> FetchResult:
        host = urlsplit(url).netloc
        headers: dict[str, str] = {}
        content: bytes | None = None
        if json_body is not None:
            import json as _json

            headers["Content-Type"] = "application/json"
            content = _json.dumps(json_body).encode("utf-8")
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        attempts = max(1, self.settings.http_max_retries)
        last_err: str | None = None
        for attempt in range(attempts):
            await self._throttle(host)
            try:
                resp = await self._client.request(method, url, headers=headers, content=content)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(2**attempt, 30))
                continue

            if resp.status_code == 304:
                return FetchResult(
                    url=url,
                    status=304,
                    final_url=str(resp.url),
                    headers=dict(resp.headers),
                    not_modified=True,
                    etag=resp.headers.get("etag"),
                    last_modified=resp.headers.get("last-modified"),
                )

            if resp.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                last_err = f"HTTP {resp.status_code}"
                await asyncio.sleep(min(2**attempt, 30))
                continue

            return FetchResult(
                url=url,
                status=resp.status_code,
                final_url=str(resp.url),
                headers=dict(resp.headers),
                content=resp.content,
                etag=resp.headers.get("etag"),
                last_modified=resp.headers.get("last-modified"),
            )

        log.warning("fetch failed after %d attempts: %s (%s)", attempts, url, last_err)
        return FetchResult(url=url, status=0, error=last_err or "fetch failed")

    async def get_json(self, url: str, **kw: Any) -> FetchResult:
        return await self.fetch(url, **kw)

    async def post_json(self, url: str, payload: Any, **kw: Any) -> FetchResult:
        return await self.fetch(url, method="POST", json_body=payload, **kw)
