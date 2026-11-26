from __future__ import annotations

from pathlib import Path

from llmradar.config import Settings
from llmradar.ingest.feed import FeedIngestor, strip_html

from .conftest import FakeFetcher

FIXTURES = Path(__file__).parent / "fixtures"


def _ing(session):
    return FeedIngestor(session, fetcher=FakeFetcher({}), settings=Settings(database_url="sqlite://"))


def test_strip_html_truncates_and_cleans():
    assert strip_html("<p>Hello <b>world</b></p>") == "Hello world"
    assert strip_html(None) is None
    assert len(strip_html("x" * 1000, 50)) == 50


def test_parse_rss_feed(session):
    content = (FIXTURES / "feed_sample.xml").read_bytes()
    items = _ing(session)._parse_feed(content)
    assert len(items) == 2
    first = items[0]
    assert first.title == "OpenAI introduces GPT-6, a new frontier model"
    assert first.url == "https://example.com/gpt6"
    assert first.summary == "A major release that raises the bar."
    assert first.published_at is not None
    assert first.published_at.year == 2026


def test_parse_hf_models_and_hn(session):
    hf = _ing(session)._parse_hf_models(
        [{"id": "acme/model", "createdAt": "2026-01-02T03:04:05.000Z", "likes": 3, "downloads": 10}]
    )
    assert hf[0].external_id == "acme/model"
    assert hf[0].url == "https://huggingface.co/acme/model"

    hn = _ing(session)._parse_hn({"hits": [{"objectID": "1", "title": "LLM news", "url": "https://x.test"}]})
    assert hn[0].external_id == "1" and hn[0].title == "LLM news"
