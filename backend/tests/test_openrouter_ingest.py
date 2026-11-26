from __future__ import annotations

import copy

from sqlalchemy import func, select

from llmradar.config import Settings
from llmradar.ingest.openrouter import OpenRouterIngestor
from llmradar.models import Model, ModelEndpoint, ModelHistory

from .conftest import FakeFetcher, load_fixture

MODELS_URL = "https://openrouter.ai/api/v1/models"
EP = MODELS_URL + "/{}/endpoints"


def _settings() -> Settings:
    return Settings(database_url="sqlite://", domain_min_interval=0)


async def test_bootstrap_new_model_and_price_change(session):
    payload = load_fixture("openrouter_models.json")
    ing = OpenRouterIngestor(session, fetcher=FakeFetcher({MODELS_URL: payload}), settings=_settings())

    # 1) bootstrap: everything is new, nothing to alert on
    r1 = await ing.ingest(fetch_endpoints=False)
    assert r1.status == "ok"
    assert sorted(r1.new_model_ids) == ["acme/alpha-1", "acme/beta-2:free", "zeta/gamma-3"]
    assert session.scalar(select(func.count()).select_from(Model)) == 3
    assert session.scalar(select(func.count()).select_from(ModelHistory)) == 0

    # flags + per-1M pricing projection
    beta = session.get(Model, "acme/beta-2:free")
    assert beta.is_free is True
    assert beta.is_open_weight is True
    alpha = session.get(Model, "acme/alpha-1")
    assert alpha.pricing_per_million == {"prompt": 1.0, "completion": 2.0, "input_cache_read": 0.1}
    assert alpha.max_completion_tokens == 8192
    # raw payload kept verbatim (every field survives)
    assert alpha.raw_payload["architecture"]["tokenizer"] == "Test"

    # 2) identical pass -> short-circuited by content hash
    r2 = await ing.ingest(fetch_endpoints=False)
    assert r2.status == "not_modified"

    # 3) a price change produces exactly one pricing history row
    payload2 = copy.deepcopy(payload)
    payload2["data"][0]["pricing"]["completion"] = "0.000003"
    ing2 = OpenRouterIngestor(session, fetcher=FakeFetcher({MODELS_URL: payload2}), settings=_settings())
    r3 = await ing2.ingest(fetch_endpoints=False)
    assert r3.status == "ok"
    assert r3.history_rows == 1
    rows = session.scalars(
        select(ModelHistory).where(
            ModelHistory.model_id == "acme/alpha-1",
            ModelHistory.field == "pricing.completion",
        )
    ).all()
    assert len(rows) == 1
    assert rows[0].old_value == 2.0
    assert rows[0].new_value == 3.0

    # 4) a newly-appearing id is reported as new
    payload3 = copy.deepcopy(payload2)
    payload3["data"].append(
        {
            "id": "newco/delta-4",
            "name": "NewCo: Delta 4",
            "created": 1767300000,
            "context_length": 64000,
            "architecture": {"modality": "text->text"},
            "pricing": {"prompt": "0.0000005", "completion": "0.000001"},
            "top_provider": {"context_length": 64000, "max_completion_tokens": 2048, "is_moderated": False},
            "supported_parameters": ["tools"],
        }
    )
    ing3 = OpenRouterIngestor(session, fetcher=FakeFetcher({MODELS_URL: payload3}), settings=_settings())
    r4 = await ing3.ingest(fetch_endpoints=False)
    assert r4.new_model_ids == ["newco/delta-4"]

    # 5) dropping a model marks it inactive and records history
    payload4 = {"data": [m for m in payload3["data"] if m["id"] != "acme/alpha-1"]}
    ing4 = OpenRouterIngestor(session, fetcher=FakeFetcher({MODELS_URL: payload4}), settings=_settings())
    r5 = await ing4.ingest(fetch_endpoints=False)
    assert "acme/alpha-1" in r5.removed_model_ids
    assert session.get(Model, "acme/alpha-1").active is False


async def test_endpoint_ingest_stores_providers(session):
    models = load_fixture("openrouter_models.json")
    eps = load_fixture("openrouter_endpoints_acme_alpha_1.json")
    empty = {"data": {"endpoints": []}}
    fetcher = FakeFetcher(
        {
            MODELS_URL: models,
            EP.format("acme/alpha-1"): eps,
            EP.format("acme/beta-2:free"): empty,
            EP.format("zeta/gamma-3"): empty,
        }
    )
    ing = OpenRouterIngestor(session, fetcher=fetcher, settings=_settings())
    report = await ing.ingest(fetch_endpoints=True, endpoint_budget=0)

    assert report.endpoints_fetched == 3
    rows = session.scalars(
        select(ModelEndpoint).where(ModelEndpoint.model_id == "acme/alpha-1")
    ).all()
    assert len(rows) == 2
    wafer = next(e for e in rows if e.provider_name == "Wafer")
    assert wafer.pricing_per_million["prompt"] == 0.5
    assert wafer.pricing_per_million["completion"] == 1.5
    assert wafer.discount == 0.25
    assert wafer.quantization == "fp8"
    assert wafer.throughput_last_30m == 88.4
    assert wafer.service_tier == "priority"
    # no rate-limit field is invented anywhere
    assert not hasattr(wafer, "rate_limit")
