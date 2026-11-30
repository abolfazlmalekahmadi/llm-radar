from __future__ import annotations

from fastapi.testclient import TestClient

from llmradar.api.app import app
from llmradar.db import get_db
from llmradar.models import Model, Source


def _seed(session) -> None:
    session.add(
        Model(
            id="acme/alpha-1",
            canonical_name="Acme: Alpha 1",
            name_key="acme:-alpha-1",
            provider="acme",
            openrouter_id="acme/alpha-1",
            context_length=128000,
            max_completion_tokens=8192,
            pricing={"prompt": "0.000001", "completion": "0.000002"},
            pricing_per_million={"prompt": 1.0, "completion": 2.0},
            supported_parameters=["tools", "reasoning"],
            is_free=False,
            active=True,
            raw_payload={"id": "acme/alpha-1", "extra_field_the_api_returned": True},
        )
    )
    session.add(Source(id="openrouter_models", category="hubs", url="https://openrouter.ai/api/v1/models", method="api", trust=10))
    session.commit()


def test_health_models_and_detail(session):
    _seed(session)

    def _override():
        yield session

    app.dependency_overrides[get_db] = _override
    try:
        client = TestClient(app)

        health = client.get("/health").json()
        assert health["models"] == 1
        assert health["sources"] == 1

        listing = client.get("/api/v1/models").json()
        assert listing["total"] == 1
        assert listing["items"][0]["pricing_per_million"]["completion"] == 2.0
        assert listing["items"][0]["capabilities"]["tools"] is True

        detail = client.get("/api/v1/models/acme/alpha-1").json()
        assert detail["id"] == "acme/alpha-1"
        # every raw field survives to the API (spec §2)
        assert detail["raw_payload"]["extra_field_the_api_returned"] is True
        # no fabricated rate limit for non-free models
        assert detail["free_tier_note"] is None

        sources = client.get("/api/v1/sources").json()
        assert sources["count"] == 1
        assert sources["items"][0]["trust"] == 10

        missing = client.get("/api/v1/models/does/not/exist")
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_model_detail_and_radar_enrich_alias(session):
    from llmradar.models import LeaderboardEntry

    session.add(Model(
        id="~acme/pro-latest", canonical_name="Acme: Pro Latest", name_key="pro-latest",
        provider="acme", openrouter_id="~acme/pro-latest", context_length=1_000_000, active=True,
        alias_target={"name": "Acme: Pro 3", "slug": "acme/pro-3"},
        architecture_raw={"modality": "text->text", "tokenizer": "Router"},
    ))
    session.add(LeaderboardEntry(
        source_id="llm_stats_leaderboard", model_key="pro3", name="Pro 3",
        organization="Acme", params=2_800_000_000_000, index_general=53.9, rank_overall=9,
        release_date="2026-10-23", indices={"index_code": 40.0, "index_math": 30.0},
    ))
    session.commit()

    def _override():
        yield session

    app.dependency_overrides[get_db] = _override
    try:
        client = TestClient(app)
        detail = client.get("/api/v1/models/~acme/pro-latest").json()
        lb = detail["leaderboard"]
        assert lb["params"] == 2_800_000_000_000        # pulled from the alias target
        assert lb["rank_overall"] == 9 and lb["indices"]["code"] == 40.0

        radar = client.get("/api/v1/radar").json()
        it = next(i for i in radar["items"] if i["id"] == "~acme/pro-latest")
        assert it["alias_of"] == "Acme: Pro 3"
        assert it["lb_params"] == 2_800_000_000_000 and it["lb_rank"] == 9
        assert it["arch"]["tokenizer"] == "Router"
    finally:
        app.dependency_overrides.clear()
