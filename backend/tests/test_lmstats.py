from __future__ import annotations

import copy
import json

from sqlalchemy import func, select

from llmradar.config import Settings
from llmradar.ingest.lmstats import LmStatsIngestor, extract_models, is_open_weight
from llmradar.models import Event, LeaderboardEntry

from .conftest import FakeFetcher

URL = "https://llm-stats.com/leaderboards/llm-leaderboard"

MODELS = [
    {"model_id": "m1", "canonical_model_id": "m1", "name": "Alpha", "organization": "OpenAI",
     "license": "proprietary", "index_general": 60.0, "context": 128000, "input_price": 5,
     "output_price": 10, "gpqa_score": 0.7},
    {"model_id": "m2", "canonical_model_id": "m2", "name": "Beta", "organization": "DeepSeek",
     "license": "mit", "index_general": 50.0, "context": 64000, "input_price": 0.5, "output_price": 1.5},
    {"model_id": "m3", "canonical_model_id": "m3", "name": "Gamma", "organization": "TinyLab",
     "license": "mit", "index_general": 40.0},
]


def _html(models: list[dict]) -> str:
    # mimic a Next.js RSC push carrying the model rows as a JSON string
    payload = json.dumps(json.dumps(models))
    return f"<script>self.__next_f.push([1,{payload}])</script>"


def _settings() -> Settings:
    return Settings(database_url="sqlite://", domain_min_interval=0)


def test_extract_models_from_rsc():
    got = extract_models(_html(MODELS))
    assert {g["name"] for g in got} == {"Alpha", "Beta", "Gamma"}


def test_is_open_weight():
    assert is_open_weight("mit") and is_open_weight("apache_2_0")
    assert not is_open_weight("proprietary") and not is_open_weight(None) and not is_open_weight("unknown")


async def test_ingest_ranks_bootstrap_and_shifts(session):
    ing = LmStatsIngestor(session, fetcher=FakeFetcher({URL: _html(MODELS).encode()}), settings=_settings())
    r1 = await ing.ingest()
    assert r1.entries == 3
    assert r1.open_weight == 2
    assert r1.events_created == 0  # bootstrap never alerts

    a = session.scalars(select(LeaderboardEntry).where(LeaderboardEntry.model_key == "m1")).one()
    assert a.rank_overall == 1 and a.is_open_weight is False
    b = session.scalars(select(LeaderboardEntry).where(LeaderboardEntry.model_key == "m2")).one()
    assert b.rank_overall == 2 and b.is_open_weight is True
    assert b.scores.get("gpqa_score", "missing") in (None, "missing")

    # second run: m2 jumps to #1 → CRITICAL LEADERBOARD_SHIFT, and m4 appears
    mods = copy.deepcopy(MODELS)
    mods[0]["index_general"] = 45.0   # m1 drops
    mods[1]["index_general"] = 61.0   # m2 takes #1
    mods.append({"model_id": "m4", "canonical_model_id": "m4", "name": "Delta",
                 "organization": "DeepSeek", "license": "mit", "index_general": 55.0})
    ing2 = LmStatsIngestor(session, fetcher=FakeFetcher({URL: _html(mods).encode()}), settings=_settings())
    r2 = await ing2.ingest(force=True)
    assert r2.events_created >= 1

    shifts = session.scalars(select(Event).where(Event.type == "LEADERBOARD_SHIFT")).all()
    assert any(e.severity == "CRITICAL" and "Beta" in e.title for e in shifts)

    signals = session.scalars(
        select(Event).where(Event.type == "NEW_MODEL", Event.dedup_key.like("NEW_MODEL_SIGNAL:%"))
    ).all()
    assert any("Delta" in e.title and e.is_confirmed is False for e in signals)
    assert session.scalar(select(func.count()).select_from(Event)) >= 2
