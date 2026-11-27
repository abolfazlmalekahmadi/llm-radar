from __future__ import annotations

from sqlalchemy import func, select

from llmradar import events as ev
from llmradar.models import Event, Model, ModelHistory, RawItem, Source


def _model(session, mid: str, provider: str, **kw) -> Model:
    m = Model(id=mid, canonical_name=kw.get("name", mid), name_key=mid, provider=provider,
              openrouter_id=mid, context_length=kw.get("context_length", 128000),
              pricing_per_million={"prompt": 1.0, "completion": 2.0},
              supported_parameters=kw.get("supported_parameters", ["tools", "reasoning"]),
              is_open_weight=kw.get("is_open_weight", False), active=True)
    session.add(m)
    session.flush()
    return m


def test_new_model_severity_and_dedup(session):
    _model(session, "openai/gpt-9", "openai")
    _model(session, "tiny/lab-model", "tiny", context_length=8000)
    made = ev.generate_new_model_events(session, ["openai/gpt-9", "tiny/lab-model"], alert=True)
    assert len(made) == 2
    big = session.scalars(select(Event).where(Event.model_id == "openai/gpt-9")).one()
    assert big.severity == "CRITICAL" and big.type == "NEW_MODEL"
    assert big.payload["provider"] == "openai"
    # idempotent: no second event for the same model
    assert ev.generate_new_model_events(session, ["openai/gpt-9"], alert=True) == []
    assert session.scalar(select(func.count()).select_from(Event)) == 2


def test_bootstrap_never_alerts(session):
    _model(session, "openai/gpt-9", "openai")
    assert ev.generate_new_model_events(session, ["openai/gpt-9"], alert=False) == []
    assert session.scalar(select(func.count()).select_from(Event)) == 0


def test_board_new_model_and_dark_horse(session):
    made = ev.generate_board_new_model_events(session, [
        {"model_key": "acme/secret-1", "name": "Secret 1", "organization": "acme", "is_open_weight": False,
         "index_general": 57.0, "rank_overall": 8, "params": None, "dark_horse": True},
        {"model_key": "openai/x", "name": "GPT X", "organization": "openai", "is_open_weight": False,
         "index_general": 40.0, "rank_overall": 60, "params": None, "dark_horse": False},
        {"model_key": "nobody/z", "name": "Z", "organization": "nobody", "is_open_weight": False,
         "index_general": 20.0, "rank_overall": 300, "params": None, "dark_horse": False},
    ])
    titles = [e.title for e in made]
    assert "Dark horse: Secret 1" in titles
    dh = next(e for e in made if e.title.startswith("Dark horse:"))
    assert dh.severity == "CRITICAL" and dh.payload["dark_horse"] is True
    assert "New model (leaderboard signal): GPT X" in titles
    # unknown lab with no dark-horse flag is ignored
    assert all("nobody" not in (e.payload or {}).get("organization", "") for e in made)


def test_price_change_event(session):
    m = _model(session, "acme/x", "acme")
    h = ModelHistory(model_id=m.id, field="pricing.completion", old_value=2.0, new_value=3.0)
    session.add(h)
    session.flush()
    made = ev.generate_history_events(session, [h])
    assert len(made) == 1
    assert made[0].type == "PRICE_CHANGE" and made[0].severity == "MAJOR"  # +50%
    assert round(made[0].payload["percent"]) == 50


def test_news_keywords_major(session):
    session.add(Source(id="the_decoder", category="news", url="https://the-decoder.com/feed/", method="rss"))
    session.flush()
    major = RawItem(source_id="the_decoder", external_id="a", content_hash="ha",
                    title="Anthropic launches Claude 5", summary="A new frontier model.")
    plain = RawItem(source_id="the_decoder", external_id="b", content_hash="hb",
                    title="A quiet Tuesday", summary="Nothing happened.")
    session.add_all([major, plain])
    session.flush()
    made = ev.generate_news_events(session, [major, plain])
    types = {e.type for e in made}
    assert "MAJOR_NEWS" in types and "NORMAL_NEWS" in types
    assert all(not e.is_confirmed for e in made)  # news alone stays unconfirmed
