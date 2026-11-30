from __future__ import annotations

from llmradar import chat
from llmradar.models import LeaderboardEntry, Model


def _lb(session, key, name, org, index, rank, *, open_weight=False,
        in_price=None, out_price=None, rel=None, indices=None):
    e = LeaderboardEntry(
        source_id="llm_stats_leaderboard", model_key=key, name=name, organization=org,
        index_general=index, rank_overall=rank, is_open_weight=open_weight,
        input_price=in_price, output_price=out_price, release_date=rel, indices=indices,
    )
    session.add(e)
    session.flush()
    return e


def _model(session, mid, name, provider, *, open_weight=False, prompt=None, completion=None, context=128000):
    m = Model(id=mid, canonical_name=name, name_key=mid, provider=provider, openrouter_id=mid,
              is_open_weight=open_weight, context_length=context, active=True,
              pricing_per_million={"prompt": prompt, "completion": completion})
    session.add(m)
    session.flush()
    return m


def test_catalogue_merges_board_and_models(session):
    _lb(session, "q35", "Qwen 3.5", "Alibaba/Qwen", 37.5, 103, open_weight=True, in_price=0.45, out_price=3.0)
    _model(session, "acme/only-or", "Acme: Solo 1", "acme", open_weight=True, prompt=0.2, completion=0.8)
    rows = chat._catalogue(session)
    names = {r["name"] for r in rows}
    assert {"Qwen 3.5", "Acme: Solo 1"} <= names
    solo = next(r for r in rows if r["name"] == "Acme: Solo 1")
    assert solo["index"] is None and solo["price_in"] == 0.2 and solo["source"] == "OpenRouter"


def test_search_models_by_family(session):
    _lb(session, "q35", "Qwen 3.5", "Alibaba/Qwen", 37.5, 103)
    _lb(session, "q38", "Qwen3.8 Flash", "Alibaba/Qwen", 46.96, 43)
    _lb(session, "gpt", "GPT-6.2 Astra", "OpenAI", 57.8, 5)
    rows = chat._catalogue(session)
    names = [h["name"] for h in chat.search_models(rows, "qwen 3.5")]
    assert "Qwen 3.5" in names and "Qwen3.8 Flash" in names
    assert "GPT-6.2 Astra" not in names


def test_top_models_filters(session):
    _lb(session, "a", "Alpha", "x", 50.0, 9, open_weight=True, in_price=0.1)
    _lb(session, "b", "Beta", "y", 55.0, 4, open_weight=False, in_price=5.0)
    _lb(session, "c", "Gamma", "z", 60.0, 1, open_weight=True, in_price=3.0)
    rows = chat._catalogue(session)
    assert [r["name"] for r in chat.top_models(rows, open_weight=True)] == ["Gamma", "Alpha"]
    assert [r["name"] for r in chat.top_models(rows, max_input_price=1.0)] == ["Alpha"]


def test_model_details_prefers_exact_and_lists_family(session):
    _lb(session, "q35", "Qwen 3.5", "Alibaba/Qwen", 37.5, 103, rel="2026-02-16")
    _lb(session, "q38", "Qwen3.8 Flash", "Alibaba/Qwen", 46.96, 43, rel="2026-08-26")
    rows = chat._catalogue(session)
    d = chat.model_details(rows, "Qwen 3.5")
    assert d["found"] and d["model"]["name"] == "Qwen 3.5"          # exact match wins
    versions = [v["name"] for v in d["family_versions_newest_first"]]
    assert versions[0] == "Qwen3.8 Flash"                            # newest first


def test_run_tool_dispatch(session):
    _lb(session, "q35", "Qwen 3.5", "Alibaba/Qwen", 37.5, 103)
    rows = chat._catalogue(session)
    out = chat._run_tool(rows, "search_models", {"query": "qwen"})
    assert out["models"] and out["models"][0]["name"] == "Qwen 3.5"
    assert chat._run_tool(rows, "nope", {})["error"]


def test_compare_models(session):
    _lb(session, "a", "Alpha", "x", 50.0, 9, in_price=1.0, out_price=2.0, open_weight=True)
    _lb(session, "b", "Beta", "y", 55.0, 4, in_price=2.0, out_price=4.0, open_weight=False)
    rows = chat._catalogue(session)
    c = chat.compare_models(rows, "Alpha", "Beta")
    assert c["found"] and c["better_index"] == "Beta"
    assert c["diff_b_minus_a"]["index"] == 5.0
    assert c["diff_b_minus_a"]["price_in"] == 1.0
    assert chat.compare_models(rows, "Alpha", "nope")["found"] is False


def test_better_than_recent(session):
    import datetime as dt

    today = dt.date.today()
    recent = (today - dt.timedelta(days=3)).isoformat()
    older = (today - dt.timedelta(days=60)).isoformat()
    _lb(session, "old", "Old 1", "x", 40.0, 50, rel=older)
    _lb(session, "new", "New 2", "x", 48.0, 20, rel=recent)      # better + fresh
    _lb(session, "mid", "Mid 1.5", "x", 41.0, 45, rel=older)     # better but old
    _lb(session, "worse", "Worse", "x", 30.0, 99, rel=recent)    # not better
    rows = chat._catalogue(session)

    names = [r["name"] for r in chat.better_than(rows, "Old 1")["better"]]
    assert "New 2" in names and "Mid 1.5" in names and "Worse" not in names

    fresh = chat.better_than(rows, "Old 1", since_days=14)["better"]
    fnames = [r["name"] for r in fresh]
    assert "New 2" in fnames and "Mid 1.5" not in fnames
    assert next(r for r in fresh if r["name"] == "New 2")["is_new"] is True


def test_run_tool_compare_and_better(session):
    _lb(session, "a", "Alpha", "x", 50.0, 9)
    _lb(session, "b", "Beta", "y", 55.0, 4)
    rows = chat._catalogue(session)
    assert chat._run_tool(rows, "compare_models", {"a": "Alpha", "b": "Beta"})["better_index"] == "Beta"
    assert chat._run_tool(rows, "better_than", {"name": "Alpha"})["better"][0]["name"] == "Beta"


def test_compare_models_domains(session):
    _lb(session, "a", "Alpha", "x", 50.0, 9, indices={"index_code": 30.0, "index_math": 50.0})
    _lb(session, "b", "Beta", "y", 52.0, 7, indices={"index_code": 45.0, "index_math": 40.0})
    rows = chat._catalogue(session)
    c = chat.compare_models(rows, "Alpha", "Beta")
    assert c["a"]["domains"] == {"code": 30.0, "math": 50.0}
    bd = c["by_domain"]
    assert bd["code"]["winner"] == "b" and bd["math"]["winner"] == "a"


def test_better_than_by_domain(session):
    _lb(session, "a", "Alpha", "x", 50.0, 9, indices={"index_code": 30.0, "index_math": 50.0})
    _lb(session, "b", "Beta", "y", 52.0, 7, indices={"index_code": 45.0, "index_math": 40.0})
    rows = chat._catalogue(session)
    # overall and by-code: Beta wins; by math: nothing beats Alpha
    assert [r["name"] for r in chat.better_than(rows, "Alpha")["better"]] == ["Beta"]
    assert [r["name"] for r in chat.better_than(rows, "Alpha", domain="code")["better"]] == ["Beta"]
    assert chat.better_than(rows, "Alpha", domain="math")["better"] == []
    # a domain the target has no score for is reported, not guessed
    miss = chat.better_than(rows, "Alpha", domain="vision")
    assert miss["found"] is False and "available_domains" in miss
    # dispatch through the tool layer
    out = chat._run_tool(rows, "better_than", {"name": "Alpha", "domain": "code"})
    assert out["better"][0]["metric"] == 45.0


def test_better_than_open_weight_filter(session):
    _lb(session, "t", "Target 1", "x", 40.0, 50)
    _lb(session, "c", "Closed 2", "y", 50.0, 10, open_weight=False)
    _lb(session, "o", "Open 3", "z", 48.0, 15, open_weight=True)
    rows = chat._catalogue(session)
    assert [r["name"] for r in chat.better_than(rows, "Target 1", open_weight=True)["better"]] == ["Open 3"]
    assert [r["name"] for r in chat.better_than(rows, "Target 1", open_weight=False)["better"]] == ["Closed 2"]
    out = chat._run_tool(rows, "better_than", {"name": "Target 1", "open_weight": True})
    assert out["better"][0]["open_weight"] is True
