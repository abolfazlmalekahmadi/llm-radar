from __future__ import annotations

from llmradar.sources import CATEGORIES, load_sources, sources_by_id


def test_sources_yaml_loads_every_category():
    specs = load_sources()
    assert len(specs) >= 100
    cats = {s.category for s in specs}
    for c in CATEGORIES:
        assert c in cats


def test_openrouter_is_the_trusted_hub():
    by_id = sources_by_id(load_sources())
    assert by_id["openrouter_models"].trust == 10
    assert by_id["openrouter_models"].method == "api"
    assert by_id["openrouter_models"].interval == 180


def test_template_source_detected():
    by_id = sources_by_id(load_sources())
    assert by_id["openrouter_endpoints"].is_template
    assert not by_id["openrouter_models"].is_template
