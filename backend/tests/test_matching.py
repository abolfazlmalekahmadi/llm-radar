from __future__ import annotations

from llmradar.matching import build_index, importance_tier, key_family, key_full, match


class _E:
    def __init__(self, name: str, index: float, rank: int):
        self.name = name
        self.index_general = index
        self.rank_overall = rank


def test_keys_ignore_provider_and_punctuation():
    assert key_full("Anthropic: Claude Opus 5.5") == key_full("Claude Opus 5.5")
    assert key_full("OpenAI: GPT-6.2 Astra") == key_full("GPT 6.2 Astra")


def test_family_key_drops_date():
    assert key_family("Acme: Model 20260101") == key_family("Model")


def test_match_and_index():
    idx = build_index([_E("Claude Opus 5.5", 58.0, 4)])
    assert match("Anthropic: Claude Opus 5.5", idx).rank_overall == 4
    assert match("Unknown: Thing", idx) is None


def test_importance_tier():
    assert importance_tier(2) == 3
    assert importance_tier(8) == 2
    assert importance_tier(25) == 1
    assert importance_tier(100) == 0
    assert importance_tier(None) == 0
