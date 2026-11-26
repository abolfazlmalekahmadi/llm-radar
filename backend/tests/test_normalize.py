from __future__ import annotations

from llmradar.normalize import (
    is_free_model,
    model_family_key,
    normalize_model_name,
    parse_modality,
    per_token_to_per_million,
    price_table_per_million,
)


def test_price_conversion_per_token_to_per_million():
    assert per_token_to_per_million("0.000002") == 2.0
    assert per_token_to_per_million(0.000000125) == 0.125
    assert per_token_to_per_million("0") == 0.0


def test_price_conversion_never_invents_a_number():
    assert per_token_to_per_million(None) is None
    assert per_token_to_per_million("") is None
    assert per_token_to_per_million("n/a") is None
    assert per_token_to_per_million("NaN") is None
    assert per_token_to_per_million("inf") is None


def test_price_table_drops_overrides_and_discount():
    raw = {
        "prompt": "0.000002",
        "completion": "0.000012",
        "discount": 0.5,
        "overrides": [{"min_prompt_tokens": 200000, "prompt": "0.000004"}],
        "web_search": "0.014",
    }
    table = price_table_per_million(raw)
    assert table == {"prompt": 2.0, "completion": 12.0, "web_search": 14000.0}
    assert "overrides" not in table and "discount" not in table


def test_model_name_normalization_and_family_key():
    assert normalize_model_name("DeepSeek  V4.1_Flash 1017") == "deepseek-v4.1-flash-1017"
    assert normalize_model_name("  Acme: Alpha-1 ") == "acme:-alpha-1"
    assert model_family_key("DeepSeek V4.1 Flash 1017") == "deepseek-v4.1-flash"
    assert model_family_key("acme/alpha-1-20260101") == "acme/alpha-1"


def test_parse_modality():
    assert parse_modality("text+image+file+audio+video->text") == (
        ["text", "image", "file", "audio", "video"],
        ["text"],
    )
    assert parse_modality("text->text+image") == (["text"], ["text", "image"])
    assert parse_modality(None) == ([], [])
    assert parse_modality("text") == ([], [])


def test_is_free_model():
    assert is_free_model("acme/beta-2:free")
    assert is_free_model("acme/x", {"prompt": "0", "completion": "0"})
    assert not is_free_model("acme/x", {"prompt": "0.000001", "completion": "0.000002"})
    assert not is_free_model("acme/x")
