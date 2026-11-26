from __future__ import annotations

from llmradar.quality import is_junk_hf_model, is_junk_text


def test_the_offender_is_filtered():
    assert is_junk_hf_model({"id": "SAD1DXZDCQ/MyAwesomeModel-TestRepo"})
    assert is_junk_text("SAD1DXZDCQ/MyAwesomeModel-TestRepo")


def test_random_author_and_low_signal_dropped():
    assert is_junk_hf_model({"id": "ABCDEF1234/some-model", "downloads": 100, "likes": 50})
    assert is_junk_hf_model({"id": "someone/their-model", "downloads": 0, "likes": 0})


def test_known_orgs_and_signal_kept():
    assert not is_junk_hf_model({"id": "deepseek-ai/DeepSeek-V4", "downloads": 0, "likes": 0})
    assert not is_junk_hf_model({"id": "someone/popular-model", "downloads": 5000, "likes": 42})
