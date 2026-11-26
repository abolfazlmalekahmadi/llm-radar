from __future__ import annotations

from llmradar.families import family_names, family_of


def test_family_mapping():
    assert family_of("openai")[0] == "ChatGPT"
    assert family_of("anthropic")[0] == "Claude"
    assert family_of("google")[0] == "Gemini"
    assert family_of("meta-llama")[0] == "Llama"
    assert family_of("x-ai")[0] == "Grok"
    assert family_of("deepseek")[0] == "دیپ‌سیک"
    assert family_of("Alibaba Cloud / Qwen Team")[0] == "کوان"
    assert family_of("Moonshot AI")[0] == "GLM / Kimi"
    assert family_of("Mistral AI")[0] == "میسترال"


def test_unknown_falls_back():
    name, color = family_of("some-unknown-lab")
    assert name == "سایر"
    assert name in family_names()
