"""Provider → human-friendly family + brand colour (used by the radar legend)."""

from __future__ import annotations

# (display name, colour, lowercase tokens that match a provider or an org name)
FAMILIES: list[tuple[str, str, tuple[str, ...]]] = [
    ("Mistral", "#fb7185", ("mistral",)),
    ("DeepSeek", "#60a5fa", ("deepseek",)),
    ("Qwen", "#fbbf24", ("qwen", "alibaba", "tongyi")),
    ("Z.ai / Kimi", "#38bdf8", ("z-ai", "zai", "z.ai", "glm", "moonshot", "kimi", "minimax",
                                "bytedance", "doubao", "baidu", "ernie", "tencent", "hunyuan", "stepfun")),
    ("Grok", "#f472b6", ("x-ai", "xai")),
    ("Llama", "#a855f7", ("meta-llama", "meta")),
    ("Gemini", "#34d399", ("google", "deepmind")),
    ("Claude", "#f59e0b", ("anthropic",)),
    ("ChatGPT", "#22d3ee", ("openai",)),
]
FALLBACK = ("Other", "#94a3b8", ())


def family_of(value: str | None) -> tuple[str, str]:
    """Return (family_name, colour) for a provider slug or an organisation name."""
    v = (value or "").strip().lower()
    for name, color, tokens in FAMILIES:
        if any(t in v for t in tokens):
            return name, color
    return FALLBACK[0], FALLBACK[1]


def family_names() -> list[str]:
    return [f[0] for f in FAMILIES] + [FALLBACK[0]]
