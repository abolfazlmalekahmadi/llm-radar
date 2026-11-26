"""Quality gate — keep the radar/feed free of test repos and spam uploads.

The offender we saw, ``SAD1DXZDCQ/MyAwesomeModel-TestRepo``, is a HuggingFace
test upload that reached us via ``hf_new_models``. Nothing here should ever
surface as an event, a radar blip, or a Telegram message.
"""

from __future__ import annotations

import re
from typing import Any

# Substrings that mark a title/repo as junk (matched case-insensitively).
JUNK_SUBSTRINGS = (
    "testrepo", "test-repo", "test_repo", "myawesomemodel", "my-awesome-model",
    "my_awesome_model", "awesomemodel", "hello-world", "helloworld", "do-not-use",
    "delete-me", "deleteme", "dummy", "qwerty", "asdf", "foobar", "foo-bar",
    "playground", "sandbox", "scratchpad", "copy-of", "untitled", "test-model",
    "test_model", "just-test", "justtest",
)

# Authors that are just a random string (HF spam/test style, e.g. "SAD1DXZDCQ").
_RANDOM_AUTHOR = re.compile(r"^[A-Z0-9]{8,}$")

# HuggingFace orgs we trust enough to keep regardless of download counts.
KNOWN_HF_ORGS = {
    "deepseek-ai", "qwen", "meta-llama", "google", "microsoft", "mistralai",
    "nvidia", "moonshotai", "zai-org", "minimaxai", "minimax", "tencent", "baidu",
    "ibm-granite", "allenai", "tiiuae", "stabilityai", "openai", "anthropic",
    "cohere", "ai21labs", "bytedance", "stepfun-ai", "inclusionai", "upstage",
    "xai-org", "liquid-ai", "nousresearch", "zzz-org", "prime-intellect",
    "rednote-hilab", "open-thoughts", "m-a-p", "ai2", "xiaomi", "swiss-ai",
}


def author_of(name: str) -> str:
    return (name or "").split("/", 1)[0]


def is_junk_title(title: str | None) -> bool:
    low = (title or "").lower()
    return any(s in low for s in JUNK_SUBSTRINGS)


def is_junk_text(text: str | None) -> bool:
    """Conservative check usable on any source's title/summary."""
    if not text:
        return False
    low = text.lower()
    return any(s in low for s in JUNK_SUBSTRINGS)


def is_junk_hf_model(m: dict[str, Any]) -> bool:
    """True when a HuggingFace model row looks like a test/spam upload."""
    name = str(m.get("id") or m.get("modelId") or "")
    if not name:
        return True
    author = author_of(name).lower()
    if author in KNOWN_HF_ORGS:
        return False
    if is_junk_title(name):
        return True
    if _RANDOM_AUTHOR.match(author_of(name)):
        return True
    downloads = m.get("downloads") or 0
    likes = m.get("likes") or 0
    try:
        low_signal = int(downloads) < 5 and int(likes) < 2
    except (TypeError, ValueError):
        low_signal = True
    return low_signal
