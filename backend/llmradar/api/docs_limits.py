"""Free-tier limits published in OpenRouter's docs.

IMPORTANT (spec §2): these are *documentation* numbers, not per-model values
from the API. OpenRouter's models/endpoints responses contain no RPM field
(`per_request_limits` is null for every model and endpoints expose none), so
the UI must label these distinctly from any API-provided number and must never
present them as per-model truth.
"""

from __future__ import annotations

from typing import Any

FREE_TIER: dict[str, Any] = {
    "provenance": "docs",  # never "api"
    "source_url": "https://openrouter.ai/docs/api-reference/limits",
    "retrieved_at": "2026-11-26",
    "label_fa": "محدودیت عمومی پلن رایگان (از مستندات)",
    "label_en": "Free-tier limit (from docs — not the API)",
    "requests_per_minute": 20,
    "requests_per_day_under_10_credits": 50,
    "requests_per_day_at_least_10_credits": 1000,
    "note_fa": "این اعداد عمومی پلن رایگان‌اند و مخصوص مدل نیستند؛ OpenRouter چنین فیلدی را در API برنمی‌گرداند.",
    "note_en": "Account-wide free-tier figures, not per-model. OpenRouter returns no such field in its API.",
}

# Convenience object embedded into serialized free models.
FREE_TIER_NOTE = FREE_TIER
