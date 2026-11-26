from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base
from .normalize import now_utc

# Cross-dialect JSON: JSONB on PostgreSQL, plain JSON (TEXT) elsewhere (SQLite in tests).
JsonType = JSON().with_variant(JSONB, "postgresql")


def _utcnow() -> dt.datetime:
    return now_utc()


# ---------------------------------------------------------------------------
# Sources & fetch bookkeeping
# ---------------------------------------------------------------------------


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)  # e.g. "openrouter_models"
    name: Mapped[str] = mapped_column(String(200), default="")
    category: Mapped[str] = mapped_column(String(40), default="hubs")  # hubs|official|leaderboards|news|community
    url: Mapped[str] = mapped_column(Text)
    method: Mapped[str] = mapped_column(String(20), default="api")  # api|rss|sitemap|html|headless
    interval: Mapped[int] = mapped_column(Integer, default=900)
    trust: Mapped[int] = mapped_column(Integer, default=5)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    healthy: Mapped[bool] = mapped_column(Boolean, default=True)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0)
    last_success_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_etag: Mapped[str | None] = mapped_column(String(300), nullable=True)
    last_modified: Mapped[str | None] = mapped_column(String(120), nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    runs: Mapped[list[FetchRun]] = relationship(back_populates="source", cascade="all, delete-orphan")


class FetchRun(Base):
    __tablename__ = "fetch_runs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    started_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running|ok|not_modified|error
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    items_found: Mapped[int] = mapped_column(Integer, default=0)
    new_items: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    source: Mapped[Source] = relationship(back_populates="runs")


class RawItem(Base):
    __tablename__ = "raw_items"
    __table_args__ = (
        UniqueConstraint("source_id", "external_id", "content_hash", name="uq_raw_items_source_ext_hash"),
        Index("ix_raw_items_published", "published_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    # e.g. the OpenRouter model id, an article guid, or "" when the source has none.
    external_id: Mapped[str] = mapped_column(String(400), default="", index=True)
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    raw: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)


# ---------------------------------------------------------------------------
# Canonical models (OpenRouter is the source of truth — spec §2, §8)
# ---------------------------------------------------------------------------


class Model(Base):
    __tablename__ = "models"

    # OpenRouter id when known (e.g. "openai/gpt-5.2"), else a generated canonical id.
    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    canonical_name: Mapped[str] = mapped_column(String(300), default="", index=True)
    name_key: Mapped[str] = mapped_column(String(300), default="", index=True)  # normalized for matching
    provider: Mapped[str] = mapped_column(String(80), default="", index=True)
    openrouter_id: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    canonical_slug: Mapped[str | None] = mapped_column(String(200), nullable=True, index=True)
    hugging_face_id: Mapped[str | None] = mapped_column(String(200), nullable=True)

    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    context_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_moderated: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    knowledge_cutoff: Mapped[str | None] = mapped_column(String(80), nullable=True)
    expiration_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    is_free: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    is_open_weight: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True, index=True)

    # Architecture (flattened + raw)
    modality: Mapped[str | None] = mapped_column(String(160), nullable=True)
    input_modalities: Mapped[list[str] | None] = mapped_column(JsonType, nullable=True)
    output_modalities: Mapped[list[str] | None] = mapped_column(JsonType, nullable=True)
    tokenizer: Mapped[str | None] = mapped_column(String(80), nullable=True)
    instruct_type: Mapped[str | None] = mapped_column(String(80), nullable=True)

    # Rich structured fields kept verbatim (spec §2: "every field must be stored")
    pricing: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    pricing_per_million: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    supported_parameters: Mapped[list[str] | None] = mapped_column(JsonType, nullable=True)
    default_parameters: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    reasoning: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    benchmarks: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    top_provider: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    alias_target: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    supported_voices: Mapped[Any | None] = mapped_column(JsonType, nullable=True)
    architecture_raw: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    raw_payload: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)

    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    endpoints: Mapped[list[ModelEndpoint]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )
    history: Mapped[list[ModelHistory]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelEndpoint(Base):
    __tablename__ = "model_endpoints"
    __table_args__ = (
        UniqueConstraint("model_id", "endpoint_name", name="uq_endpoint_model_name"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    endpoint_name: Mapped[str] = mapped_column(String(400))  # OpenRouter's per-provider "name"
    provider_name: Mapped[str] = mapped_column(String(120), index=True)
    tag: Mapped[str | None] = mapped_column(String(120), nullable=True)
    service_tier: Mapped[str | None] = mapped_column(String(60), nullable=True)
    quantization: Mapped[str | None] = mapped_column(String(40), nullable=True)

    context_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)

    pricing: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    pricing_per_million: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    discount: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uptime_last_5m: Mapped[float | None] = mapped_column(Float, nullable=True)
    uptime_last_30m: Mapped[float | None] = mapped_column(Float, nullable=True)
    uptime_last_1d: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_last_30m: Mapped[float | None] = mapped_column(Float, nullable=True)
    throughput_last_30m: Mapped[float | None] = mapped_column(Float, nullable=True)

    supported_parameters: Mapped[list[str] | None] = mapped_column(JsonType, nullable=True)
    supports_tool_choice: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    supports_implicit_caching: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    native_tools: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    supports_voice_cloning: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    supports_multiple_audio_references: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    supports_image_reference: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    supports_diarization: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    # NOTE: OpenRouter exposes no RPM/rate-limit field. We never invent one (spec §2);
    # free-plan limits are documented separately and labelled as such in the UI.
    raw_payload: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)

    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    model: Mapped[Model] = relationship(back_populates="endpoints")


class ModelHistory(Base):
    __tablename__ = "model_history"
    __table_args__ = (Index("ix_history_model_field", "model_id", "field"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"), index=True)
    field: Mapped[str] = mapped_column(String(80))  # pricing.completion, context_length, ...
    old_value: Mapped[Any | None] = mapped_column(JsonType, nullable=True)
    new_value: Mapped[Any | None] = mapped_column(JsonType, nullable=True)
    changed_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    source_id: Mapped[str | None] = mapped_column(String(120), nullable=True)

    model: Mapped[Model] = relationship(back_populates="history")


# ---------------------------------------------------------------------------
# Events & alerts (populated by the event engine — stage 4)
# ---------------------------------------------------------------------------

EVENT_TYPES = (
    "NEW_MODEL",
    "PRICE_CHANGE",
    "CONTEXT_CHANGE",
    "MODEL_REMOVED",
    "MODEL_EXPIRING",
    "LEADERBOARD_SHIFT",
    "MAJOR_NEWS",
    "NORMAL_NEWS",
)
SEVERITIES = ("CRITICAL", "MAJOR", "NORMAL")


class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    type: Mapped[str] = mapped_column(String(40), index=True)
    severity: Mapped[str] = mapped_column(String(20), default="NORMAL", index=True)
    status: Mapped[str] = mapped_column(String(20), default="NEW")  # NEW|CONFIRMED|UNCONFIRMED|ACKED
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    dedup_key: Mapped[str] = mapped_column(String(300), unique=True, index=True)
    model_id: Mapped[str | None] = mapped_column(
        ForeignKey("models.id", ondelete="SET NULL"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(Text, default="")
    summary_fa: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary_en: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    sources_count: Mapped[int] = mapped_column(Integer, default=0)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)
    notified_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sources: Mapped[list[EventSource]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )
    alerts: Mapped[list[Alert]] = relationship(back_populates="event", cascade="all, delete-orphan")


class EventSource(Base):
    __tablename__ = "event_sources"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    source_id: Mapped[str] = mapped_column(String(120))
    raw_item_id: Mapped[int | None] = mapped_column(
        ForeignKey("raw_items.id", ondelete="SET NULL"), nullable=True
    )
    url: Mapped[str | None] = mapped_column(Text, nullable=True)
    trust: Mapped[int] = mapped_column(Integer, default=5)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False)

    event: Mapped[Event] = relationship(back_populates="sources")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True)
    channel: Mapped[str] = mapped_column(String(30), default="telegram")  # telegram|web|email
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|sent|failed
    sent_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    acked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)

    event: Mapped[Event] = relationship(back_populates="alerts")


class Subscriber(Base):
    __tablename__ = "subscribers"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    channel: Mapped[str] = mapped_column(String(30), default="telegram")
    external_id: Mapped[str] = mapped_column(String(120), unique=True)  # telegram chat id
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    filters: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    quiet_hours: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


# ---------------------------------------------------------------------------
# Leaderboards (llm-stats and friends — spec §3 leaderboards)
# ---------------------------------------------------------------------------


class LeaderboardEntry(Base):
    """One model's row on a leaderboard snapshot (e.g. llm-stats)."""

    __tablename__ = "leaderboard_entries"
    __table_args__ = (
        UniqueConstraint("source_id", "model_key", name="uq_lb_source_model"),
        Index("ix_lb_rank", "source_id", "rank_overall"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(String(120), index=True)
    model_key: Mapped[str] = mapped_column(String(300))  # canonical_model_id / model_id / name
    name: Mapped[str] = mapped_column(String(300), index=True)
    organization: Mapped[str | None] = mapped_column(String(200), index=True)
    organization_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    organization_country: Mapped[str | None] = mapped_column(String(80), nullable=True)
    license: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_open_weight: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    params: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    training_tokens: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    context: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    release_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    announcement_date: Mapped[str | None] = mapped_column(String(40), nullable=True)
    multimodal: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    is_moe: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    knowledge_cutoff: Mapped[str | None] = mapped_column(String(40), nullable=True)
    input_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    output_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    throughput: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency: Mapped[float | None] = mapped_column(Float, nullable=True)

    scores: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    indices: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    index_general: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)

    rank_overall: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prev_rank_overall: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rank_updated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    snapshot_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    raw_payload: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
