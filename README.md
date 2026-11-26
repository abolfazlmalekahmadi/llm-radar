# LLM Radar — ایستگاه فرماندهی زندهٔ دنیای LLM

A live mission-control for the LLM world: it continuously crawls the key LLM
sources, announces new models with an urgent alert (sound + visual + Telegram),
boldly flags the news that matters, and shows **every field OpenRouter returns**
for each model — prices, context, capabilities, providers, limits and history.

- **Web app** — the full, live, visual experience (radar, live feed, ticker).
- **Telegram bot** — news and alerts only, one-way (no chat, no Q&A).
- **Source of truth for models & prices:** OpenRouter. Every other source is for
  confirmation, news and early signal.

> Status: **Stages 1–2 are implemented and tested** (project skeleton + Docker +
> DB + `sources.yaml`, and the OpenRouter ingester with raw storage + history).
> See [Delivery stages](#delivery-stages) for what is done and what is next.

---

## Quick start (one command)

```bash
cp .env.example .env      # optional: fill in keys
docker compose up --build
```

That starts PostgreSQL, runs migrations, the API (`:8000`) and the scheduler.
The scheduler bootstraps the OpenRouter catalogue on first run (all existing
models are stored **without** alerts — see Bootstrap below).

### Local run without Docker

A SQLite file is used by default, so no database server is needed:

```bash
cd backend
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
llmradar init-db                      # create tables + sync sources.yaml
llmradar ingest openrouter            # one ingest pass (models + endpoints)
uvicorn llmradar.api.app:app --reload # API on :8000
python -m llmradar.scheduler          # optional: continuous crawling
```

---

## What the reconnaissance found (spec §2)

The DB design follows the **real** responses, not assumptions:

- `GET /api/v1/models` → `{data:[…], total_count, links}`. Per model:
  `id, canonical_slug, name, created, description, context_length, hugging_face_id,
  knowledge_cutoff, expiration_date, architecture{modality, input_modalities,
  output_modalities, tokenizer, instruct_type}, pricing{prompt, completion, image,
  image_output, audio, audio_output, input_audio_cache, input_cache_read,
  input_cache_write, input_cache_write_1h, web_search, internal_reasoning, overrides[]},
  top_provider{context_length, max_completion_tokens, is_moderated},
  supported_parameters[], default_parameters{}, reasoning{…}, benchmarks{…},
  alias_target, supported_voices, links.details, endpoints[]`.
- `GET /api/v1/models/{author}/{slug}/endpoints` → per-provider rows:
  `provider_name, tag, service_tier, quantization, context_length,
  max_completion_tokens, max_prompt_tokens, pricing{prompt, completion,
  input_cache_read, discount}, supported_parameters[], supports_tool_choice{},
  uptime_last_{5m,30m,1d}, latency_last_30m, throughput_last_30m, status,
  supports_implicit_caching, native_tools, supports_voice_cloning,
  supports_image_reference, supports_diarization, …`.

**Two hard facts that shape correctness:**

1. `per_request_limits` is `null` for **every** model, and endpoints expose **no
   RPM field**. So we **never invent a rate limit** (spec §2). The only rate
   number shown is the account-wide *free-tier* limit published in OpenRouter's
   docs, and the UI labels it *“محدودیت عمومی پلن رایگان (از مستندات)”* — visibly
   different from any API-provided number. See `llmradar/api/docs_limits.py`.
2. Provider pricing carries a `discount` field and model pricing carries
   time-windowed `overrides` — both are stored and surfaced, never dropped.

`raw_payload` (jsonb) holds the full JSON of every model and endpoint, so a new
field the API starts returning is never lost (spec §2).

---

## Architecture

```
sources.yaml ──► Fetcher (UA, ETag, per-host rate limit, retry/backoff)
                    │
                    ├─► OpenRouter ingester ──► models / model_endpoints
                    │                              │
                    │                              ├─► model_history  (price/context/provider diffs)
                    │                              └─► raw_items      (raw snapshots, hashed)
                    │
   (stage 3+)  RSS / API / HTML / headless fetchers ──► raw_items
                    │
   (stage 4)  event engine: normalizer → dedup → severity → LLM classifier ──► events / event_sources
                    │
   (stage 5)  Telegram sender ──► alerts          (stage 6+)  Web UI  ──► SSE /api/v1/stream
```

### Layout

```
.
├── docker-compose.yml        # db + migrate + api + scheduler
├── sources.yaml              # every crawler target (add sources by editing this file)
├── backend/
│   ├── llmradar/
│   │   ├── config.py         # Settings (LLMRADAR_* env)
│   │   ├── db.py             # engine / session (SQLite local, Postgres in prod)
│   │   ├── models.py         # 11 tables: sources, fetch_runs, raw_items, models,
│   │   │                     #   model_endpoints, model_history, events, event_sources,
│   │   │                     #   alerts, subscribers
│   │   ├── normalize.py      # price per-1M, name normalization, modality parsing
│   │   ├── http.py           # polite Fetcher (rules in spec §4.2/§4.6)
│   │   ├── sources.py        # sources.yaml loader
│   │   ├── hashing.py
│   │   ├── ingest/openrouter.py
│   │   ├── scheduler.py      # APScheduler wiring
│   │   ├── cli.py            # init-db | ingest openrouter | sources list|validate|add
│   │   └── api/              # FastAPI app + SSE
│   ├── alembic/              # migrations
│   └── tests/                # unit + integration (JSON fixtures)
└── web/                      # Next.js UI (stage 6+)
```

---

## Database (spec §8)

`models` stores the canonical model (flattened hot fields **plus** structured
jsonb: `pricing`, `pricing_per_million`, `supported_parameters`, `reasoning`,
`benchmarks`, `top_provider`, `alias_target`, `architecture_raw`, and the whole
`raw_payload`). `model_endpoints` stores one row per provider. `model_history`
records every change to a tracked field (`context_length`, `max_completion_tokens`,
`canonical_name`, `modality`, `expiration_date`, `is_moderated`, `active`, and
each `pricing.*` key as USD per 1M) with `old`/`new` and `changed_at`.

All tables (`events`, `event_sources`, `alerts`, `subscribers`) are created now
so later stages slot in without migration churn.

---

## Crawling rules implemented (spec §4)

- Prioritised methods `api > rss > sitemap > html > headless` (`sources.yaml`).
- Explicit `User-Agent`, timeouts, **per-host rate limit** (default 1 req / 2s),
  **retry with exponential backoff** on 429/5xx/timeouts.
- **Conditional requests**: `If-None-Match` / `If-Modified-Since`, plus a content
  hash so an unchanged snapshot is not reprocessed.
- **Circuit breaker**: consecutive failures park a source and mark it unhealthy;
  one broken source never stops the others (`llmradar/cli.py sources validate`).
- Only title/short summary/date/link are stored for news — not full articles.

---

## CLI

```bash
llmradar init-db
llmradar ingest openrouter [--no-endpoints] [--endpoint-budget N] [--force]
llmradar sources list [--category hubs]
llmradar sources validate [--category official] [--limit 10] [--head] [--no-fetch]
llmradar sources add https://example.com/feed.xml [--write]
```

## API

`GET /health` · `GET /api/v1/stats` · `GET /api/v1/models` (filter/sort/paginate)
· `GET /api/v1/models/{id}` (full spec sheet, incl. `raw_payload` + endpoints)
· `GET /api/v1/models/{id}/history` · `GET /api/v1/events` · `GET /api/v1/sources`
· `GET /api/v1/stream` (SSE).

---

## Delivery stages

1. **Done — Skeleton + Docker + DB + `sources.yaml`.** Compose stack, SQLAlchemy
   models for all 11 tables, Alembic, CLI, full source registry.
2. **Done — OpenRouter ingest + raw + history.** `/models` and per-provider
   `/endpoints`, `raw_payload` for every model/endpoint, `model_history` diffs,
   removed-model detection.
3. *Next* — RSS/API fetchers, then HTML/headless, + source validation/discovery.
4. Event engine + normalizer + dedup + severity + LLM classifier.
5. Telegram bot (send-only).
6. Web: live feed + ticker + model page + Model Tracker.
7. Radar + alert sequence + compare + Timeline.
8. Source-health dashboard + settings.
9. Tests, README, `add_source`.

## Tests

```bash
cd backend && pytest -q
```

Covers price conversion / name normalization / modality parsing, `sources.yaml`
integrity, and the full OpenRouter ingest lifecycle (bootstrap → new model →
price change → model removed → provider endpoints) against JSON fixtures, plus
the API surface.
