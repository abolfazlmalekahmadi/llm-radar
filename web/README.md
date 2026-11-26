# LLM Radar — Web (stage 6+)

The Next.js mission-control UI lands here: the central **radar** (Hero), the
**live SSE feed** on the right, and the **price ticker** along the bottom, plus
the model *spec sheet*, Model Tracker, compare, Timeline, source-health
dashboard and settings.

It consumes the backend API:

- `GET /api/v1/stream` — SSE feed of new events (drives the NEW MODEL DETECTED
  alert sequence: alarm sound, pulsing border, radar zoom, overlay + Acknowledge).
- `GET /api/v1/models`, `/api/v1/models/{id}`, `/api/v1/models/{id}/history`
- `GET /api/v1/events`, `/api/v1/sources`, `/api/v1/stats`

Stack: Next.js + Tailwind + Framer Motion, D3/PixiJS for the radar. Deep dark
theme, controlled neon (turquoise/violet normally, red-orange on alerts), mono
typography for numbers, Persian RTL + English, `prefers-reduced-motion` respected.

Not built yet — the backend that feeds it is ready.
