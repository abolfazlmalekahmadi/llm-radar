"""Agentic model-upgrade advisor ("Radar Advisor").

The user names a model they use; the advisor looks up our own catalogue and the
llm-stats leaderboard through tool calls the LLM itself makes, then recommends
the best next model at a reasonable price.

The LLM is any OpenAI-compatible chat endpoint (default: the local gateway).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .matching import build_index, key_full, match
from .models import LeaderboardEntry, Model

LB_SOURCE = "llm_stats_leaderboard"
_VER = re.compile(r"^v?\d+(\.\d+)*$")


class ChatError(RuntimeError):
    """Raised when the advisor cannot run (bad config, upstream error)."""


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #
def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9.]+", (s or "").lower()) if t]


def _base_tokens(s: str) -> list[str]:
    """Name tokens with version numbers dropped: 'Qwen 3.5' -> ['qwen']."""
    toks = _tokens(s)
    base = [t for t in toks if not _VER.match(t)]
    return base or toks


def _num(v: Any) -> float | None:
    return round(float(v), 4) if isinstance(v, (int, float)) else None


def _row(
    name: str, org: str | None, *, index, rank, open_weight, params, context,
    release_date, price_in, price_out, source: str,
) -> dict[str, Any]:
    return {
        "name": name, "org": org, "index": index, "rank": rank,
        "open_weight": bool(open_weight), "params": params, "context": context,
        "release_date": release_date, "price_in": price_in, "price_out": price_out,
        "source": source,
    }


def _catalogue(session: Session) -> list[dict[str, Any]]:
    """Merge the llm-stats leaderboard with the OpenRouter catalogue (prices)."""
    entries = session.scalars(
        select(LeaderboardEntry).where(LeaderboardEntry.source_id == LB_SOURCE)
    ).all()
    models = session.scalars(select(Model).where(Model.active.is_(True))).all()
    idx = build_index(entries)

    rows: list[dict[str, Any]] = []
    for e in entries:
        rows.append(_row(
            e.name, e.organization, index=e.index_general, rank=e.rank_overall,
            open_weight=e.is_open_weight, params=e.params, context=e.context,
            release_date=e.release_date, price_in=_num(e.input_price),
            price_out=_num(e.output_price), source="llm-stats",
        ))
    for m in models:
        if match(m.canonical_name, idx):
            continue  # already present via the leaderboard row
        pm = m.pricing_per_million or {}
        rel = m.created.date().isoformat() if m.created else None
        rows.append(_row(
            m.canonical_name, m.provider, index=None, rank=None,
            open_weight=m.is_open_weight, params=None, context=m.context_length,
            release_date=rel, price_in=_num(pm.get("prompt")),
            price_out=_num(pm.get("completion")), source="OpenRouter",
        ))
    return rows


def _public(r: dict[str, Any]) -> dict[str, Any]:
    return {k: r.get(k) for k in (
        "name", "org", "index", "rank", "open_weight", "params", "context",
        "release_date", "price_in", "price_out", "source",
    )}


def _hay(r: dict[str, Any]) -> str:
    return f"{r['name']} {r.get('org') or ''}".lower()


# --------------------------------------------------------------------------- #
# Tools (executed server-side against our data)
# --------------------------------------------------------------------------- #
def search_models(rows: list[dict[str, Any]], query: str, limit: int = 15) -> list[dict[str, Any]]:
    base = _base_tokens(query)
    qt = set(_tokens(query))
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        hay = _hay(r)
        if base and not all(b in hay for b in base):
            continue
        score = 10.0 * sum(1 for t in qt if t in hay)
        if (query or "").lower() in r["name"].lower():
            score += 25
        score += (r["index"] or 0) / 10.0
        scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [_public(r) for _, r in scored[:limit]]


def top_models(
    rows: list[dict[str, Any]], limit: int = 10, open_weight: bool | None = None,
    max_input_price: float | None = None, min_index: float | None = None,
) -> list[dict[str, Any]]:
    out = rows
    if open_weight is not None:
        out = [r for r in out if r["open_weight"] is bool(open_weight)]
    if min_index is not None:
        out = [r for r in out if (r["index"] or -1) >= float(min_index)]
    if max_input_price is not None:
        out = [r for r in out if r["price_in"] is not None and r["price_in"] <= float(max_input_price)]
    out = sorted(out, key=lambda r: (r["index"] if r["index"] is not None else -1), reverse=True)
    return [_public(r) for r in out[: max(1, min(limit, 50))]]


def model_details(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    base = _base_tokens(name)
    cands = [r for r in rows if base and all(b in _hay(r) for b in base)]
    if not cands:
        return {"found": False, "closest": search_models(rows, name, 6)}
    want = key_full(name)
    exact = next((r for r in cands if key_full(r["name"]) == want), None)
    if exact is None:
        cands.sort(key=lambda r: (r["index"] if r["index"] is not None else -1), reverse=True)
    target = exact or cands[0]
    fam = base[0] if base else ""
    sibs = [r for r in rows if fam and fam in _hay(r)]
    sibs.sort(key=lambda r: (r["release_date"] or ""), reverse=True)
    return {
        "found": True,
        "model": _public(target),
        "family_versions_newest_first": [_public(r) for r in sibs[:15]],
    }


TOOLS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_models",
        "description": (
            "Search the LLM catalogue and llm-stats leaderboard by model name, lab or "
            "version (e.g. 'Qwen 3.5', 'deepseek 4.1', 'claude opus'). Returns models "
            "with llm-stats index, rank, input/output price per 1M tokens, context, "
            "release date and whether they are open-weight. Use it to resolve the model "
            "the user mentions and to see every version of that family."
        ),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "top_models",
        "description": (
            "List the strongest models by llm-stats index, optionally filtered by price, "
            "open-weights or a minimum index. Use it to recommend the best value option."
        ),
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer"},
            "open_weight": {"type": "boolean"},
            "max_input_price": {"type": "number", "description": "USD per 1M input tokens"},
            "min_index": {"type": "number"},
        }, "required": []},
    }},
    {"type": "function", "function": {
        "name": "model_details",
        "description": (
            "One model's full row plus every other version of its family, newest first. "
            "Use it to find the newest/better version of the user's current model."
        ),
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
        }, "required": ["name"]},
    }},
]


def _run_tool(rows: list[dict[str, Any]], name: str, args: dict[str, Any]) -> Any:
    try:
        if name == "search_models":
            return {"models": search_models(rows, str(args.get("query") or ""))}
        if name == "top_models":
            lim = args.get("limit")
            return {"models": top_models(
                rows,
                limit=int(lim) if lim else 10,
                open_weight=args.get("open_weight"),
                max_input_price=args.get("max_input_price"),
                min_index=args.get("min_index"),
            )}
        if name == "model_details":
            return model_details(rows, str(args.get("name") or ""))
    except (TypeError, ValueError) as exc:  # bad args from the model
        return {"error": str(exc)}
    return {"error": f"unknown tool {name!r}"}


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are "Radar Advisor", the agentic assistant inside LLM Radar \
(a service that tracks LLM releases, prices and the llm-stats leaderboard). Today is {date}.

The user names a model they currently use and wants the best NEXT model that clearly \
outperforms it at a comparable or reasonable price.

Method (always):
1. Call search_models (or model_details) to resolve the user's current model and see \
   its family's other versions and its price.
2. Find candidates that outperform it: a NEWER version of the same family, and the \
   strongest models overall with a reasonable price (top_models).
3. Recommend concretely.

Rules:
- Use ONLY data from the tools. Never invent models, numbers or prices.
- "Better" = higher index (and/or better rank). Prefer a newer version of the SAME \
  family when its price is comparable (+/- ~50%). Otherwise recommend the strongest \
  model within roughly 2x the user's input price, unless the user asks for the absolute best.
- Always give: model name, lab, llm-stats index and rank, input/output price per 1M \
  tokens, and release date; say if it is open-weight.
- Prices are USD per 1,000,000 tokens.
- If the user's model is not in the catalogue, say so and offer the closest matches.
- Write in the SAME language the user used (Persian or English). Be short: a couple of \
  bullets then a one-line "Use this:" recommendation.
{signals}"""


def _chat_call(client: httpx.Client, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
    try:
        r = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise ChatError(f"cannot reach the model endpoint: {exc}") from exc
    if r.status_code >= 400:
        raise ChatError(f"model endpoint returned {r.status_code}: {r.text[:300]}")
    try:
        return r.json()
    except ValueError as exc:
        raise ChatError("model endpoint returned a non-JSON response") from exc


def run_chat(
    session: Session,
    messages: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    signals: str | None = None,
    max_rounds: int = 5,
) -> dict[str, Any]:
    s = get_settings()
    cfg = config or {}
    base_url = (cfg.get("base_url") or s.chat_base_url).rstrip("/")
    api_key = cfg.get("api_key") or s.chat_api_key
    model = cfg.get("model") or s.chat_model
    if not api_key:
        raise ChatError("no API key configured — open ⚙ Settings and paste one")

    rows = _catalogue(session)
    extra = f"\nRecent early signals (not yet on the board): {signals}" if signals else ""
    sys_msg = SYSTEM_PROMPT.format(date=dt.date.today().isoformat(), signals=extra)
    convo: list[dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    convo += [m for m in messages if m.get("role") in ("user", "assistant")]

    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    used: list[dict[str, Any]] = []

    with httpx.Client(timeout=s.chat_timeout) as client:
        for _ in range(max_rounds):
            data = _chat_call(client, url, headers, {
                "model": model, "messages": convo, "tools": TOOLS,
                "tool_choice": "auto", "temperature": 0.3, "max_tokens": 1400,
            })
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            tool_calls = msg.get("tool_calls")
            if not tool_calls:
                return {"reply": (msg.get("content") or "").strip(),
                        "model": data.get("model") or model, "used": used}
            convo.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                used.append({"tool": name, "args": args})
                result = _run_tool(rows, name, args if isinstance(args, dict) else {})
                convo.append({
                    "role": "tool", "tool_call_id": tc.get("id") or name,
                    "content": json.dumps(result, ensure_ascii=False)[:12000],
                })

        # rounds exhausted → force a final, tool-free answer
        convo.append({"role": "user", "content": "Now give your final answer."})
        data = _chat_call(client, url, headers, {
            "model": model, "messages": convo, "temperature": 0.3, "max_tokens": 1400,
        })
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        return {"reply": (msg.get("content") or "").strip(),
                "model": data.get("model") or model, "used": used}


def list_endpoint_models(config: dict[str, Any] | None = None) -> list[str]:
    """List the model ids the configured endpoint offers (/v1/models)."""
    s = get_settings()
    cfg = config or {}
    base_url = (cfg.get("base_url") or s.chat_base_url).rstrip("/")
    api_key = cfg.get("api_key") or s.chat_api_key
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=s.chat_timeout) as client:
        try:
            r = client.get(f"{base_url}/models", headers=headers)
        except httpx.HTTPError as exc:
            raise ChatError(f"cannot reach the model endpoint: {exc}") from exc
    if r.status_code >= 400:
        raise ChatError(f"model endpoint returned {r.status_code}: {r.text[:200]}")
    data = r.json()
    items = data.get("data", data) if isinstance(data, dict) else data
    out: list[str] = []
    for m in items or []:
        mid = m.get("id") if isinstance(m, dict) else m
        if mid:
            out.append(str(mid))
    return out
