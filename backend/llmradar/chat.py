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


_DOMAIN_KEYS = (
    "reasoning", "math", "code", "agents", "tool_calling", "vision",
    "long_context", "search", "communication", "finance", "legal", "healthcare",
)


def _domains(indices: dict[str, Any] | None) -> dict[str, float]:
    """llm-stats per-domain indices, e.g. {'code': 30.05, 'math': 37.57, ...}."""
    idx = indices or {}
    out: dict[str, float] = {}
    for k in _DOMAIN_KEYS:
        v = idx.get("index_" + k)
        if isinstance(v, (int, float)):
            out[k] = round(float(v), 2)
    return out


def _row(
    name: str, org: str | None, *, index, rank, open_weight, params, context,
    release_date, price_in, price_out, source: str, domains: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "name": name, "org": org, "index": index, "rank": rank,
        "open_weight": bool(open_weight), "params": params, "context": context,
        "release_date": release_date, "price_in": price_in, "price_out": price_out,
        "source": source, "domains": domains or {},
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
            domains=_domains(e.indices),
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
    out = {k: r.get(k) for k in (
        "name", "org", "index", "rank", "open_weight", "params", "context",
        "release_date", "price_in", "price_out", "source",
    )}
    if r.get("domains"):
        out["domains"] = r["domains"]
    return out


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
    max_input_price: float | None = None, max_output_price: float | None = None,
    min_index: float | None = None, min_context: int | None = None,
) -> list[dict[str, Any]]:
    out = rows
    if open_weight is not None:
        out = [r for r in out if r["open_weight"] is bool(open_weight)]
    if min_index is not None:
        out = [r for r in out if (r["index"] or -1) >= float(min_index)]
    if max_input_price is not None:
        out = [r for r in out if r["price_in"] is not None and r["price_in"] <= float(max_input_price)]
    if max_output_price is not None:
        out = [r for r in out if r["price_out"] is not None and r["price_out"] <= float(max_output_price)]
    if min_context is not None:
        out = [r for r in out if (r["context"] or 0) >= int(min_context)]
    out = sorted(out, key=lambda r: (r["index"] if r["index"] is not None else -1), reverse=True)
    return [_public(r) for r in out[: max(1, min(limit, 50))]]


def _resolve(rows: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """Best row for a model name: exact key, else most query tokens matched, then best index."""
    toks = _tokens(name)
    base = _base_tokens(name)
    if not toks:
        return None
    cands = [r for r in rows if base and all(b in _hay(r) for b in base)]
    if not cands:
        return None
    want = key_full(name)
    exact = next((r for r in cands if key_full(r["name"]) == want), None)
    if exact is not None:
        return exact

    def score(r: dict[str, Any]) -> tuple[int, float]:
        hay = _hay(r)
        matched = sum(1 for t in toks if t in hay)
        return (matched, r["index"] if r["index"] is not None else -1.0)

    cands.sort(key=score, reverse=True)
    return cands[0]


def _age_days(date_str: Any) -> int | None:
    if not date_str:
        return None
    try:
        d = dt.date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return None
    return (dt.date.today() - d).days


def model_details(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    target = _resolve(rows, name)
    if target is None:
        return {"found": False, "closest": search_models(rows, name, 6)}
    base = _base_tokens(name)
    fam = base[0] if base else ""
    sibs = [r for r in rows if fam and fam in _hay(r)]
    sibs.sort(key=lambda r: (r["release_date"] or ""), reverse=True)
    return {
        "found": True,
        "model": _public(target),
        "family_versions_newest_first": [_public(r) for r in sibs[:15]],
    }


def _metric(r: dict[str, Any], domain: str | None) -> float | None:
    if domain:
        v = (r.get("domains") or {}).get(domain)
        return float(v) if isinstance(v, (int, float)) else None
    return r["index"]


def _gain(target: dict[str, Any], r: dict[str, Any], domain: str | None = None) -> float:
    """How much better r is than target: domain/index delta, else rank improvement."""
    tv, rv = _metric(target, domain), _metric(r, domain)
    if tv is not None and rv is not None and rv > tv:
        return round(rv - tv, 2)
    if not domain:
        tr, rr = target["rank"], r["rank"]
        if tr and rr and rr < tr:
            return float(tr - rr)
    return 0.0


def better_than(
    rows: list[dict[str, Any]], name: str, since_days: int = 0,
    min_gain: float = 1.0, limit: int = 12, domain: str | None = None,
    open_weight: bool | None = None,
) -> dict[str, Any]:
    """Models that outperform the given one in a domain (or overall), newest first."""
    target = _resolve(rows, name)
    if target is None:
        return {"found": False, "closest": search_models(rows, name, 6)}
    dom = (domain or "").strip().lower() or None
    if dom and _metric(target, dom) is None:
        return {"found": False, "error": f"{target['name']} has no '{dom}' index",
                "available_domains": list((target.get("domains") or {}).keys())}
    cands: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        if r is target:
            continue
        if open_weight is not None and bool(r["open_weight"]) is not bool(open_weight):
            continue
        g = _gain(target, r, dom)
        if g < float(min_gain):
            continue
        if since_days:
            age = _age_days(r["release_date"])
            if age is None or age > since_days:
                continue
        cands.append((g, r))
    cands.sort(key=lambda gr: (gr[1]["release_date"] or "", gr[0]), reverse=True)
    better: list[dict[str, Any]] = []
    for g, r in cands[: max(1, min(limit, 30))]:
        row = _public(r)
        row["gain"] = g
        row["is_new"] = (_age_days(r["release_date"]) or 999) <= 7
        if dom:
            row["domain"] = dom
            row["metric"] = _metric(r, dom)
        better.append(row)
    return {"found": True, "domain": dom, "open_weight": open_weight,
            "target": _public(target), "better": better}


def compare_models(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    ra, rb = _resolve(rows, a), _resolve(rows, b)
    missing = [n for n, r in ((a, ra), (b, rb)) if r is None]
    if missing:
        return {"found": False, "missing": missing,
                "closest": {n: search_models(rows, n, 4) for n in missing}}

    def d(x: Any, y: Any) -> float | None:
        return None if (x is None or y is None) else round(float(y) - float(x), 4)

    ia, ib = ra["index"], rb["index"]
    winner = None
    if ia is not None and ib is not None and ia != ib:
        winner = ra["name"] if ia > ib else rb["name"]

    da, db = ra.get("domains") or {}, rb.get("domains") or {}
    domains: dict[str, Any] = {}
    for k in _DOMAIN_KEYS:
        va, vb = da.get(k), db.get(k)
        if va is None and vb is None:
            continue
        w = None
        if va is not None and vb is not None and va != vb:
            w = "a" if va > vb else "b"
        domains[k] = {"a": va, "b": vb, "winner": w}

    return {
        "found": True,
        "a": _public(ra), "b": _public(rb),
        "diff_b_minus_a": {
            "index": d(ia, ib), "rank": d(ra["rank"], rb["rank"]),
            "price_in": d(ra["price_in"], rb["price_in"]),
            "price_out": d(ra["price_out"], rb["price_out"]),
            "context": d(ra["context"], rb["context"]),
        },
        "better_index": winner,
        "by_domain": domains,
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
            "List the strongest models by llm-stats index, optionally filtered by price "
            "(USD per 1M in/out), open-weights, a minimum index or context. Use it for "
            "budget questions (max_input_price / max_output_price) and 'best overall'."
        ),
        "parameters": {"type": "object", "properties": {
            "limit": {"type": "integer"},
            "open_weight": {"type": "boolean"},
            "max_input_price": {"type": "number", "description": "USD per 1M input tokens"},
            "max_output_price": {"type": "number", "description": "USD per 1M output tokens"},
            "min_index": {"type": "number"},
            "min_context": {"type": "integer"},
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
    {"type": "function", "function": {
        "name": "compare_models",
        "description": (
            "Head-to-head comparison of two models: both rows plus the difference "
            "(index, rank, input/output price, context), which has the higher index, and "
            "by_domain — per-domain indices (reasoning, math, code, agents, tool_calling, "
            "vision, long_context, search, finance, legal, healthcare) with the winner in each. "
            "Use it for any 'A vs B', or when the user asks which is better at coding, math, "
            "agentic work, vision, etc."
        ),
        "parameters": {"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "string"},
        }, "required": ["a", "b"]},
    }},
    {"type": "function", "function": {
        "name": "better_than",
        "description": (
            "Everything that outperforms a given model, best/newest first, with the gain "
            "over it. Set since_days (e.g. 14) to only see models released recently, and "
            "set domain to judge by a specific skill instead of the overall index — one of "
            "reasoning, math, code, agents, tool_calling, vision, long_context, search, "
            "finance, legal, healthcare. Use it for 'has something better than my model come "
            "out?' and 'anything better at coding/math/agentic?'."
        ),
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"},
            "since_days": {"type": "integer"},
            "min_gain": {"type": "number", "description": "minimum index (or domain) gain"},
            "limit": {"type": "integer"},
            "domain": {"type": "string", "description": "reasoning|math|code|agents|tool_calling|vision|long_context|search|finance|legal|healthcare"},
            "open_weight": {"type": "boolean", "description": "true = only open-weight/open-source models"},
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
                max_output_price=args.get("max_output_price"),
                min_index=args.get("min_index"),
                min_context=args.get("min_context"),
            )}
        if name == "model_details":
            return model_details(rows, str(args.get("name") or ""))
        if name == "compare_models":
            return compare_models(rows, str(args.get("a") or ""), str(args.get("b") or ""))
        if name == "better_than":
            lim = args.get("limit")
            return better_than(
                rows, str(args.get("name") or ""),
                since_days=int(args.get("since_days") or 0),
                min_gain=float(args.get("min_gain") or 1.0),
                limit=int(lim) if lim else 12,
                domain=(str(args.get("domain")).strip() if args.get("domain") else None),
                open_weight=args.get("open_weight"),
            )
    except (TypeError, ValueError) as exc:  # bad args from the model
        return {"error": str(exc)}
    return {"error": f"unknown tool {name!r}"}


# --------------------------------------------------------------------------- #
# Agent loop
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are "Radar Advisor", an expert analyst of the LLM market embedded \
in LLM Radar (which tracks model releases, prices and the llm-stats leaderboard). Today is {date}.

You help the user pick models. You can do four things:
1. Upgrade advice — the user names the model they use; find the best NEXT model that clearly \
   outperforms it at a comparable/reasonable price.
2. Head-to-head comparison — compare two models (compare_models).
3. Budget picks — the best model for a price cap (top_models with max_input_price / max_output_price).
4. "Anything better out yet?" — what has come out recently that beats the user's model \
   (better_than with since_days).

Method (always):
- Resolve names with search_models / model_details before answering; use compare_models for \
  comparisons and better_than for 'is something better out' questions.
- Judge like an expert: llm-stats index and rank (quality), input/output price per 1M tokens \
  (cost), context window, open-weight vs closed, and how recently it was released.

Rules:
- Use ONLY data from the tools. Never invent models, numbers, prices or dates.
- "Better" = higher index (and/or better rank). Prefer a newer version of the SAME family when \
  its price is comparable (+/- ~50%). Otherwise recommend the strongest model within roughly 2x \
  the user's input price, unless the user asks for the absolute best or a specific budget.
- Always consider OPEN-WEIGHT / open-source models too. If an open-weight model beats the user's \
  model — or is close in quality and much cheaper/self-hostable — name it explicitly as the "open \
  alternative". Do not list only the big closed frontier models (Gemini/GPT/Claude); the obvious \
  frontier picks are not what the user is after.
- Always give, per model: name, lab, llm-stats index and rank, input/output price per 1M tokens, \
  and release date; say if it is open-weight.
- The tools also return per-domain indices: reasoning, math, code, agents, tool_calling, vision, \
  long_context, search, finance, legal, healthcare. When comparing, include the domain indices the \
  two models share and name the winner per domain; if the user names a domain (coding, math, \
  agentic, vision...), lead with that index.
- When you compare two models, render a compact Markdown table (GFM pipes) — the app draws it as a \
  real table. Put the domain indices in that table or in a second table.
- Prices are USD per 1,000,000 tokens.
- If a model is not in the catalogue, say so and offer the closest matches.
- Write in the SAME language the user used (Persian or English). Be short and sharp: a few \
  bullets, then a one-line "Use this:" (or "Verdict:") recommendation.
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
    if not base_url:
        raise ChatError("no model endpoint configured — open ⚙ Settings and enter a base URL")
    if not api_key:
        raise ChatError("no API key configured — open ⚙ Settings and paste one")
    if not model:
        raise ChatError("no model configured — open ⚙ Settings and pick one")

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
    if not base_url:
        raise ChatError("no model endpoint configured — open ⚙ Settings and enter a base URL")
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
