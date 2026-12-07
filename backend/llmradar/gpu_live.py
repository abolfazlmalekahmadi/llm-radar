"""Live GPU price refresh.

Two paths, so the catalogue is always as current as it can be:

* ``kind: api``  — a public JSON API (Shadeform aggregator; RunPod with a key; Vast.ai).
* ``kind: html`` — scrape a provider's pricing page with a configured regex.

Sources live in ``gpu_sources.yaml``. A refresh fetches every enabled source with the
shared :class:`~llmradar.http.Fetcher` (User-Agent, throttling, retries), normalises the
results into offer dicts, and writes them to a JSON cache. The curated ``gpu_catalog.yaml``
is always the base: live prices for the same provider+GPU override it, and anything new is
appended — see :func:`llmradar.gpu.effective_catalog`. A failing source is skipped, never
fatal, and reported in the health list.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from . import gpu as gpu_catalog
from .config import get_settings
from .http import Fetcher
from .logging_setup import get_logger

log = get_logger("llmradar.gpu_live")

Handler = Callable[["Fetcher", dict[str, Any], Any], Awaitable[list[dict[str, Any]]]]

# Shadeform cloud id -> display name (same names the curated catalogue uses where possible).
CLOUD_NAMES = {
    "lambdalabs": "Lambda", "scaleway": "Scaleway", "vultr": "Vultr", "hyperstack": "Hyperstack",
    "digitalocean": "DigitalOcean", "crusoe": "Crusoe", "massedcompute": "Massed Compute",
    "paperspace": "Paperspace", "denvr": "Denvr", "excesssupply": "Excess Supply",
    "verda": "Verda", "boostrun": "BoostRun", "imwt": "IMWT", "latitude": "Latitude.sh",
    "phyntec": "Phyntec", "together": "Together", "fluidstack": "Fluidstack",
}

# vendor GPU code -> our canonical GPU name (must exist in gpu_catalog.yaml specs).
GPU_MAP = {
    "H100": "H100 SXM", "H100_NVL": "H100 NVL", "H100_PCIE": "H100 PCIe",
    "H200": "H200 SXM", "B200": "B200", "B300": "B300",
    "A100_80G": "A100 80GB", "L40S": "L40S", "L4": "L4",
}

# EU/EEA country codes (alpha-2) as they prefix Shadeform's "US, Dallas" style region names.
EU_CODES = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
}


def load_sources(path: Path | str | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else get_settings().gpu_sources_file
    raw = yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}
    return [s for s in (raw.get("sources") or []) if s.get("id")]


def _to_float(s: str) -> float | None:
    """Parse '1.68', '1,68', '1.234,56' or '1,234.56' into a float."""
    s = (s or "").strip().replace(" ", "").replace("\u00a0", "")
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# API handlers
# --------------------------------------------------------------------------- #
async def fetch_shadeform(fetcher: Fetcher, spec: dict[str, Any], _settings: Any) -> list[dict[str, Any]]:
    r = await fetcher.fetch(spec["url"])
    if not r.ok:
        raise RuntimeError(r.error or f"HTTP {r.status}")
    types = (r.json() or {}).get("instance_types", [])
    groups: dict[tuple[str, str], list[float]] = {}
    regions: dict[tuple[str, str], list[str]] = {}
    eu: dict[tuple[str, str], bool] = {}
    for it in types:
        gpu = GPU_MAP.get(str(it.get("gpu_type", "")).upper())
        if not gpu:
            continue
        avails = it.get("availability") or []
        av = [a for a in avails if a.get("available")]
        if not av:
            continue
        price = it.get("hourly_price")
        n = it.get("num_gpus") or 1
        if price is None:
            continue
        key = (it.get("cloud") or "?", gpu)
        groups.setdefault(key, []).append(float(price) / n / 100.0)  # hourly_price is cents/node
        for a in av:
            dn = (a.get("display_name") or "").strip()
            if dn:
                regions.setdefault(key, []).append(dn)
                if dn[:2].upper() in EU_CODES:
                    eu[key] = True
    offers: list[dict[str, Any]] = []
    for (cloud, gpu), prices in groups.items():
        prices.sort()
        uniq_regions: list[str] = []
        for rn in regions.get((cloud, gpu), []):
            if rn not in uniq_regions:
                uniq_regions.append(rn)
        med = prices[len(prices) // 2]
        offers.append({
            "provider": CLOUD_NAMES.get(cloud, cloud.title()),
            "category": "Live market",
            "gpu": gpu,
            "price_per_gpu_hour": round(prices[0], 2),
            "price_median": round(med, 2),
            "price_note": f"live · median ${med:.2f} · {len(prices)} configs",
            "rental_model": "on-demand (aggregated)",
            "regions": ", ".join(uniq_regions[:4]),
            "eu": bool(eu.get((cloud, gpu))),
            "on_demand": True,
            "source_url": "https://www.shadeform.ai/",
            "notes": "via Shadeform marketplace",
            "verified": True,
            "live": True,
            "aggregator": "Shadeform",
        })
    return offers


async def fetch_vast(fetcher: Fetcher, spec: dict[str, Any], _settings: Any) -> list[dict[str, Any]]:
    q = {"limit": 200, "type": "on-demand", "order": [["dph_total", "asc"]]}
    r = await fetcher.fetch(f"{spec['url']}?q={quote(json.dumps(q))}")
    if not r.ok:
        raise RuntimeError(r.error or f"HTTP {r.status}")
    groups: dict[str, list[float]] = {}
    for o in (r.json() or {}).get("offers", []):
        gpu = GPU_MAP.get(str(o.get("gpu_name", "")).upper().replace(" ", "_"))
        n = o.get("num_gpus") or 1
        dph = o.get("dph_total")
        if gpu and dph:
            groups.setdefault(gpu, []).append(float(dph) / n)
    offers: list[dict[str, Any]] = []
    for gpu, prices in groups.items():
        prices.sort()
        offers.append({
            "provider": "Vast.ai", "category": "Marketplace", "gpu": gpu,
            "price_per_gpu_hour": round(prices[0], 2), "price_low": round(prices[0], 2),
            "price_median": round(prices[len(prices) // 2], 2),
            "price_note": f"marketplace floor · {len(prices)} offers",
            "rental_model": "On-demand · Interruptible", "on_demand": True,
            "source_url": "https://vast.ai/", "notes": "market-driven; volatile",
            "verified": True, "live": True, "aggregator": "Vast.ai",
        })
    return offers


_RUNPOD_QUERY = (
    "query { gpuTypes { id displayName memoryInGb "
    "lowestPrice(input:{gpuCount:1}) { minimumBillingAmount } } }"
)
RUNPOD_GPU_MAP = {"H100": "H100 SXM", "H200": "H200 SXM", "B200": "B200", "A100": "A100 80GB", "L40S": "L40S"}


async def fetch_runpod(fetcher: Fetcher, spec: dict[str, Any], settings: Any) -> list[dict[str, Any]]:
    key = getattr(settings, "runpod_api_key", None)
    if not key:
        raise RuntimeError("no RUNPOD_API_KEY set (skipped)")
    r = await fetcher.post_json(f"{spec['url']}?api_key={quote(key)}", {"query": _RUNPOD_QUERY})
    if not r.ok:
        raise RuntimeError(r.error or f"HTTP {r.status}")
    data = (r.json() or {}).get("data", {})
    offers: list[dict[str, Any]] = []
    best: dict[str, float] = {}
    for g in data.get("gpuTypes", []) or []:
        name = str(g.get("displayName", ""))
        gpu = next((v for k, v in RUNPOD_GPU_MAP.items() if k in name.upper()), None)
        amt = ((g.get("lowestPrice") or {}).get("minimumBillingAmount"))
        if gpu and amt:
            best[gpu] = min(best.get(gpu, 1e9), float(amt))
    for gpu, price in best.items():
        offers.append({
            "provider": "Runpod", "category": "Marketplace", "gpu": gpu,
            "price_per_gpu_hour": round(price, 2),
            "rental_model": "On-demand pods (per-second)", "on_demand": True,
            "source_url": "https://www.runpod.io/", "notes": "Secure Cloud",
            "verified": True, "live": True, "aggregator": "Runpod API",
        })
    return offers


# --------------------------------------------------------------------------- #
# HTML handler
# --------------------------------------------------------------------------- #
async def fetch_html(fetcher: Fetcher, spec: dict[str, Any], _settings: Any) -> list[dict[str, Any]]:
    r = await fetcher.fetch(spec["url"])
    if not r.ok:
        raise RuntimeError(r.error or f"HTTP {r.status}")
    m = re.search(spec["pattern"], r.text)
    if not m:
        raise RuntimeError("pattern did not match (page layout changed?)")
    price = _to_float(m.group(1))
    if price is None:
        raise RuntimeError("captured group was not a number")
    per = spec.get("per", "gpu_hour")
    n = spec.get("gpus_per_node")
    per_gpu = price if per == "gpu_hour" else (price / n if n else None)
    return [{
        "provider": spec.get("provider", spec["id"]),
        "category": spec.get("category", "Live market"),
        "gpu": spec["gpu"],
        "price_per_gpu_hour": round(per_gpu, 2) if per_gpu is not None else None,
        "price_note": f"scraped {spec.get('currency', 'USD')}",
        "rental_model": spec.get("rental_model", "on-demand"),
        "eu": bool(spec.get("eu", False)),
        "on_demand": bool(spec.get("on_demand", True)),
        "source_url": spec["url"],
        "notes": "scraped from pricing page",
        "verified": False,
        "live": True,
        "aggregator": "scrape",
    }]


API_HANDLERS: dict[str, Handler] = {
    "shadeform": fetch_shadeform,
    "vast": fetch_vast,
    "runpod": fetch_runpod,
}


# --------------------------------------------------------------------------- #
# Refresh
# --------------------------------------------------------------------------- #
async def _run_source(fetcher: Fetcher, spec: dict[str, Any], settings: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.monotonic()
    health = {"id": spec["id"], "provider": spec.get("provider", spec["id"]), "kind": spec.get("kind", "api"),
              "ok": False, "count": 0, "error": None}
    if spec.get("needs_key") and not getattr(settings, spec["needs_key"].lower(), None):
        health["error"] = f"needs {spec['needs_key']}"
        return [], health
    try:
        handler = API_HANDLERS[spec["id"]] if spec.get("kind") == "api" else fetch_html
        offers = await handler(fetcher, spec, settings)
        health.update(ok=True, count=len(offers))
        return offers, health
    except Exception as exc:  # a source failing must never break the refresh
        log.warning("gpu source %s failed: %s", spec["id"], exc)
        health["error"] = str(exc)[:200]
        return [], health
    finally:
        health["ms"] = int((time.monotonic() - started) * 1000)


async def refresh(
    fetcher: Fetcher | None = None, *, settings: Any = None, path: Path | str | None = None
) -> dict[str, Any]:
    """Fetch every enabled source and write the merged live deltas to the cache."""
    settings = settings or get_settings()
    sources = [s for s in load_sources() if s.get("enabled", True)]
    owns = fetcher is None
    fetcher = fetcher or Fetcher(settings=settings)
    try:
        results = await asyncio.gather(*(_run_source(fetcher, s, settings) for s in sources))
    finally:
        if owns:
            await fetcher.close()

    live: list[dict[str, Any]] = []
    health: list[dict[str, Any]] = []
    for offers, h in results:
        live.extend(offers)
        health.append(h)
    data = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": health,
        "live": live,
    }
    gpu_catalog.write_cache(data, _cache_path(settings))
    log.info("gpu refresh: %d live offers from %d sources (%d ok)",
             len(live), len(health), sum(1 for h in health if h["ok"]))
    return {"updated_at": data["updated_at"], "live": len(live), "sources": health}


def _cache_path(settings: Any) -> Any:
    return getattr(settings, "gpu_cache_file", None)
