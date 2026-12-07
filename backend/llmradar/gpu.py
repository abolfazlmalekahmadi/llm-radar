"""GPU rental catalogue.

A small, curated dataset of public GPU-rental list prices (H100/H200/B200 family),
each citing the provider's own page. Loaded from ``gpu_catalog.yaml``; the API exposes
it at ``/api/v1/gpu`` and the "GPU rent" tab renders it.

We keep this as a reviewable YAML file rather than a crawled table on purpose: rental
pages are JS-heavy and change constantly, so a curated snapshot with a source link per
row is more honest than a fragile scraper. Marketplace rows are flagged "volatile".
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

import yaml

from .config import get_settings

# Fields an offer may set; everything else comes from the GPU reference specs.
_OFFER_FIELDS = (
    "provider", "category", "gpu", "gpus_per_node",
    "price_per_gpu_hour", "price_per_node_hour", "price_low", "price_note",
    "rental_model", "regions", "eu", "on_demand", "source_url", "notes", "verified",
)


def _round(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(float(x), n)


def _enrich(offer: dict[str, Any], gpus: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Attach reference specs and fill in per-GPU / per-node prices."""
    g = gpus.get(offer.get("gpu", ""), {}) or {}
    out: dict[str, Any] = {k: offer.get(k) for k in _OFFER_FIELDS}
    out["provider"] = offer.get("provider", "")
    out["category"] = offer.get("category", "Other")
    out["gpu"] = offer.get("gpu", "")
    out["eu"] = bool(offer.get("eu", False))
    out["on_demand"] = bool(offer.get("on_demand", True))
    out["verified"] = bool(offer.get("verified", True))
    out["vendor"] = g.get("vendor")
    out["arch"] = g.get("arch")
    out["vram_gb"] = g.get("vram_gb")
    out["flops_bf16"] = g.get("flops_bf16")
    out["mem_bw_gb_s"] = g.get("mem_bw_gb_s")

    n = offer.get("gpus_per_node")
    per_gpu = offer.get("price_per_gpu_hour")
    per_node = offer.get("price_per_node_hour")
    if per_gpu is None and per_node is not None and n:
        per_gpu = per_node / n
    if per_node is None and per_gpu is not None and n and n > 1:
        per_node = per_gpu * n
    out["price_per_gpu_hour"] = _round(per_gpu)
    out["price_per_node_hour"] = _round(per_node)
    out["price_low"] = _round(offer.get("price_low"))
    out["vram_per_node_gb"] = (out["vram_gb"] * n) if (out["vram_gb"] and n) else out["vram_gb"]
    out["volatile"] = bool(offer.get("category") == "Marketplace")
    return out


@lru_cache(maxsize=8)
def _load(path: str) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    gpus = raw.get("gpus") or {}
    offers = [_enrich(o, gpus) for o in (raw.get("offers") or [])]
    return {
        "as_of": raw.get("as_of"),
        "disclaimer": raw.get("disclaimer"),
        "gpus": gpus,
        "offers": offers,
    }


def load_catalog(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path) if path else get_settings().gpu_catalog_file
    return _load(str(p))


def _matches(o: dict[str, Any], q: str) -> bool:
    q = q.lower()
    hay = " ".join(str(o.get(k) or "") for k in ("provider", "gpu", "category", "regions", "notes"))
    return q in hay.lower()


def list_offers(
    path: Path | str | None = None,
    *,
    q: str | None = None,
    gpu: str | None = None,
    category: str | None = None,
    max_price: float | None = None,
    eu: bool | None = None,
    on_demand: bool | None = None,
    priced_only: bool = False,
    sort: str = "price",
) -> dict[str, Any]:
    """Return the catalogue, optionally filtered and sorted, with summary stats."""
    cat = load_catalog(path)
    offers = list(cat["offers"])

    if q:
        offers = [o for o in offers if _matches(o, q)]
    if gpu:
        gl = gpu.lower()
        offers = [o for o in offers if gl in (o["gpu"] or "").lower()]
    if category:
        cl = category.lower()
        offers = [o for o in offers if cl == (o["category"] or "").lower()]
    if max_price is not None:
        offers = [
            o for o in offers
            if o["price_per_gpu_hour"] is not None and o["price_per_gpu_hour"] <= max_price
        ]
    if eu is not None:
        offers = [o for o in offers if o["eu"] == eu]
    if on_demand is not None:
        offers = [o for o in offers if o["on_demand"] == on_demand]
    if priced_only:
        offers = [o for o in offers if o["price_per_gpu_hour"] is not None]

    key = {
        "price": lambda o: (o["price_per_gpu_hour"] is None, o["price_per_gpu_hour"] or 0),
        "gpu": lambda o: (o["gpu"] or "", o["price_per_gpu_hour"] or 1e9),
        "provider": lambda o: (o["provider"] or "").lower(),
        "vram": lambda o: (-(o["vram_gb"] or 0), o["price_per_gpu_hour"] or 1e9),
        "flops": lambda o: (-(o["flops_bf16"] or 0), o["price_per_gpu_hour"] or 1e9),
    }.get(sort, None)
    if key:
        offers.sort(key=key)

    return {
        "as_of": cat["as_of"],
        "disclaimer": cat["disclaimer"],
        "count": len(offers),
        "gpu_types": sorted({o["gpu"] for o in offers if o["gpu"]}),
        "categories": sorted({o["category"] for o in offers if o["category"]}),
        "providers": sorted({o["provider"] for o in offers if o["provider"]}),
        "stats": _stats(offers),
        "offers": offers,
    }


def _cheapest(offers: list[dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    pool = [
        o for o in offers
        if o["on_demand"] and o["price_per_gpu_hour"] is not None
        and (o["gpu"] or "").upper().startswith(prefix)
    ]
    if not pool:
        return None
    best = min(pool, key=lambda o: o["price_per_gpu_hour"])
    return {
        "provider": best["provider"], "gpu": best["gpu"],
        "price_per_gpu_hour": best["price_per_gpu_hour"], "source_url": best["source_url"],
    }


def _stats(offers: list[dict[str, Any]]) -> dict[str, Any]:
    priced = [o for o in offers if o["price_per_gpu_hour"] is not None and o["on_demand"]]
    by_gpu: list[dict[str, Any]] = []
    for gname in sorted({o["gpu"] for o in offers if o["gpu"]}):
        prices = [
            o["price_per_gpu_hour"] for o in offers
            if o["gpu"] == gname and o["price_per_gpu_hour"] is not None and o["on_demand"]
        ]
        if prices:
            by_gpu.append({
                "gpu": gname, "offers": len(prices),
                "min": _round(min(prices)), "median": _round(median(prices)), "max": _round(max(prices)),
            })
    return {
        "on_demand": len([o for o in offers if o["on_demand"]]),
        "priced": len(priced),
        "eu": len([o for o in offers if o["eu"]]),
        "cheapest_overall": _cheapest(offers, ""),
        "cheapest_h100": _cheapest(offers, "H100"),
        "cheapest_h200": _cheapest(offers, "H200"),
        "cheapest_b200": _cheapest(offers, "B200"),
        "by_gpu": by_gpu,
    }
