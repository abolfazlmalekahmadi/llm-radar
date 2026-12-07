from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from llmradar import gpu, gpu_live
from llmradar.api.app import app
from llmradar.http import FetchResult

MISSING = "/tmp/does-not-exist-gpu-cache.json"


class StubFetcher:
    """A Fetcher stand-in that returns a canned response and records the calls."""

    def __init__(self, result: FetchResult):
        self.result = result
        self.calls: list = []

    async def fetch(self, url: str, **kw):
        self.calls.append((url, kw))
        return self.result

    async def post_json(self, url: str, payload, **kw):
        self.calls.append((url, payload))
        return self.result


def _json_result(payload) -> FetchResult:
    return FetchResult(url="x", status=200, content=json.dumps(payload).encode())


# --------------------------------------------------------------------------- #
# Curated catalogue
# --------------------------------------------------------------------------- #
def test_catalog_loads_and_enriches() -> None:
    cat = gpu.load_catalog()
    assert cat["offers"] and cat["as_of"]
    aws = next(o for o in cat["offers"] if o["provider"] == "AWS EC2" and o["gpu"] == "H100 SXM")
    assert aws["vram_gb"] == 80 and aws["flops_bf16"] == 989
    assert aws["price_per_node_hour"] == 55.04
    assert aws["price_per_gpu_hour"] == round(55.04 / 8, 2)  # derived from the node price
    assert aws["source_url"].startswith("https://")
    assert all(o["source_url"] for o in cat["offers"])


def test_filters_and_stats() -> None:
    h100 = gpu.list_offers(cache_path=MISSING, gpu="H100", on_demand=True, priced_only=True, sort="price")
    assert h100["offers"] and all("H100" in o["gpu"] for o in h100["offers"])
    prices = [o["price_per_gpu_hour"] for o in h100["offers"]]
    assert prices == sorted(prices)
    assert h100["stats"]["cheapest_h100"]["price_per_gpu_hour"] == prices[0]

    eu = gpu.list_offers(cache_path=MISSING, eu=True)
    assert eu["offers"] and all(o["eu"] for o in eu["offers"])

    cheap = gpu.list_offers(cache_path=MISSING, max_price=3.0, on_demand=True)
    assert cheap["offers"] and all(o["price_per_gpu_hour"] <= 3.0 for o in cheap["offers"])

    res = gpu.list_offers(cache_path=MISSING, on_demand=False)
    assert res["offers"] and all(not o["on_demand"] for o in res["offers"])


# --------------------------------------------------------------------------- #
# Merge + cache
# --------------------------------------------------------------------------- #
def test_merge_overrides_and_appends() -> None:
    curated = [
        {"provider": "Lambda", "gpu": "H100 SXM", "price_per_gpu_hour": 4.59, "category": "Neocloud"},
        {"provider": "Seeweb", "gpu": "H200 SXM", "price_per_gpu_hour": 2.81, "category": "Bare-metal"},
    ]
    live = [
        {"provider": "Lambda", "gpu": "H100 SXM", "price_per_gpu_hour": 3.99, "live": True, "aggregator": "Shadeform"},
        {"provider": "Crusoe", "gpu": "L40S", "price_per_gpu_hour": 1.50, "live": True, "aggregator": "Shadeform"},
    ]
    out = gpu.merge_offers(curated, live)
    assert len(out) == 3  # one overridden, one appended
    lam = next(o for o in out if o["provider"] == "Lambda")
    assert lam["price_per_gpu_hour"] == 3.99 and lam["live"] is True and lam["aggregator"] == "Shadeform"
    assert any(o["provider"] == "Crusoe" for o in out)
    assert next(o for o in out if o["provider"] == "Seeweb")["price_per_gpu_hour"] == 2.81  # untouched


def test_cache_roundtrip_and_effective(tmp_path: Path) -> None:
    cache = tmp_path / "gpu_live.json"
    gpu.write_cache({"updated_at": "2026-12-07T00:00:00+00:00", "live": [
        {"provider": "Crusoe", "gpu": "L40S", "price_per_gpu_hour": 1.5, "live": True, "aggregator": "Shadeform"},
    ], "sources": [{"id": "shadeform", "ok": True}]}, cache)
    assert gpu.read_cache(cache)["sources"][0]["id"] == "shadeform"

    eff = gpu.effective_catalog(None, cache)  # path None => the real curated file
    assert eff["live"] is True and eff["updated_at"].startswith("2026-12-07")
    assert any(o["provider"] == "Crusoe" and o["live"] for o in eff["offers"])

    assert gpu.read_cache(tmp_path / "nothing.json") is None


# --------------------------------------------------------------------------- #
# Live handlers
# --------------------------------------------------------------------------- #
def test_shadeform_handler_aggregates_and_maps() -> None:
    payload = {"instance_types": [
        {"cloud": "lambdalabs", "gpu_type": "H100", "num_gpus": 8, "hourly_price": 3192,
         "availability": [{"available": True, "display_name": "US, Dallas, TX"}]},
        {"cloud": "lambdalabs", "gpu_type": "H100", "num_gpus": 1, "hourly_price": 429,
         "availability": [{"available": True, "display_name": "US, Austin, TX"}]},
        {"cloud": "scaleway", "gpu_type": "L4", "num_gpus": 1, "hourly_price": 95,
         "availability": [{"available": True, "display_name": "FR, Paris"}]},
        {"cloud": "crusoe", "gpu_type": "H100", "num_gpus": 8, "hourly_price": 1200,
         "availability": [{"available": False, "display_name": "US, Houston, TX"}]},  # not online
        {"cloud": "verda", "gpu_type": "A6000", "num_gpus": 1, "hourly_price": 50,
         "availability": [{"available": True, "display_name": "FI, Helsinki"}]},  # unmapped GPU
    ]}
    offers = asyncio.run(
        gpu_live.fetch_shadeform(StubFetcher(_json_result(payload)), {"url": "https://x"}, None)
    )
    by = {(o["provider"], o["gpu"]): o for o in offers}
    assert by[("Lambda", "H100 SXM")]["price_per_gpu_hour"] == 3.99  # min over 8× and 1×
    assert by[("Scaleway", "L4")]["price_per_gpu_hour"] == 0.95
    assert by[("Scaleway", "L4")]["eu"] is True
    assert all(o["live"] and o["aggregator"] == "Shadeform" for o in offers)
    assert ("Crusoe", "H100 SXM") not in by  # offline configs dropped


def test_html_handler_parses_price() -> None:
    html = '<td>1 x NVIDIA H100 80GB</td>' + '<x>' * 30 + 'Starting At $1.68/hr'
    spec = {"id": "lat", "provider": "Latitude.sh", "gpu": "H100 SXM", "url": "https://x",
            "pattern": r"1 x NVIDIA H100 80GB[\s\S]{0,6000}?\$([0-9]+\.[0-9]{2})/hr"}
    offers = asyncio.run(
        gpu_live.fetch_html(StubFetcher(FetchResult(url="x", status=200, content=html.encode())), spec, None)
    )
    assert offers[0]["price_per_gpu_hour"] == 1.68
    assert offers[0]["gpu"] == "H100 SXM" and offers[0]["live"]


def test_number_parsing() -> None:
    assert gpu_live._to_float("1.68") == 1.68
    assert gpu_live._to_float("1,68") == 1.68
    assert gpu_live._to_float("1.234,56") == 1234.56
    assert gpu_live._to_float("1,234.56") == 1234.56
    assert gpu_live._to_float("") is None


def test_refresh_writes_cache(tmp_path: Path, monkeypatch) -> None:
    payload = {"instance_types": [
        {"cloud": "crusoe", "gpu_type": "L40S", "num_gpus": 1, "hourly_price": 150,
         "availability": [{"available": True, "display_name": "US, Houston, TX"}]},
    ]}
    monkeypatch.setattr(gpu_live, "load_sources", lambda *a, **k: [
        {"id": "shadeform", "kind": "api", "provider": "Shadeform", "url": "https://x", "enabled": True},
        {"id": "runpod", "kind": "api", "provider": "Runpod", "url": "https://y",
         "needs_key": "RUNPOD_API_KEY", "enabled": True},
    ])
    cache = tmp_path / "live.json"
    settings = SimpleNamespace(gpu_cache_file=cache, runpod_api_key=None)
    report = asyncio.run(gpu_live.refresh(StubFetcher(_json_result(payload)), settings=settings))
    assert report["live"] == 1
    health = {h["id"]: h for h in report["sources"]}
    assert health["shadeform"]["ok"] is True
    assert health["runpod"]["ok"] is False and "RUNPOD_API_KEY" in health["runpod"]["error"]
    saved = gpu.read_cache(cache)
    assert saved["live"][0]["provider"] == "Crusoe"


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def test_api_gpu_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(gpu, "read_cache", lambda *a, **k: None)  # curated-only, ignore any cache
    client = TestClient(app)
    r = client.get("/api/v1/gpu", params={"gpu": "H200", "sort": "price"})
    assert r.status_code == 200
    d = r.json()
    assert d["count"] >= 1 and all("H200" in o["gpu"] for o in d["offers"])
    assert d["stats"]["cheapest_h200"] is not None
    assert d["live"] is False and d["updated_at"] is None

    assert client.get("/api/v1/gpu", params={"sort": "nope"}).status_code == 422
    alloff = client.get("/api/v1/gpu").json()
    assert alloff["count"] == len(alloff["offers"]) > 20


def test_api_gpu_serves_cache(monkeypatch) -> None:
    fake = {"updated_at": "2026-12-07T00:00:00+00:00", "sources": [{"id": "shadeform", "ok": True}],
            "live": [{"provider": "Crusoe", "gpu": "L40S", "price_per_gpu_hour": 1.5,
                      "live": True, "aggregator": "Shadeform", "category": "Live market"}]}
    monkeypatch.setattr(gpu, "read_cache", lambda *a, **k: fake)
    d = TestClient(app).get("/api/v1/gpu").json()
    assert d["live"] is True and d["updated_at"].startswith("2026-12-07")
    assert any(o["provider"] == "Crusoe" and o["live"] for o in d["offers"])
