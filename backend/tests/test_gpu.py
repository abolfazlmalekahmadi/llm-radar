from __future__ import annotations

from fastapi.testclient import TestClient

from llmradar import gpu
from llmradar.api.app import app


def test_catalog_loads_and_enriches() -> None:
    cat = gpu.load_catalog()
    assert cat["offers"] and cat["as_of"]
    aws = next(o for o in cat["offers"] if o["provider"] == "AWS EC2" and o["gpu"] == "H100 SXM")
    assert aws["vram_gb"] == 80 and aws["flops_bf16"] == 989
    assert aws["price_per_node_hour"] == 55.04
    assert aws["price_per_gpu_hour"] == round(55.04 / 8, 2)  # derived from the node price
    assert aws["source_url"].startswith("https://")
    # every offer cites a source
    assert all(o["source_url"] for o in cat["offers"])


def test_filters_and_stats() -> None:
    h100 = gpu.list_offers(gpu="H100", on_demand=True, priced_only=True, sort="price")
    assert h100["offers"] and all("H100" in o["gpu"] for o in h100["offers"])
    prices = [o["price_per_gpu_hour"] for o in h100["offers"]]
    assert prices == sorted(prices)
    assert h100["stats"]["cheapest_h100"]["price_per_gpu_hour"] == prices[0]

    eu = gpu.list_offers(eu=True)
    assert eu["offers"] and all(o["eu"] for o in eu["offers"])

    cheap = gpu.list_offers(max_price=3.0, on_demand=True)
    assert cheap["offers"] and all(o["price_per_gpu_hour"] <= 3.0 for o in cheap["offers"])

    # the reservation-only entries drop out when on_demand is required
    res = gpu.list_offers(on_demand=False)
    assert res["offers"] and all(not o["on_demand"] for o in res["offers"])


def test_api_gpu_endpoint() -> None:
    client = TestClient(app)
    r = client.get("/api/v1/gpu", params={"gpu": "H200", "sort": "price"})
    assert r.status_code == 200
    d = r.json()
    assert d["count"] >= 1
    assert all("H200" in o["gpu"] for o in d["offers"])
    assert d["stats"]["cheapest_h200"] is not None
    # prices ascending
    assert [o["price_per_gpu_hour"] for o in d["offers"] if o["price_per_gpu_hour"]] == sorted(
        o["price_per_gpu_hour"] for o in d["offers"] if o["price_per_gpu_hour"]
    )

    assert client.get("/api/v1/gpu", params={"sort": "nope"}).status_code == 422
    alloff = client.get("/api/v1/gpu").json()
    assert alloff["count"] == len(alloff["offers"]) > 20
