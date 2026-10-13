import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from main import app  # noqa: E402

client = TestClient(app)


def test_health_and_index():
    assert client.get("/healthz").json() == {"ok": True}
    r = client.get("/")
    assert r.status_code == 200 and "Price Advisor" in r.text


def test_products_and_recommend():
    products = client.get("/api/products").json()
    assert len(products) == 52
    pid = products[0]["id"]
    r = client.get("/api/recommend", params={"product_id": pid})
    assert r.status_code == 200
    body = r.json()
    assert body["advice"] in {"switch", "test", "edge"}
    assert len(body["curve"]["price"]) == len(body["curve"]["mean"]) == 121
    assert 0 <= body["p_better_than_current"] <= 1


def test_validation():
    assert client.get("/api/recommend", params={"product_id": "nope"}).status_code == 404
    assert client.get("/api/recommend", params={"product_id": "bed1", "unit_cost": -1}).status_code == 422
    assert client.get("/api/recommend", params={"product_id": "bed1", "unit_cost": 100000}).status_code == 422
    assert client.get("/api/model").json()["data"]["rows"] == 676
