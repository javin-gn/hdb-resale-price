"""Smoke tests for the API with the real model. Run from backend/: python -m pytest -q tests"""
import os
from datetime import date

from conftest import FLAT
from model_core import RELEASED_FILES, sha256_file


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_released_files_match_meta(meta):
    """If the model lives in a GitHub Release, the local copies must be the exact released files."""
    release = meta.get("release")
    if not release:
        return
    import main
    assert set(release["files"]) == set(RELEASED_FILES)
    for name, sha in release["files"].items():
        assert sha256_file(os.path.join(main.DATA_DIR, name)) == sha


def test_predict(client, meta):
    r = client.post("/api/predict", json=FLAT)
    assert r.status_code == 200, r.text
    d = r.json()
    price = d["predicted_price"]
    assert 300_000 < price < 2_000_000
    assert d["price_low_95"] < d["price_low_68"] < price < d["price_high_68"] < d["price_high_95"]
    assert d["data_through"] == meta["trained_through"]
    assert d["mape"].endswith("%") and d["median_ape"].endswith("%")
    assert d["test_period"]


def test_predict_future_uses_growth(client, meta):
    later = dict(FLAT, year=FLAT["year"] + 3)
    d = client.post("/api/predict", json=later).json()
    serve_ym = meta["market_lookup"]["serve_ym"]
    months_ahead = (later["year"] * 12 + later["month_num"] - 1) - serve_ym
    expected = (1 + meta["annual_growth"]) ** (months_ahead / 12)
    assert abs(d["time_factor"] - expected) < 1e-3


def test_predict_rejects_bad_input(client):
    bad = dict(FLAT)
    del bad["floor_area_sqm"]
    assert client.post("/api/predict", json=bad).status_code == 422


def test_projection(client):
    r = client.post("/api/projection", json=FLAT)
    assert r.status_code == 200, r.text
    d = r.json()
    today = date.today()
    assert d["months"][0] == f"{today.year}-{today.month:02d}"
    assert len(d["months"]) == 21 and len(d["remaining_lease_yrs"]) == 21
    assert d["remaining_lease_yrs"][0] > d["remaining_lease_yrs"][-1]
    s = {x["key"]: x for x in d["scenarios"]}
    assert set(s) == {"trend", "flat", "longrun"}
    for x in s.values():
        assert len(x["prices"]) == 21 and all(p > 0 for p in x["prices"])
    # Before any market growth applies, every scenario starts from the same price
    assert len({x["prices"][0] for x in s.values()}) == 1
    # Long-run growth (+4.7%/yr) must end above a flat market
    assert s["longrun"]["prices"][-1] > s["flat"]["prices"][-1]


def test_nearby(client):
    r = client.get("/api/nearby", params={"lat": 1.2935, "lon": 103.8045, "flat_type": "4 ROOM"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["radius_m"] == 200 and d["months"] == 12
    assert d["summary"]["count"] >= len(d["transactions"]) > 0
    for t in d["transactions"]:
        assert t["distance_m"] <= 200 and t["flat_type"] == "4 ROOM"
    assert client.get("/api/nearby", params={"lat": 1.29, "lon": 103.8, "radius": 5}).status_code == 422


def test_market_price_psm(client):
    d = client.get("/api/market-price-psm", params={"town": "ANG MO KIO", "flat_type": "4 ROOM"}).json()
    assert d["hist_price_psm"] > 1000 and d["n_sales"] > 0
    assert d["source"] == "town_flat_type_median"
