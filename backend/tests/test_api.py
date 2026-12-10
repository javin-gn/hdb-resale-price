"""Smoke tests for the API with the real model. Run from backend/: python -m pytest -q tests"""
import os
from datetime import date

import numpy as np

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

    # "Check a price": 1st..99th percentiles, rising, and consistent with the 68% / 95% ranges
    pc = d["price_percentiles"]
    assert len(pc) == 99 and all(a <= b for a, b in zip(pc, pc[1:]))
    assert pc[1] <= d["price_low_95"] <= pc[2] and pc[96] <= d["price_high_95"] <= pc[97]
    assert pc[14] <= d["price_low_68"] <= pc[16] and pc[82] <= d["price_high_68"] <= pc[84]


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
    # Error band: present only when data/horizon_errors.json exists
    import main
    assert (d["band"] is None) == (main.price_model.horizon_errors is None)


def test_projection_band(client, monkeypatch):
    """With a horizon backtest file loaded, the band brackets the trend line and widens further ahead."""
    import main
    fake = {"data": "2017-02..2026-06", "quantiles": [0.1, 0.5, 0.9], "points": [
        {"months": 3, "cutoffs": 14, "p10": 0.95, "p50": 1.0, "p90": 1.05},
        {"months": 60, "cutoffs": 5, "p10": 0.75, "p50": 1.0, "p90": 1.25}]}
    monkeypatch.setattr(main.price_model, "horizon_errors", fake)
    d = client.post("/api/projection", json=FLAT).json()
    b, trend = d["band"], next(x for x in d["scenarios"] if x["key"] == "trend")["prices"]
    assert b["scenario"] == "trend" and b["share"] == 0.8 and b["start_points"] == 14
    assert len(b["low"]) == len(b["high"]) == len(trend)
    assert all(lo < p < hi for lo, p, hi in zip(b["low"], trend, b["high"]))
    width = [(hi - lo) / p for lo, p, hi in zip(b["low"], trend, b["high"])]
    assert width[-1] > 3 * width[0]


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


def test_ranges_by_town_and_lease(client, monkeypatch):
    """With a town / lease band table, a flat gets the most specific range with enough test sales."""
    import main
    from model_core import lease_band, pick_range

    assert list(lease_band([45, 59.9, 60, 75, 89.9, 90, 99.5])) == ["<60", "<60", "60-69", "70-79", "80-89", "90+", "90+"]

    def entry(lo68, hi68, n):   # ratios spread evenly in log space between the 95% ends
        q = {"p2_5": lo68 - 0.04, "p16": lo68, "p84": hi68, "p97_5": hi68 + 0.04}
        pct = list(np.interp(np.arange(1, 100), [1, 2.5, 16, 84, 97.5, 99],
                             [q["p2_5"] - 0.01, q["p2_5"], lo68, hi68, q["p97_5"], q["p97_5"] + 0.01]))
        return {"n": n, "q": q, "pct": pct}

    table = {"overall": entry(0.96, 1.04, 20000), "min_sales": 300,
             "town_lease": {}, "town": {"QUEENSTOWN": entry(0.92, 1.08, 600)}, "lease_band": {"<60": entry(0.95, 1.05, 6000)}}
    assert pick_range(table, "queenstown", "70-79")[1] == "town"
    assert pick_range(table, "TAMPINES", "<60")[1] == "lease_band"
    assert pick_range(table, "TAMPINES", "90+")[1] == "overall"

    monkeypatch.setitem(main.price_model.meta, "error_ratios_by", table)
    d = client.post("/api/predict", json=FLAT).json()   # Queenstown
    price = d["predicted_price"]
    assert d["range_basis"]["level"] == "town" and d["range_basis"]["n"] == 600
    assert abs(d["price_low_68"] / price - 0.92) < 0.001 and abs(d["price_high_68"] / price - 1.08) < 0.001
    assert abs(d["price_percentiles"][15] / price - 0.92) < 0.001
    other = client.post("/api/predict", json={**FLAT, "town": "TAMPINES", "lease_commence_date": 2020}).json()
    assert other["range_basis"]["level"] == "overall"
    assert abs(other["price_high_68"] / other["predicted_price"] - 1.04) < 0.001


def test_primary_school_list():
    """The school list is MOE's: no student care centres, no duplicates, schools without "Primary School" in the name."""
    import json
    from schools import display_name
    schools = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "primary_schools_cache.json")))
    names = [s["school_name"] for s in schools]
    assert 170 <= len(names) <= 200 and len(set(names)) == len(names)
    assert not [n for n in names if "@" in n or "Pte Ltd" in n or "Afterschool" in n]
    assert {"Ai Tong School", "Rosyth School", "CHIJ (Kellock)", "St. Hilda's Primary School"} <= set(names)
    assert display_name("ST. ANDREW'S SCHOOL (JUNIOR)") == "St. Andrew's School (Junior)"
