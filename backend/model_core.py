"""Shared model definition used by both training (pipeline.py) and serving (main.py).

The model predicts a flat's price relative to the market, not the price itself:

    target = log(resale_price / (market S$/sqm over the previous 3 months * floor_area_sqm))

so the overall price level comes from the market index and the trees only learn
the premium or discount of this particular flat. Future months are handled by
growing the market level, which tree models could not extrapolate on their own.

Keep this module free of training-only dependencies: it is imported by the API.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from statistics import NormalDist
import urllib.request

import lightgbm as lgb
import numpy as np
import pandas as pd

MATURE_ESTATES = {
    "ANG MO KIO", "BEDOK", "BISHAN", "BUKIT MERAH", "BUKIT TIMAH", "CENTRAL AREA",
    "CLEMENTI", "GEYLANG", "KALLANG/WHAMPOA", "MARINE PARADE", "PASIR RIS",
    "QUEENSTOWN", "SERANGOON", "TAMPINES", "TOA PAYOH",
}

CAT_COLS = ["town", "flat_type", "flat_model"]
NUM_COLS = [
    "floor_area_sqm", "storey_mid", "remaining_lease_yrs", "lease_commence_date", "is_mature",
    "dist_to_closest_mrt_km", "dist_to_closest_shopping_mall_km", "dist_to_closest_primary_school_km",
    "dist_cbd_km", "primary_schools_within_1km", "primary_schools_within_2km",
    "mrt_within_500m", "mrt_within_1km", "malls_within_500m", "malls_within_1km",
    "min_distance_to_regional_hub_km",
    # town x flat_type S$/sqm over the previous 3 months, divided by the market level
    "tf_rel",
    "month_num",
]
FEATURE_COLS = NUM_COLS + CAT_COLS

MARKET_WINDOW_MONTHS = 3
DEFAULT_ANNUAL_GROWTH = 0.03   # fallback only, for model_meta.json files written before trend growth
GROWTH_TREND_MONTHS = 6        # growth after the data ends = annualised change of the market level over this many months
# Long-run scenario for the multi-year projection chart: the median S$/sqm of all resale sales rose
# 4.7% a year from 2017 to 2026 (data.gov.sg; it fell 1.2% a year over 2017-2019 within that).
SCENARIO_LONG_RUN_GROWTH = 0.047
GROWTH_CAP = 0.10              # ... clipped to +/- this, so one odd half-year cannot run away in far-ahead predictions

MODEL_FILE = "model.txt.gz"   # LightGBM text model, gzipped
HORIZON_FILE = "horizon_errors.json"   # error band for the projection chart, from horizon_backtest.py (optional)
META_FILE = "model_meta.json"


def _percentiles_from_quantiles(q: dict) -> list:
    """Approximate 1st..99th percentile ratios from the 2.5/16/84/97.5% ones: log ratio is interpolated
    linearly against the normal z-score (median = midpoint of the 16% and 84% ones), and extended
    beyond the 2.5% / 97.5% points along the outer segments."""
    nd = NormalDist()
    z_knots = [nd.inv_cdf(0.025), nd.inv_cdf(0.16), 0.0, nd.inv_cdf(0.84), nd.inv_cdf(0.975)]
    logs = [np.log(q["p2_5"]), np.log(q["p16"]), (np.log(q["p16"]) + np.log(q["p84"])) / 2,
            np.log(q["p84"]), np.log(q["p97_5"])]
    z = np.array([nd.inv_cdf(k / 100) for k in range(1, 100)])
    out = np.interp(z, z_knots, logs)
    lo, hi = z < z_knots[0], z > z_knots[-1]
    out[lo] = logs[0] + (z[lo] - z_knots[0]) * (logs[1] - logs[0]) / (z_knots[1] - z_knots[0])
    out[hi] = logs[-1] + (z[hi] - z_knots[-1]) * (logs[-1] - logs[-2]) / (z_knots[-1] - z_knots[-2])
    return np.exp(out).tolist()


def month_index(year, month):
    """Months since year 0, so consecutive months differ by 1."""
    return np.asarray(year) * 12 + np.asarray(month) - 1


def remaining_lease_years(lease_commence_date, year, month):
    """Matches HDB's published remaining lease to within a few months on average."""
    return np.maximum(0.0, 99.5 - (np.asarray(year) + (np.asarray(month) - 1) / 12 - np.asarray(lease_commence_date)))


LEASE_BANDS = [0, 60, 70, 80, 90, 100]            # remaining lease years
LEASE_BAND_LABELS = ["<60", "60-69", "70-79", "80-89", "90+"]


def lease_band(years) -> np.ndarray:
    """Label of the remaining lease band for each value in `years` (array-like)."""
    idx = np.clip(np.searchsorted(LEASE_BANDS, np.asarray(years, dtype=float), side="right") - 1, 0, len(LEASE_BAND_LABELS) - 1)
    return np.array(LEASE_BAND_LABELS)[idx]


def pick_range(table: dict, town: str, band: str) -> tuple:
    """The most specific error-ratio entry with enough test sales: town x lease band, then town,
    then lease band, then overall. Returns (entry, level)."""
    town = str(town).upper().strip()
    for level, key in (("town_lease", f"{town}|{band}"), ("town", town), ("lease_band", band)):
        hit = table.get(level, {}).get(key)
        if hit:
            return hit, level
    return table["overall"], "overall"


def tf_key(town: str, flat_type: str) -> str:
    return f"{str(town).upper().strip()}|{str(flat_type).upper().strip()}"


def trailing_market_levels(ym: pd.Series, psm: pd.Series, town: pd.Series, flat_type: pd.Series):
    """For each month, the median of the monthly median S$/sqm over the previous
    MARKET_WINDOW_MONTHS months (the current month is excluded, so there is no leakage).

    Returns (market, town_type): two DataFrames indexed by month index, covering the
    data's months plus one extra month after the last one. That extra month holds the
    values the API serves for new predictions.
    """
    months = range(int(ym.min()), int(ym.max()) + 2)
    frame = pd.DataFrame({"ym": ym.values, "psm": psm.values,
                          "key": [tf_key(t, f) for t, f in zip(town, flat_type)]})

    def trailing(monthly: pd.Series) -> pd.Series:
        full = monthly.reindex(months)
        return full.shift(1).rolling(MARKET_WINDOW_MONTHS, min_periods=1).median()

    market = trailing(frame.groupby("ym")["psm"].median()).rename("mkt_psm")
    per_key = frame.groupby(["key", "ym"])["psm"].median().unstack("key")
    town_type = per_key.reindex(months).shift(1).rolling(MARKET_WINDOW_MONTHS, min_periods=1).median()
    return market, town_type


def trend_growth(market: pd.Series, serve_ym: int) -> float:
    """Annual growth implied by the market level's change over the last GROWTH_TREND_MONTHS
    months, capped at +/- GROWTH_CAP. Backtested 2019-2026, this beat a fixed 3%/yr at every horizon."""
    now, then = market.get(serve_ym), market.get(serve_ym - GROWTH_TREND_MONTHS)
    if now is None or then is None or not (now > 0 and then > 0):
        return DEFAULT_ANNUAL_GROWTH
    g = (now / then) ** (12 / GROWTH_TREND_MONTHS) - 1
    return float(np.clip(g, -GROWTH_CAP, GROWTH_CAP))


def to_model_frame(X: pd.DataFrame, categories: dict) -> pd.DataFrame:
    """Order columns and give categoricals the exact categories seen in training."""
    X = X[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c].astype(str).str.strip(), categories=categories[c])
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def save_booster(booster: lgb.Booster, path: str) -> None:
    with gzip.open(path, "wt", compresslevel=9) as f:
        f.write(booster.model_to_string())


def load_booster(path: str) -> lgb.Booster:
    with gzip.open(path, "rt") as f:
        return lgb.Booster(model_str=f.read())


RECENT_TX_FILE = "recent_transactions.csv.gz"
RELEASED_FILES = (MODEL_FILE, RECENT_TX_FILE)   # too big to commit every month: stored as GitHub Release assets


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_artefacts(data_dir: str, meta: dict) -> None:
    """Download the files listed in meta["release"] if they are missing or don't match their checksum.

    The monthly retrain uploads model.txt.gz and recent_transactions.csv.gz to a GitHub Release and
    records the release URL and SHA-256 of each file in model_meta.json, which stays in git. A
    model_meta.json without a "release" block (e.g. after a local pipeline run) uses local files as they are.
    """
    release = meta.get("release")
    if not release:
        return
    for name, sha in release["files"].items():
        path = os.path.join(data_dir, name)
        if os.path.exists(path) and sha256_file(path) == sha:
            continue
        url = f"{release['base_url']}/{name}"
        tmp = path + ".download"
        for attempt in range(1, 4):
            try:
                print(f"Downloading {url} (attempt {attempt}) ...")
                with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                got = sha256_file(tmp)
                if got != sha:
                    raise ValueError(f"checksum mismatch for {name}: got {got[:12]}, expected {sha[:12]}")
                os.replace(tmp, path)
                break
            except Exception as e:
                print(f"  failed: {e}")
                if os.path.exists(tmp):
                    os.remove(tmp)
                if attempt == 3:
                    raise RuntimeError(f"Could not download {name} from {url}") from e
                time.sleep(5 * attempt)


class PriceModel:
    """Loads model.txt.gz + model_meta.json and turns request rows into prices."""

    def __init__(self, data_dir: str):
        with open(os.path.join(data_dir, META_FILE)) as f:
            self.meta = json.load(f)
        ensure_artefacts(data_dir, self.meta)
        self.booster = load_booster(os.path.join(data_dir, MODEL_FILE))
        lookup = self.meta["market_lookup"]
        self.as_of_ym = int(lookup["serve_ym"])   # first month after the training data
        self.market_psm = float(lookup["market_psm"])
        self.town_type_psm = lookup["town_type_psm"]
        self.annual_growth = float(self.meta.get("annual_growth", DEFAULT_ANNUAL_GROWTH))
        band_path = os.path.join(data_dir, HORIZON_FILE)
        self.horizon_errors = None
        if os.path.exists(band_path):
            with open(band_path) as f:
                self.horizon_errors = json.load(f)

    # -- lookups ------------------------------------------------------------
    def town_type_level(self, town: str, flat_type: str):
        """Recent S$/sqm for a town and flat type, or None if there were no recent sales."""
        v = self.town_type_psm.get(tf_key(town, flat_type))
        return None if v is None else float(v)

    def display_psm(self, town: str, flat_type: str) -> dict:
        """Plain median S$/sqm of recent sales for display, with sale count and period.
        Falls back to the Singapore-wide figure when the town has no recent sales of that type."""
        disp = self.meta["market_lookup"]["display"]
        hit = disp["town_type"].get(tf_key(town, flat_type))
        stats = hit or disp["overall"]
        return {
            "median_psm": stats["median_psm"], "n_sales": stats["n_sales"],
            "from_month": disp["from_month"], "to_month": disp["to_month"],
            "source": "town_flat_type_median" if hit else "singapore_wide_fallback",
            "low_sample": bool(hit) and stats["n_sales"] < disp["low_sample_below"],
        }

    def growth_factor(self, year: int, month: int, annual_growth: float = None) -> float:
        g = self.annual_growth if annual_growth is None else annual_growth
        months_ahead = max(0, int(month_index(year, month)) - self.as_of_ym)
        return (1 + g) ** (months_ahead / 12)

    # -- prediction ---------------------------------------------------------
    def build_features(self, rows: pd.DataFrame) -> pd.DataFrame:
        """rows needs: year, month_num, town, flat_type, flat_model, floor_area_sqm, storey_mid,
        lease_commence_date and the distance / count columns. Lease, maturity and the
        market feature are derived here so clients cannot send inconsistent values."""
        X = rows.copy()
        X["town"] = X["town"].astype(str).str.upper().str.strip()
        X["flat_type"] = X["flat_type"].astype(str).str.upper().str.strip()
        X["is_mature"] = X["town"].isin(MATURE_ESTATES).astype(int)
        X["remaining_lease_yrs"] = remaining_lease_years(X["lease_commence_date"], X["year"], X["month_num"])
        if "season_month" in X:   # month-of-year the model sees, when it should differ from the sale month
            X["month_num"] = X["season_month"]
        tf = [self.town_type_level(t, f) for t, f in zip(X["town"], X["flat_type"])]
        X["tf_rel"] = [np.nan if v is None else v / self.market_psm for v in tf]
        return X

    def predict(self, rows: pd.DataFrame, annual_growth: float = None) -> np.ndarray:
        """annual_growth overrides the market growth assumed after the data ends (default: the recent trend)."""
        X = self.build_features(rows)
        rel = np.exp(self.booster.predict(to_model_frame(X, self.meta["categories"])))
        growth = np.array([self.growth_factor(y, m, annual_growth) for y, m in zip(rows["year"], rows["month_num"])])
        return rel * self.market_psm * growth * X["floor_area_sqm"].to_numpy(dtype=float)

    def error_ratios(self, town: str = None, lease_yrs: float = None) -> tuple:
        """Actual / predicted ratios from the month-by-month test for flats like this one:
        ({"q": 4 quantiles, "pct": 1st..99th percentiles, "n": test sales}, basis dict).
        Uses the town / lease band table when the model has one and town and lease are given."""
        table = self.meta.get("error_ratios_by")
        if table and town is not None and lease_yrs is not None:
            band = str(lease_band([lease_yrs])[0])
            entry, level = pick_range(table, town, band)
            return entry, {"level": level, "town": str(town).upper().strip(), "lease_band": band, "n": entry["n"]}
        # Models trained before the table existed: one range for every flat
        q = self.meta["error_ratio_quantiles"]
        pct = self.meta.get("error_ratio_percentiles") or _percentiles_from_quantiles(q)
        return {"q": q, "pct": pct, "n": self.meta.get("holdout", {}).get("test_rows")}, {"level": "overall"}

    def price_range(self, price: float, town: str = None, lease_yrs: float = None) -> dict:
        """Empirical bands from held-out errors (actual / predicted ratios)."""
        q = self.error_ratios(town, lease_yrs)[0]["q"]
        return {
            "price_low_68": round(price * q["p16"], 0), "price_high_68": round(price * q["p84"], 0),
            "price_low_95": round(price * q["p2_5"], 0), "price_high_95": round(price * q["p97_5"], 0),
        }

    def horizon_band(self, months_ahead) -> "tuple | None":
        """(low, high) ratios of actual / trend-predicted price for points `months_ahead` months after the
        data ends, from the horizon backtest: interpolated in log between its horizons and held flat
        outside them. None if there is no backtest file."""
        if not self.horizon_errors:
            return None
        pts = sorted(self.horizon_errors["points"], key=lambda p: p["months"])
        xs = [p["months"] for p in pts]
        lo = np.exp(np.interp(months_ahead, xs, [np.log(p["p10"]) for p in pts]))
        hi = np.exp(np.interp(months_ahead, xs, [np.log(p["p90"]) for p in pts]))
        return lo, hi

    def price_percentiles(self, price: float, town: str = None, lease_yrs: float = None) -> list:
        """Price at the 1st..99th percentile of what flats like this, predicted at `price`, actually sold
        for (from the month-by-month test's actual / predicted ratios). For the "check a price" feature."""
        return [round(price * r, 0) for r in self.error_ratios(town, lease_yrs)[0]["pct"]]
