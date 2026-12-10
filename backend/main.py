from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import httpx
import os
from dotenv import load_dotenv
from feature_generator import FeatureGenerator # Importing from the file in your root folder
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pydantic import BaseModel
import pandas as pd
import numpy as np
from model_core import PriceModel, RECENT_TX_FILE, month_index, remaining_lease_years, SCENARIO_LONG_RUN_GROWTH
from datetime import date
from typing import Optional
# Resolve paths relative to this file so the app works regardless of the CWD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = FastAPI(title="HDB Resale Price API")
executor = ThreadPoolExecutor()
token_lock = asyncio.Lock()
ONEMAP_TOKEN = None

# --- CORS ---
# Comma-separated list of allowed frontend origins, e.g.
#   ALLOWED_ORIGINS=https://hdb-resale.vercel.app,http://localhost:5500
# ALLOWED_ORIGIN_REGEX can additionally allow Vercel preview deployments.
_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:8080",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
    allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# --- 1. LOAD ML MODEL ---
# Written by pipeline.py: data/model.txt.gz (LightGBM) + data/model_meta.json (metrics,
# categories, recent market S$/sqm lookup). See model_core.py for how prices are built.
price_model = PriceModel(DATA_DIR)
_holdout = price_model.meta["holdout"]
model_r2 = _holdout["r2"]
mae = _holdout["mae"]
mape = _holdout["mape"]
rmse = _holdout["rmse"]
median_ape = _holdout.get("median_ape")  # half of holdout predictions were within this % of the actual price
# Month-by-month test (from_month..to_month); older model_meta.json files have a single test year instead
test_period = (f"{_holdout['from_month']} to {_holdout['to_month']}" if "from_month" in _holdout
               else str(_holdout.get("test_year", "")))

async def get_current_onemap_token():
    """
    Automated credential authentication wrapper for the OneMap gateway engine using HTTPX (Async).
    """
    print("🔑 Authenticating developer credentials with OneMap Security Gateway...")
    login_url = "https://www.onemap.gov.sg/api/auth/post/getToken"
   
    # Securely retrieve constants from your root `.env` system environment file
    email = os.getenv("ONEMAP_EMAIL")
    password = os.getenv("ONEMAP_PASSWORD")

    if not email or not password:
        raise ValueError(
            "❌ Missing Credentials! Ensure ONEMAP_EMAIL and ONEMAP_PASSWORD "
            "are defined inside your workspace root `.env` configuration file."
        )
    
    payload = {
        "email": email,
        "password": password
    }

    try:
        # Use httpx.AsyncClient() for non-blocking asynchronous requests
        async with httpx.AsyncClient() as client:
            response_obj = await client.post(login_url, json=payload)
            
        if response_obj.status_code != 200:
            print(f"❌ Handshake Denied: Status {response_obj.status_code}")
            return None
        
        response = response_obj.json()
        token = response.get("access_token")
        print("✅ Handshake successful. Valid 72-hour API token generated.")
        return token
    
    except Exception as e:
        print(f"❌ Security gateway transmission failed: {e}")
        return None

@app.get("/")
@app.get("/health")
async def health():
    """Health check. The UI is served separately (Vercel)."""
    return {"status": "ok"}


@app.on_event("startup")
async def startup_event():
    """Runs automatically when the FastAPI server starts up."""
    global ONEMAP_TOKEN
    try:
        ONEMAP_TOKEN = await get_current_onemap_token()
    except ValueError as e:
        # Don't crash the whole API; /api/search will retry and report the error.
        print(f"⚠️  OneMap auth skipped at startup: {e}")
        ONEMAP_TOKEN = None


@app.get("/api/search")
async def search_address(q: str):
    global ONEMAP_TOKEN
    
    if not q or len(q) < 3:
        return []

    # 1. Thread-safe Token Refresh Logic
    if not ONEMAP_TOKEN:
        async with token_lock:
            # Re-check inside the lock to avoid redundant calls
            if not ONEMAP_TOKEN:
                ONEMAP_TOKEN = await get_current_onemap_token()
                if not ONEMAP_TOKEN:
                    raise HTTPException(status_code=500, detail="Authentication failed")

    # 2. API Call with persistent error handling
    url = "https://www.onemap.gov.sg/api/common/elastic/search"
    headers = {"Authorization": ONEMAP_TOKEN, "User-Agent": "FastAPI-Bootstrap-Map-App/1.0"}
    params = {"searchVal": q, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": "1"}
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, params=params, headers=headers, timeout=5.0)
            
            # Handle token expiration specifically
            if response.status_code in [401, 403]:
                ONEMAP_TOKEN = None # Force re-auth on next request
                return {"error": "Token expired, please retry."}
                
            response.raise_for_status()
            return response.json().get("results", [])
            
        except httpx.HTTPError:
            return {"error": "OneMap API unreachable"}



@app.get("/api/calculate")
async def calculate_metrics(address: str):
    loop = asyncio.get_event_loop()
    # This runs the blocking genDS function in a separate thread
    metrics = await loop.run_in_executor(executor, FeatureGenerator, address)
    return metrics

@app.get("/api/config")
async def get_config():
    with open(os.path.join(DATA_DIR, 'hdb_constants.json'), 'r') as f:
        data = json.load(f)
    return data

@app.get("/api/market-price-psm")
@app.get("/market-price-psm")
def market_price_psm(town: str, flat_type: str):
    """Median S$/sqm of all sales in the last 3 months of data for this town and flat type,
    with the sale count. Display only: the model uses its own 3-month market level."""
    town = town.upper().strip()
    flat_type = flat_type.upper().strip()
    d = price_model.display_psm(town, flat_type)
    return {
        "town": town,
        "flat_type": flat_type,
        "hist_price_psm": d["median_psm"],
        "n_sales": d["n_sales"],
        "from_month": d["from_month"],
        "to_month": d["to_month"],
        "low_sample": d["low_sample"],
        "source": d["source"],
    }

# --- Nearby transactions (map) ---
# Written by pipeline.py: the last 24 months of sales with coordinates.
RECENT_TX = pd.read_csv(os.path.join(DATA_DIR, RECENT_TX_FILE))  # downloaded with the model if released
RECENT_TX["psm"] = RECENT_TX["resale_price"] / RECENT_TX["floor_area_sqm"]
_TX_LAT = np.radians(RECENT_TX["lat"].to_numpy())
_TX_LON = np.radians(RECENT_TX["lon"].to_numpy())
_TX_LATEST = RECENT_TX["month"].max()


@app.get("/api/nearby")
def nearby_transactions(
    lat: float = Query(..., ge=1.1, le=1.5),
    lon: float = Query(..., ge=103.5, le=104.1),
    radius: int = Query(200, ge=50, le=1000, description="metres"),
    months: int = Query(12, ge=1, le=24),
    flat_type: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200),
):
    """Sales within `radius` m of the pin in the last `months` months of data, newest first.
    A 200 m radius over 12 months, same flat type, is the default: in Apr-Jun 2026 it found
    a median of 14 comparable sales and at least 3 for 96% of locations."""
    p1, l1 = np.radians(lat), np.radians(lon)
    a = np.sin((_TX_LAT - p1) / 2) ** 2 + np.cos(p1) * np.cos(_TX_LAT) * np.sin((_TX_LON - l1) / 2) ** 2
    dist_m = 6371000 * 2 * np.arcsin(np.sqrt(a))

    start = (pd.Period(_TX_LATEST, freq="M") - (months - 1)).strftime("%Y-%m")
    mask = (dist_m <= radius) & (RECENT_TX["month"].to_numpy() >= start)
    if flat_type:
        mask &= RECENT_TX["flat_type"].to_numpy() == flat_type.upper().strip()

    hits = RECENT_TX.loc[mask].assign(distance_m=dist_m[mask].round(0))
    hits = hits.sort_values(["month", "distance_m"], ascending=[False, True])
    summary = {
        "count": int(len(hits)),
        "median_price": float(hits["resale_price"].median()) if len(hits) else None,
        "median_psm": round(float(hits["psm"].median()), 0) if len(hits) else None,
    }
    rows = hits.head(limit)[["month", "block", "street_name", "flat_type", "storey_range", "floor_area_sqm",
                             "flat_model", "lease_commence_date", "resale_price", "psm", "lat", "lon",
                             "distance_m"]]
    rows = rows.assign(psm=rows["psm"].round(0))
    return {
        "radius_m": radius, "months": months, "flat_type": flat_type, "from_month": start,
        "data_through": _TX_LATEST, "summary": summary, "transactions": rows.to_dict(orient="records"),
    }


# Fields the frontend sends. Lease, maturity and the market level are derived on the
# server (model_core.PriceModel.build_features), so the client-side copies are optional
# and ignored.
class ValuationRequest(BaseModel):
    year: int
    month_num: int
    floor_area_sqm: float
    storey_midpoint: float
    lease_commence_date: int
    town: str
    flat_type: str
    flat_models: str
    dist_to_closest_mrt_km: float
    dist_to_closest_shopping_mall_km: float
    dist_to_closest_primary_school_km: float
    min_distance_to_regional_hub_km: float
    dist_cbd_km: float
    sch_within_1km: int
    sch_within_2km: int
    mrt_within_500m: int
    mrt_within_1km: int
    malls_within_500m: int
    mall_count: int
    remaining_lease: Optional[float] = None
    flat_age: Optional[int] = None
    is_mature: Optional[int] = None
    hist_price_psm: Optional[float] = None


def request_frame(data: "ValuationRequest") -> pd.DataFrame:
    return pd.DataFrame([data.model_dump()]).rename(columns={
        "storey_midpoint": "storey_mid",
        "flat_models":     "flat_model",
        "sch_within_1km":  "primary_schools_within_1km",
        "sch_within_2km":  "primary_schools_within_2km",
        "mall_count":      "malls_within_1km",
    })


# --- 2. PREDICT ENDPOINT ---
@app.post("/api/predict")
async def predict_valuation(data: ValuationRequest):
    try:
        df = request_frame(data)

        # Price = (flat's premium vs market, from the model) x recent market S$/sqm
        #         x floor area x growth from the end of the data to the requested month
        final_price = float(price_model.predict(df)[0])
        time_factor = price_model.growth_factor(data.year, data.month_num)
        # Ranges from the test errors of flats in the same town and remaining lease band, when there were enough
        lease_yrs = float(remaining_lease_years(data.lease_commence_date, data.year, data.month_num))
        bands = price_model.price_range(final_price, data.town, lease_yrs)
        _, range_basis = price_model.error_ratios(data.town, lease_yrs)

        print(f"  predict: {data.town} {data.flat_type} {data.year}-{data.month_num:02d} "
              f"factor={time_factor:.4f} → S${final_price:,.0f} "
              f"[S${bands['price_low_68']:,.0f}–S${bands['price_high_68']:,.0f}]")

        return {
            "predicted_price":  round(final_price, 0),
            **bands,
            "price_percentiles": price_model.price_percentiles(final_price, data.town, lease_yrs),  # 1st..99th, "check a price"
            "range_basis":      range_basis,
            "mape_pct":         round(mape * 100, 2),
            "raw_base_price":   round(final_price / time_factor, 0),
            "time_factor":      round(time_factor, 4),
            "market_as_of":     price_model.meta["market_lookup"]["serve_month"],
            "data_through":     price_model.meta["trained_through"],
            "annual_growth":    round(price_model.annual_growth, 4),
            "model_r2":         f"{model_r2:.3f}",
            "mae":              f"S${mae:,.0f}",
            "mape":             f"{mape:.1%}",
            "median_ape":       f"{median_ape:.1%}" if median_ape is not None else None,
            "rmse":             f"S${rmse:,.0f}",
            "test_period":      test_period,
            "test_method":      _holdout.get("method", "yearly"),
        }

    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- 3. MULTI-YEAR PROJECTION ---
PROJECTION_YEARS = 5
PROJECTION_STEP_MONTHS = 3


@app.post("/api/projection")
async def project_valuation(data: ValuationRequest):
    """Price of this flat every quarter for the next 5 years under three market scenarios.
    Each point is a full model prediction for that month, so the shrinking lease is included;
    only the market growth differs between scenarios. The request's year/month are ignored."""
    try:
        today = date.today()
        start = int(month_index(today.year, today.month))
        months = list(range(start, start + PROJECTION_YEARS * 12 + 1, PROJECTION_STEP_MONTHS))
        # Each point is averaged over all 12 months of the year the model sees, so the lines show the
        # market scenario and the shorter lease, not the model's month-of-year (seasonal) wiggle.
        rows = pd.concat([request_frame(data)] * (len(months) * 12), ignore_index=True)
        rows["year"] = np.repeat([m // 12 for m in months], 12)
        rows["month_num"] = np.repeat([m % 12 + 1 for m in months], 12)
        rows["season_month"] = np.tile(np.arange(1, 13), len(months))
        base = price_model.predict(rows, 0.0).reshape(len(months), 12).mean(axis=1)  # no market growth
        at = rows.iloc[::12]
        scenarios = [
            {"key": "trend",   "label": "Recent trend",     "annual_growth": round(price_model.annual_growth, 4),
             "basis": "last 6 months of sales"},
            {"key": "flat",    "label": "Flat market",      "annual_growth": 0.0,
             "basis": "no market change"},
            {"key": "longrun", "label": "Long-run average", "annual_growth": SCENARIO_LONG_RUN_GROWTH,
             "basis": "2017–2026"},
        ]
        for s in scenarios:
            g = [price_model.growth_factor(y, m, s["annual_growth"]) for y, m in zip(at["year"], at["month_num"])]
            s["prices"] = [round(float(p * f), 0) for p, f in zip(base, g)]
        # Error band around the trend line: how far actual prices fell from past projections this far ahead
        band = None
        ratios = price_model.horizon_band(np.array(months) - (price_model.as_of_ym - 1))
        if ratios is not None:
            trend = next(s for s in scenarios if s["key"] == "trend")["prices"]
            he = price_model.horizon_errors
            band = {"scenario": "trend", "share": round(he["quantiles"][2] - he["quantiles"][0], 2),
                    "low": [round(float(p * r), 0) for p, r in zip(trend, ratios[0])],
                    "high": [round(float(p * r), 0) for p, r in zip(trend, ratios[1])],
                    "start_points": max(p["cutoffs"] for p in he["points"]), "data": he["data"]}
        return {
            "months": [f"{m // 12}-{m % 12 + 1:02d}" for m in months],
            "band": band,
            "remaining_lease_yrs": [round(float(v), 1) for v in remaining_lease_years(
                at["lease_commence_date"].astype(float), at["year"], at["month_num"])],
            "scenarios": scenarios,
            "data_through": price_model.meta["trained_through"],
        }
    except Exception as e:
        print(f"Projection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
