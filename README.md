# 🏠 Singapore HDB Resale Price Predictor

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning project designed to predict the resale prices of Housing & Development Board (HDB) flats in Singapore. By analyzing historical transaction data and integrating geospatial features, this model helps buyers, sellers, and agents estimate fair market valuations.

---

## 📌 Project Overview
Predicting HDB resale prices is a complex regression problem. Property values are heavily influenced not just by the flat's inherent physical attributes (size, age, floor level), but also by macroeconomic trends and proximity to critical amenities like MRT stations, school zones, and commercial centers. 

This project handles the complete lifecycle: **Data Extraction ➔ Feature Engineering ➔ Geospatial Mapping ➔ Model Training ➔ Web App Deployment**.

---

## 📊 Dataset & Features
The baseline transactional data is sourced from [Data.gov.sg](https://data.gov.sg/) (HDB Resale Flat Prices).

### Engineered Features
To significantly improve model accuracy, raw data was augmented with auxiliary location-based data (via **OneMap API**):
* **Lease Decay:** Calculated remaining lease years based on the transaction date and lease commencement year.
* **Storey Elevation:** Converted the `storey_range` string (e.g., "04 TO 06") into a numerical median value (`5`).
* **Proximity to MRT:** Straight-line distance to the nearest MRT station, and stations within 500 m / 1 km.
* **Proximity to CBD:** Distance to Raffles Place.
* **Amenities:** Distance to the nearest shopping mall, primary school and regional hub, plus counts within 500 m–2 km.
* **Market level:** Median S$/sqm over the previous 3 months, for the whole market and for the flat's town and flat type.

### Model
LightGBM predicts a flat's price *relative to the market*:
`log(price / (market S$/sqm over the previous 3 months × floor area))`.
The trees learn the flat's premium or discount; the price level comes from the market index. This avoids asking
a tree model to extrapolate past its last training year.

For months after the data ends, the market index is grown at its own trend over the last 6 months, annualised and
capped at ±10% a year (the app shows the rate used). Backtested from 2019 to 2026, this tracked the market better than a fixed
3% a year at every horizon. On Jul–Dec 2026 sales, predicting with the model trained to June, it cut MAPE from
4.16% to 4.06% and halved the over-prediction (+2.0% → +0.9% by December) as the market flattened.

**Accuracy as the app runs it: about 3.7% MAPE, 2.9% median error.** The app retrains every month, so it was
tested the same way: for each month of 2026, a model trained on all earlier sales predicts only that month.

| 2026 (Jan–Nov), 21,858 sales | MAPE | Median % error | Average bias |
|---|---|---|---|
| Retrained before each month (as deployed) | 3.73% | 2.85% | +0.2% |
| One model trained to Dec 2025, predicting the whole year | 4.04% | 3.06% | +0.4% |

Monthly results stayed between 3.5% and 4.0%, highest in Oct–Nov 2026 as the market dipped. The table above
was run once, locally; 2026 sales at blocks newly geocoded by the pipeline (~2,000) were not in that local dataset.
Every monthly retrain now repeats this test over the latest 12 months (`monthly_evaluation` in `pipeline.py`) and
the app shows those figures. To keep it fast and leak-free, the month-by-month models reuse the tree count from
a yearly test whose training data ends before the 12 months begin.

**Stability across years.** One model per year, trained on all earlier years and tested on that full year:

| Test year | Sales | MAPE | Median % error |
|---|---|---|---|
| 2022 (boom) | 26,720 | 4.05% | 3.23% |
| 2023 | 25,754 | 3.74% | 2.90% |
| 2024 | 27,832 | 3.61% | 2.86% |
| 2025 | 25,084 | 3.79% | 2.98% |
| 2026 (Jan–Nov, levelling off) | 23,901 | 4.07% | 3.07% |

Error is about 4% in years when the market turns and 3.6–3.8% otherwise. 2022–2024 were checked once,
locally; 2025–2026 are from the model trained through November 2026. The monthly retrain re-checks the last two
years as well and writes everything to `backend/outputs/evaluation_report.json` (MAE, RMSE and R² are there too).

MAPE is the mean % error; the median is lower because a minority of unusual sales (renovation, view, motivated
buyers, none of which are in the public data) pull the mean up.

The deployed model is then refit on all data. Price ranges shown in the app are the 16th–84th and
2.5th–97.5th percentiles of actual ÷ predicted in the month-by-month test.

### 5-year outlook
After a valuation the app charts the flat's estimated price every quarter for the next 5 years (`/api/projection`)
under three market scenarios: the recent 6-month trend, a flat market (0%), and the 2017–2026 average (+4.7% a year).
Every point is a full model prediction for that date, so all three lines already include the lease getting shorter;
each point is averaged over the 12 months of the year so the lines do not carry the model's seasonal wiggle.
These are scenarios, not a forecast: no model can know where the market goes over 5 years.

### Recent sales map
After an address search the app pins it on a OneMap basemap and lists recent resale transactions around it
(`/api/nearby`, served from `data/recent_transactions.csv.gz`, the last 24 months of data).
The default is **200 m, same flat type, last 12 months**. Checked against Apr–Jun 2026 sales, that finds a median of
14 comparable sales (at least 3 for 96% of locations), and their median S$/sqm is within 6.4% of the actual price on average.
A wider radius finds more sales but they are less comparable (500 m: 9.1%); 100 m often finds none.

**Retrain:** `cd backend && python pipeline.py` (downloads data and geocodes; needs OneMap credentials), or
`python pipeline.py --from-parquet ../notebooks/data/hdb_resale_price.parquet` to train from the saved enriched dataset.
Both write `data/model.txt.gz`, `data/model_meta.json` and `outputs/`.

**Monthly retrain:** `.github/workflows/monthly-retrain.yml` runs the full pipeline on the 3rd of each month
(and on demand from the Actions tab). The current month is left out because it is still filling up.
It commits the new model only if data.gov.sg has a newer month and the holdout
still passes (MAPE < 6%, R² > 0.95); the push redeploys Render and Vercel. It needs the repository secrets
`ONEMAP_EMAIL` and `ONEMAP_PASSWORD` (Settings → Secrets and variables → Actions) to geocode new blocks.

**Where the model files live:** `model.txt.gz` (~12 MB) and `recent_transactions.csv.gz` (~1 MB) change every
month, so the retrain uploads them to a GitHub Release (`model-<month>-run<n>`) instead of committing them.
`data/model_meta.json`, which stays in git, records the release URL and each file's SHA-256. At startup the API
downloads any file that is missing or doesn't match its checksum (`ensure_artefacts` in `model_core.py`), so each
commit always runs with exactly the model it was released with. A local `python pipeline.py` writes a
`model_meta.json` without a release, and the API then uses the local files as they are.

**Tests:** `.github/workflows/tests.yml` runs on every push and pull request: API tests against the real model
(`backend/tests`, run locally with `cd backend && python -m pytest -q tests`) and a syntax check of the
frontend's JavaScript. The monthly retrain runs the same API tests before it publishes a model.

---

## 🛠️ Tech Stack
* **Data Wrangling:** `pandas`, `numpy`
* **Geospatial Processing:** `geopy`, `requests` (OneMap API integration)
* **Machine Learning:** `LightGBM` (`scikit-learn` for metrics during training)
* **Web Application:** `fastapi`



---

## 📁 Project Structure
```
backend/            FastAPI API → Render
  main.py           API endpoints (/api/predict, /api/projection, /api/search, /api/calculate, /api/config, /api/market-price-psm, /api/nearby)
  feature_generator.py
  model_core.py     Shared feature + prediction logic (used by the API and by training)
  pipeline.py       Data download, geocoding and model training (writes data/ and outputs/)
  data/             model_meta.json (metrics, market lookup, release of the model files), geocoding caches;
                    model.txt.gz and recent_transactions.csv.gz are downloaded from a GitHub Release
  tests/            API tests (pytest)
  requirements.txt  Slim runtime deps
  Dockerfile        Optional container image (Koyeb, Cloud Run, etc.)
frontend/           Static site → Vercel
  index.html
  config.js         Backend URL (API_BASE_URL)
  vercel.json
render.yaml         Render Blueprint for the backend (Singapore region, free plan)
requirements-dev.txt  Full training / notebook dependencies
```

## 🚀 Deployment

### Backend (Render)
1. In Render: **New → Blueprint**, connect this GitHub repo. Render reads `render.yaml`
   (root dir `backend`, Singapore region, free plan).
2. Fill in the environment variables it asks for:
   - `ONEMAP_EMAIL`, `ONEMAP_PASSWORD`: OneMap API credentials
   - `ALLOWED_ORIGINS`: your Vercel URL(s), comma-separated, no trailing slash
   - `ALLOWED_ORIGIN_REGEX` (optional): e.g. `^https://hdb-resale-.*\.vercel\.app$` for preview deploys
3. When the deploy finishes, open `https://<service>.onrender.com/health`. It should return `{"status":"ok"}`.
4. If the service URL is not `https://hdb-resale-price-gs1j.onrender.com`, update `frontend/config.js`.

**Keeping it awake:** free Render services sleep after 15 minutes without traffic (first request then takes ~50s).
The free plan's 750 instance-hours/month covers one service running 24/7, so a free
[cron-job.org](https://cron-job.org) job sends a GET to `/health` every 10 minutes to keep it warm.
(A GitHub Actions cron didn't work for this: GitHub fired a 10-minute schedule only about twice a day.
Uptime monitors that send HEAD requests get a 405 from `/health`, which only accepts GET.)

### Frontend (Vercel)
1. In Vercel: **Add New → Project**, import the repo, set **Root Directory** to `frontend`, Framework Preset **Other** (no build command).
2. Deploy, then add the Vercel URL to `ALLOWED_ORIGINS` on Render.

### Local development
```bash
# backend
cd backend && pip install -r requirements.txt
cp .env.example .env   # fill in OneMap credentials
uvicorn main:app --reload --port 8000

# frontend (in another terminal)
cd frontend && python -m http.server 5500
# open http://localhost:5500 (config.js auto-targets http://localhost:8000)
```
