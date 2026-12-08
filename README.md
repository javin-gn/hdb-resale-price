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
* **Proximity to MRT:** Walking distance (in meters) to the nearest MRT/LRT station.
* **Proximity to CBD:** Distance to Raffles Place.
* **Amenities:** Distances to the nearest shopping mall, primary school, and hawker center.

---

## 🛠️ Tech Stack
* **Data Wrangling:** `pandas`, `numpy`
* **Geospatial Processing:** `geopy`, `requests` (OneMap API integration)
* **Machine Learning:** `scikit-learn`, `LightGBM`
* **Web Application:** `fastapi`



---

## 📁 Project Structure
```
backend/            FastAPI API → Render
  main.py           API endpoints (/api/predict, /api/search, /api/calculate, /api/config, /api/market-price-psm)
  feature_generator.py
  pipeline.py       Model training (writes data/ and outputs/)
  data/             Model pickle + lookup caches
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
The free plan's 750 instance-hours/month covers one service running 24/7, so
`.github/workflows/keep-render-awake.yml` calls `/health` every 10 minutes to keep it warm.
GitHub can run scheduled jobs late and disables them after 60 days without repo activity; if that is a problem,
use a free uptime monitor (e.g. UptimeRobot or cron-job.org) on the same URL instead.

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
