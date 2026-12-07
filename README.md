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
backend/            FastAPI API → Hugging Face Docker Space
  main.py           API endpoints (/api/predict, /api/search, /api/calculate, /api/config, /api/market-price-psm)
  feature_generator.py
  pipeline.py       Model training (writes data/ and outputs/; not deployed)
  data/             Model pickle + lookup caches
  Dockerfile        Space container image
  README.md         Space config header (sdk: docker, app_port: 7860)
  requirements.txt  Slim runtime deps
frontend/           Static site → Vercel
  index.html
  config.js         Backend URL (API_BASE_URL)
  vercel.json
.github/workflows/deploy-hf-space.yml   Pushes backend/ to the Space on every push to main
requirements-dev.txt  Full training / notebook dependencies
```

## 🚀 Deployment

### Backend (Hugging Face Space)
1. Create a Hugging Face **access token** with *write* permission (huggingface.co → Settings → Access Tokens).
2. In the GitHub repo → **Settings → Secrets and variables → Actions**:
   - Secret `HF_TOKEN` = the token
   - Variable `HF_SPACE` = `<hf-username>/hdb-resale-api`
3. Run the **Deploy backend to Hugging Face Space** workflow (Actions tab → Run workflow), or push a change under `backend/`.
   The first run creates the Space (public, Docker SDK).
4. In the Space → **Settings → Variables and secrets**, add:
   - Secrets `ONEMAP_EMAIL`, `ONEMAP_PASSWORD`
   - Variable `ALLOWED_ORIGINS` = your Vercel URL(s), comma-separated
   - Optional variable `ALLOWED_ORIGIN_REGEX`, e.g. `^https://hdb-resale-.*\.vercel\.app$` for preview deploys
5. The API is served at `https://<hf-username>-hdb-resale-api.hf.space`. Open `/health` to check it.

> Free CPU Spaces sleep after ~48h without traffic and wake on the next request.
> Files written at runtime (OneMap caches) are lost when the Space restarts.

### Frontend (Vercel)
1. Put your Space URL in `frontend/config.js`.
2. In Vercel: **Add New → Project**, import the repo, set **Root Directory** to `frontend`, Framework Preset **Other** (no build command).
3. Deploy, then add the resulting URL to `ALLOWED_ORIGINS` in the Space settings.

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
