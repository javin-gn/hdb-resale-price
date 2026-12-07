---
title: HDB Resale Price API
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# HDB Resale Price API

FastAPI backend for the Singapore HDB resale price predictor. The UI is a separate static site on Vercel.

This folder is deployed to a Hugging Face Docker Space by `.github/workflows/deploy-hf-space.yml`.
Set these in the Space's **Settings → Variables and secrets**:

| Name | Type | Value |
|---|---|---|
| `ONEMAP_EMAIL` | Secret | OneMap account email |
| `ONEMAP_PASSWORD` | Secret | OneMap account password |
| `ALLOWED_ORIGINS` | Variable | Vercel URL(s), comma-separated |
| `ALLOWED_ORIGIN_REGEX` | Variable (optional) | e.g. `^https://hdb-resale-.*\.vercel\.app$` for preview deploys |
