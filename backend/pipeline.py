import os
import sys
import json
import time
import math
import argparse
import pandas as pd
import numpy as np
import requests
from dotenv import load_dotenv
from pprint import pprint
from datetime import datetime
import pyproj
from datetime import date

import warnings

import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error, mean_squared_error
from typing import Optional

from model_core import (
    MATURE_ESTATES, CAT_COLS, NUM_COLS, FEATURE_COLS, GROWTH_TREND_MONTHS, MODEL_FILE, META_FILE, trend_growth,
    month_index, trailing_market_levels, tf_key, to_model_frame, PriceModel, save_booster, RECENT_TX_FILE,
    lease_band, pick_range,
)

TARGET_COL = "resale_price"
CBD_LAT, CBD_LNG = 1.2841, 103.8516  # Raffles Place MRT

# LightGBM settings. The number of trees is chosen by early stopping.
LGB_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=127, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    max_cat_to_onehot=64, n_jobs=-1, verbose=-1, seed=42,
)
MAX_TREES = 6000
EARLY_STOP_MONTHS = 6   # last N months of each training window are used to pick the tree count
MONTHLY_EVAL_MONTHS = 12  # headline accuracy: retrain before each of the last N months, predict only that month

# Bias = mean log(predicted / actual) in the month-by-month test: + means the model prices too high
# (bad for buyers), - too low (bad for sellers). The retrain refuses a model whose overall bias is
# past BIAS_LIMIT, and warns about any segment with at least MIN_SEGMENT_SALES test sales past SEGMENT_BIAS_LIMIT.
BIAS_LIMIT = 0.015
SEGMENT_BIAS_LIMIT = 0.03
MIN_SEGMENT_SALES = 300

# Price ranges: actual / predicted quantiles from the month-by-month test, for each town x lease band,
# town and lease band with at least RANGE_MIN_SALES test sales (a flat gets the most specific one; see
# model_core.pick_range). The app's 68% and 95% ranges must hold for at least COVERAGE_MIN of sales they
# were not built from (the retrain refuses a model below these); segments below them get a warning when
# they have at least COVERAGE_MIN_SALES such sales.
BAND_QUANTILES = [("p2_5", 0.025), ("p16", 0.16), ("p84", 0.84), ("p97_5", 0.975)]
RANGE_MIN_SALES = 300
COVERAGE_MIN = {"68": 0.58, "95": 0.90}
COVERAGE_MIN_SALES = 150


# A. Parse Complex Remaining Lease strings (e.g., '61 years 04 months')
def parse_remaining_lease(s) -> float:
    try:
        s = str(s)
        years  = int(s.split("years")[0].strip()) if "years" in s else int(s)
        months = int(s.split("years")[1].split("months")[0].strip()) if "months" in s else 0
        return years + months / 12
    except Exception:
        return np.nan


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Target
    df["resale_price"] = pd.to_numeric(df["resale_price"], errors="coerce")

    # Time
    df["month"]     = pd.to_datetime(df["month"])
    df["year"]      = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["ym"]        = month_index(df["year"], df["month_num"])

    # Numerics
    df["floor_area_sqm"]      = pd.to_numeric(df["floor_area_sqm"], errors="coerce")
    df["lease_commence_date"] = pd.to_numeric(df["lease_commence_date"], errors="coerce")
    df["storey_mid"]          = df["storey_range"].apply(lambda x: sum(map(int, str(x).split(" TO "))) / 2)

    # Remaining lease
    if "remaining_lease" in df.columns:
        df["remaining_lease_yrs"] = df["remaining_lease"].apply(parse_remaining_lease)
    else:
        df["remaining_lease_yrs"] = 99 - (df["year"] - df["lease_commence_date"])

    df["town"]      = df["town"].str.upper().str.strip()
    df["flat_type"] = df["flat_type"].str.upper().str.strip()
    df["is_mature"] = df["town"].isin(MATURE_ESTATES).astype(int)

    if "dist_cbd_km" not in df.columns:
        df["dist_cbd_km"] = _haversine_km(df["lat"], df["lon"], CBD_LAT, CBD_LNG)

    # Drop rows missing critical fields
    critical = ["resale_price", "floor_area_sqm", "storey_mid", "remaining_lease_yrs",
                "dist_to_closest_mrt_km", "dist_to_closest_shopping_mall_km", "dist_to_closest_primary_school_km"]
    df = df.dropna(subset=critical)

    df = add_market_features(df)
    print(f"      → {len(df):,} rows after cleaning")
    return df


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Market S$/sqm (mkt_psm) and town x flat_type S$/sqm relative to it (tf_rel),
    both from the previous 3 months only. The serving lookup is built the same way."""
    df = df.copy()
    psm = df["resale_price"] / df["floor_area_sqm"]
    market, town_type = trailing_market_levels(df["ym"], psm, df["town"], df["flat_type"])
    df["mkt_psm"] = df["ym"].map(market)
    keys = [tf_key(t, f) for t, f in zip(df["town"], df["flat_type"])]
    stacked = town_type.stack().rename("tf_psm")          # (ym, key) -> value
    idx = pd.MultiIndex.from_arrays([df["ym"].to_numpy(), keys])
    df["tf_psm"] = stacked.reindex(idx).to_numpy()
    df["tf_rel"] = df["tf_psm"] / df["mkt_psm"]
    # The first month has no history to compare against
    return df.dropna(subset=["mkt_psm"])


def build_market_lookup(df: pd.DataFrame) -> dict:
    """Values the API uses for new predictions: the trailing levels for the month after the data ends."""
    psm = df["resale_price"] / df["floor_area_sqm"]
    market, town_type = trailing_market_levels(df["ym"], psm, df["town"], df["flat_type"])
    serve_ym = int(df["ym"].max()) + 1
    row = town_type.loc[serve_ym].dropna()
    return {
        "serve_ym": serve_ym,
        "serve_month": f"{serve_ym // 12}-{serve_ym % 12 + 1:02d}",
        "window_months": 3,
        "market_psm": float(market.loc[serve_ym]),
        "market_psm_trend_from": float(market.loc[serve_ym - GROWTH_TREND_MONTHS]),
        "annual_growth": round(trend_growth(market, serve_ym), 4),
        "town_type_psm": {k: round(float(v), 2) for k, v in row.items()},
        "display": build_display_psm(df),
    }


LOW_SAMPLE_SALES = 10


def build_display_psm(df: pd.DataFrame, months: int = 3) -> dict:
    """For people, not the model: plain median S$/sqm of every sale in the last `months`
    months of data, with the number of sales, per town x flat type and Singapore-wide."""
    last = int(df["ym"].max())
    w = df[df["ym"] > last - months]
    psm = w["resale_price"] / w["floor_area_sqm"]
    keys = pd.Series([tf_key(t, f) for t, f in zip(w["town"], w["flat_type"])], index=w.index)
    g = psm.groupby(keys)
    fmt = lambda ym: f"{ym // 12}-{ym % 12 + 1:02d}"
    return {
        "from_month": fmt(last - months + 1), "to_month": fmt(last), "low_sample_below": LOW_SAMPLE_SALES,
        "overall": {"median_psm": round(float(psm.median()), 2), "n_sales": int(len(psm))},
        "town_type": {k: {"median_psm": round(float(m), 2), "n_sales": int(n)}
                      for k, m, n in zip(g.median().index, g.median().values, g.size().values)},
    }


def _categories(df: pd.DataFrame) -> dict:
    return {c: sorted(df[c].astype(str).str.strip().unique().tolist()) for c in CAT_COLS}


def _target(d: pd.DataFrame) -> np.ndarray:
    return np.log(d[TARGET_COL] / (d["mkt_psm"] * d["floor_area_sqm"])).to_numpy()


def _to_price(pred_log_rel: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    return np.exp(pred_log_rel) * d["mkt_psm"].to_numpy() * d["floor_area_sqm"].to_numpy()


def _fit(tr: pd.DataFrame, categories: dict, n_trees: Optional[int] = None):
    """Fit on tr. If n_trees is None, pick it by early stopping on the window's last months, then refit on all of tr."""
    if n_trees is None:
        cut = tr["ym"].max() - EARLY_STOP_MONTHS
        a, b = tr[tr["ym"] <= cut], tr[tr["ym"] > cut]
        dtr = lgb.Dataset(to_model_frame(a, categories), _target(a))
        dva = lgb.Dataset(to_model_frame(b, categories), _target(b), reference=dtr)
        probe = lgb.train(LGB_PARAMS, dtr, MAX_TREES, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
        n_trees = probe.best_iteration
    booster = lgb.train(LGB_PARAMS, lgb.Dataset(to_model_frame(tr, categories), _target(tr)), n_trees)
    return booster, n_trees


def _metrics(y, p) -> dict:
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mape": float(mean_absolute_percentage_error(y, p)), "r2": float(r2_score(y, p)),
            "median_ape": float(np.median(np.abs(np.asarray(p) - np.asarray(y)) / np.asarray(y)))}


def train_models(df: pd.DataFrame, eval_years: int = 2):
    """Walk-forward evaluation on the last `eval_years` calendar years, then a final
    model trained on all data (that is the one deployed)."""
    df = df.sort_values("ym").reset_index(drop=True)
    categories = _categories(df)
    years = sorted(df["year"].unique())
    if len(years) < eval_years + 1:
        raise ValueError(f"Need at least {eval_years + 1} years of data, got {len(years)}")

    print("[4/7] Walk-forward evaluation (target = log price relative to the 3-month market level):")
    folds, last = [], None
    for test_year in years[-eval_years:]:
        tr, te = df[df["year"] < test_year], df[df["year"] == test_year]
        t0 = time.time()
        booster, n_trees = _fit(tr, categories)
        preds = _to_price(booster.predict(to_model_frame(te, categories)), te)
        m = _metrics(te[TARGET_COL], preds)
        m.update(test_year=int(test_year), test_rows=int(len(te)), trees=int(n_trees))
        folds.append(m)
        print(f"      train ..{test_year - 1} -> test {test_year} ({len(te):,} rows, {n_trees} trees, "
              f"{time.time() - t0:.0f}s): MAE S${m['mae']:,.0f}  MAPE {m['mape']:.2%}  "
              f"median APE {m['median_ape']:.2%}  R2 {m['r2']:.4f}")
        last = (te, preds, n_trees)

    n_trees = last[2]
    monthly, y_all, p_all, tested = monthly_evaluation(df, categories, folds)

    # Price ranges from the month-by-month test (the same setup as the deployed model): actual / predicted,
    # overall and by town / lease band
    ranges = range_table(tested)
    quantiles, percentiles = ranges["overall"]["q"], ranges["overall"]["pct"]

    print(f"      Training final model on all data ({years[0]}–{years[-1]}, {n_trees} trees) ...")
    final, _ = _fit(df, categories, n_trees)

    return {"booster": final, "categories": categories, "folds": folds,
            "holdout": monthly, "error_ratio_quantiles": quantiles, "error_ratio_percentiles": percentiles,
            "error_ratios_by": ranges}


def monthly_evaluation(df: pd.DataFrame, categories: dict, folds: list):
    """Test the model the way it is deployed: before each of the last MONTHLY_EVAL_MONTHS months,
    train on every earlier sale and predict only that month.

    The tree count is reused from the latest yearly fold whose training (and early-stopping) data
    ends before the first test month, so no test month influences it; that also halves the run time.
    """
    last_ym = int(df["ym"].max())
    first_ym = last_ym - MONTHLY_EVAL_MONTHS + 1
    clean = [f for f in folds if f["test_year"] * 12 <= first_ym]   # fold trained on years < test_year
    n_trees = clean[-1]["trees"] if clean else None                 # None: early stopping per month
    fmt = lambda ym: f"{ym // 12}-{ym % 12 + 1:02d}"
    print(f"      Month-by-month test {fmt(first_ym)}..{fmt(last_ym)} (retrain before each month, "
          f"{n_trees or 'early-stopped'} trees):")
    per_month, ys, ps, tested = [], [], [], []
    for ym in range(first_ym, last_ym + 1):
        tr, te = df[df["ym"] < ym], df[df["ym"] == ym]
        if te.empty:
            continue
        t0 = time.time()
        booster, _ = _fit(tr, categories, n_trees)
        p = _to_price(booster.predict(to_model_frame(te, categories)), te)
        y = te[TARGET_COL].to_numpy()
        ape = np.abs(p - y) / y
        per_month.append({"month": fmt(ym), "test_rows": int(len(te)), "mape": float(ape.mean()),
                          "median_ape": float(np.median(ape)), "bias": float(np.log(p / y).mean())})
        ys.append(y); ps.append(p); tested.append(te[["ym", "town", "flat_type", "remaining_lease_yrs"]])
        print(f"        {fmt(ym)}: {len(te):5,} sales  MAPE {ape.mean():.2%}  median {np.median(ape):.2%}  "
              f"bias {per_month[-1]['bias']:+.2%}  ({time.time() - t0:.0f}s)")
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    m = _metrics(y_all, p_all)
    m.update(method="monthly_refit", from_month=per_month[0]["month"], to_month=per_month[-1]["month"],
             test_rows=int(len(y_all)), trees=n_trees, months=per_month)
    d = _segment_frame(pd.concat(tested, ignore_index=True), y_all, p_all)
    m.update(bias_report(d))
    m.update(coverage_report(d))
    oot = m["coverage"]["later_months"]
    print(f"      Month-by-month overall: MAE S${m['mae']:,.0f}  MAPE {m['mape']:.2%}  "
          f"median APE {m['median_ape']:.2%}  R2 {m['r2']:.4f}  bias {m['bias']:+.2%}")
    print(f"      Ranges built from {oot['bands_from']}, tested on {oot['tested_on']}: "
          f"68% range held for {oot['coverage_68']:.1%}, 95% range for {oot['coverage_95']:.1%}")
    for s in m["bias_flagged"]:
        print(f"      ⚠️ {s['segment']} = {s['value']}: bias {s['bias']:+.2%} over {s['n']:,} sales")
    print(f"      (one range for every flat would have held for {oot['single_range_68']:.1%} / {oot['single_range_95']:.1%})")
    for s in m["coverage_flagged"]:
        print(f"      ⚠️ {s['segment']} = {s['value']}: 68% range held for {s['coverage_68']:.1%}, "
              f"95% for {s['coverage_95']:.1%} over {s['n']:,} sales")
    return m, y_all, p_all, d


SEGMENT_COLS = ["flat_type", "town", "lease_band"]


def _segment_frame(seg: pd.DataFrame, y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """One row per test sale: its month, segments, and errors. seg is in the same order as y and p."""
    y, p = np.asarray(y), np.asarray(p)
    return pd.DataFrame({
        "ym": seg["ym"].to_numpy(),
        "flat_type": seg["flat_type"].to_numpy(),
        "town": seg["town"].to_numpy(),
        "lease_band": lease_band(seg["remaining_lease_yrs"].to_numpy()),
        "log_err": np.log(p / y),
        "ape": np.abs(p - y) / y,
        "ratio": y / p,
    })


def band_quantiles(ratio: np.ndarray) -> dict:
    return {name: float(np.quantile(ratio, q)) for name, q in BAND_QUANTILES}


def _ratio_entry(ratio: np.ndarray) -> dict:
    return {"n": int(len(ratio)), "q": band_quantiles(ratio),
            "pct": [float(v) for v in np.quantile(ratio, np.arange(1, 100) / 100)]}


def range_table(d: pd.DataFrame, min_sales: int = RANGE_MIN_SALES) -> dict:
    """Actual / predicted quantiles and percentiles: overall, and for each town x lease band, town and
    lease band with at least min_sales test sales. Read with model_core.pick_range."""
    table = {"overall": _ratio_entry(d["ratio"].to_numpy()), "min_sales": min_sales}
    keyed = {"town_lease": d["town"] + "|" + d["lease_band"], "town": d["town"], "lease_band": d["lease_band"]}
    for level, key in keyed.items():
        table[level] = {str(k): _ratio_entry(g.to_numpy()) for k, g in d["ratio"].groupby(key) if len(g) >= min_sales}
    return table


def _in_ranges(d: pd.DataFrame, table: dict) -> tuple:
    """For each sale in d: is the actual price inside its 68% and its 95% range (as picked from table)?"""
    in68, in95 = np.zeros(len(d), bool), np.zeros(len(d), bool)
    keys = (d["town"] + "|" + d["lease_band"]).to_numpy()
    for k in np.unique(keys):
        rows = keys == k
        town, band = k.split("|")
        q = pick_range(table, town, band)[0]["q"]
        r = d["ratio"].to_numpy()[rows]
        in68[rows] = (r >= q["p16"]) & (r <= q["p84"])
        in95[rows] = (r >= q["p2_5"]) & (r <= q["p97_5"])
    return in68, in95


def bias_report(d: pd.DataFrame) -> dict:
    """Overall bias, bias by flat type / town / remaining lease band, and the segments past SEGMENT_BIAS_LIMIT."""
    by, flagged = {}, []
    for col in SEGMENT_COLS:
        g = d.groupby(col, observed=True).agg(n=("log_err", "size"), bias=("log_err", "mean"), mape=("ape", "mean"))
        g = g[g["n"] >= MIN_SEGMENT_SALES].sort_values("bias")
        by[col] = [{"value": str(v), "n": int(r.n), "bias": float(r.bias), "mape": float(r.mape)}
                   for v, r in g.iterrows()]
        flagged += [{"segment": col, **s} for s in by[col] if abs(s["bias"]) > SEGMENT_BIAS_LIMIT]
    return {"bias": float(d["log_err"].mean()), "bias_by": by, "bias_flagged": flagged,
            "bias_limits": {"overall": BIAS_LIMIT, "segment": SEGMENT_BIAS_LIMIT, "min_segment_sales": MIN_SEGMENT_SALES}}


def coverage_report(d: pd.DataFrame) -> dict:
    """How often the app's 68% / 95% price ranges contain the actual price, on sales they were not built from:
    ranges built (as the retrain builds them, by town and lease band) from the first half of the test months,
    checked on the second half, overall and within each segment. The deployed ranges likewise come from past
    months and are applied to the next. For comparison, also one range for every flat (single_range_*)."""
    months = sorted(d["ym"].unique())
    half = (len(months) + 1) // 2
    early_mask = d["ym"].isin(months[:half])
    early, late = d[early_mask], d[~early_mask].reset_index(drop=True)
    # Half the test months, so half the sales: build ranges with half the minimum
    table = range_table(early, RANGE_MIN_SALES // 2)
    in68, in95 = _in_ranges(late, table)
    single = {"overall": table["overall"]}
    s68, s95 = _in_ranges(late, single)
    fmt = lambda ym: f"{ym // 12}-{ym % 12 + 1:02d}"
    later = {"bands_from": f"{fmt(months[0])}..{fmt(months[half - 1])}",
             "tested_on": f"{fmt(months[half])}..{fmt(months[-1])}", "n": int(len(late)),
             "coverage_68": float(in68.mean()), "coverage_95": float(in95.mean()),
             "single_range_68": float(s68.mean()), "single_range_95": float(s95.mean())}

    by, flagged = {}, []
    for col in SEGMENT_COLS:
        rows = []
        for v, idx in late.groupby(col, observed=True).groups.items():
            if len(idx) >= COVERAGE_MIN_SALES:
                rows.append({"value": str(v), "n": int(len(idx)),
                             "coverage_68": float(in68[idx].mean()), "coverage_95": float(in95[idx].mean()),
                             "single_range_68": float(s68[idx].mean()), "single_range_95": float(s95[idx].mean())})
        by[col] = sorted(rows, key=lambda r: r["coverage_68"])
        flagged += [{"segment": col, **r} for r in by[col]
                    if r["coverage_68"] < COVERAGE_MIN["68"] or r["coverage_95"] < COVERAGE_MIN["95"]]
    return {"coverage": {"later_months": later, "by": by}, "coverage_flagged": flagged,
            "coverage_limits": {"min_68": COVERAGE_MIN["68"], "min_95": COVERAGE_MIN["95"],
                                "min_segment_sales": COVERAGE_MIN_SALES}}


def _round_floats(x, nd: int):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round_floats(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_floats(v, nd) for v in x]
    return x


def save_artefacts(results: dict, df: pd.DataFrame, data_dir: str = "data", out_dir: str = "outputs"):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    booster = results["booster"]
    save_booster(booster, os.path.join(data_dir, MODEL_FILE))

    h = results["holdout"]
    lookup = build_market_lookup(df)
    meta = {
        "target": "log(resale_price / (market_psm_3m * floor_area_sqm))",
        "feature_cols": FEATURE_COLS,
        "categories": results["categories"],
        "trained_through": df["month"].max().strftime("%Y-%m"),
        "base_year": int(df["year"].max()),
        "annual_growth": lookup["annual_growth"],
        "growth_basis": f"market S$/sqm trend over the last {GROWTH_TREND_MONTHS} months, annualised, capped",
        "holdout": h,
        "folds": results["folds"],
        "error_ratio_quantiles": results["error_ratio_quantiles"],
        "error_ratio_percentiles": [round(r, 5) for r in results["error_ratio_percentiles"]],
        "error_ratios_by": _round_floats(results["error_ratios_by"], 5),
        "market_lookup": lookup,
    }
    with open(os.path.join(data_dir, META_FILE), "w") as f:
        json.dump(meta, f, indent=1)

    report = {"LightGBM_relative_to_market": {
        "headline": "month-by-month: retrained before each month, predicting only that month (as deployed)",
        "test_period": f"{h['from_month']}..{h['to_month']}", "test_rows": h["test_rows"],
        "mae_sgd": round(h["mae"], 2), "rmse_sgd": round(h["rmse"], 2),
        "mape": round(h["mape"], 4), "median_ape": round(h["median_ape"], 4), "r2": round(h["r2"], 4),
        "bias": round(h["bias"], 4), "bias_flagged": h["bias_flagged"], "bias_by": h["bias_by"],
        "coverage": h["coverage"], "coverage_flagged": h["coverage_flagged"],
        "months":[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in mo.items()} for mo in h["months"]],
        "yearly_folds": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()} for f in results["folds"]],
    }}
    with open(os.path.join(out_dir, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    gain = booster.feature_importance("gain")
    (pd.DataFrame({"feature": booster.feature_name(), "gain_share": gain / gain.sum()})
       .sort_values("gain_share", ascending=False)
       .to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False))

    # SHAP-style contributions straight from LightGBM (no shap package needed)
    sample = df[df["year"] == df["year"].max()].sample(min(2000, len(df)), random_state=42)
    contrib = booster.predict(to_model_frame(sample, results["categories"]), pred_contrib=True)[:, :-1]
    (pd.DataFrame({"feature": booster.feature_name(), "mean_abs_shap_log": np.abs(contrib).mean(axis=0)})
       .sort_values("mean_abs_shap_log", ascending=False)
       .to_csv(os.path.join(out_dir, "shap_importance.csv"), index=False))

    print(f"      Saved {data_dir}/{MODEL_FILE}, {data_dir}/{META_FILE}, {out_dir}/evaluation_report.json")
    print(f"      Holdout {h['from_month']}..{h['to_month']} (month by month): MAE S${h['mae']:,.0f}  MAPE {h['mape']:.2%}  "
          f"median APE {h['median_ape']:.2%}  R2 {h['r2']:.4f}")


RECENT_TX_MONTHS = 24


def save_recent_transactions(df: pd.DataFrame, data_dir: str = "data", months: int = RECENT_TX_MONTHS):
    """Last `months` months of sales with coordinates, for the API's nearby-transactions map."""
    cutoff = df["month"].max() - pd.DateOffset(months=months - 1)
    cols = ["month", "block", "street_name", "town", "flat_type", "storey_range", "floor_area_sqm",
            "flat_model", "lease_commence_date", "resale_price", "lat", "lon"]
    recent = df.loc[df["month"] >= cutoff, cols].copy()
    recent["month"] = recent["month"].dt.strftime("%Y-%m")
    recent["lat"], recent["lon"] = recent["lat"].round(6), recent["lon"].round(6)
    recent = recent.sort_values("month", ascending=False)
    path = os.path.join(data_dir, RECENT_TX_FILE)
    recent.to_csv(path, index=False, compression="gzip")
    print(f"      Saved {path} ({len(recent):,} sales, {recent['month'].min()} to {recent['month'].max()})")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  FUTURE PRICE FORECAST
# ══════════════════════════════════════════════════════════════════════════════

def forecast_future(df: pd.DataFrame, data_dir: str = "data", out_dir: str = "outputs",
                    years=(2026, 2027, 2028)):
    """Typical flat per town x flat_type, priced in June of each forecast year."""
    model = PriceModel(data_dir)
    recent = df[df["year"] >= df["year"].max() - 1]
    geo_cols = [c for c in NUM_COLS if c not in ("remaining_lease_yrs", "is_mature", "tf_rel", "month_num")]
    agg = {c: (c, "median") for c in geo_cols}
    agg["flat_model"] = ("flat_model", lambda x: x.mode()[0])
    combos = recent.groupby(["town", "flat_type"]).agg(**agg).reset_index()
    combos["lease_commence_date"] = combos["lease_commence_date"].round()

    rows = []
    for fy in years:
        tmp = combos.copy()
        tmp["year"], tmp["month_num"] = fy, 6
        tmp["predicted_price"] = np.round(model.predict(tmp), -3)
        tmp["forecast_year"] = fy
        print(f"      {fy}: median S${tmp['predicted_price'].median():,.0f}")
        rows.append(tmp)
    forecast_df = pd.concat(rows, ignore_index=True)
    forecast_df.to_csv(os.path.join(out_dir, "future_price_forecast.csv"), index=False)
    print(f"      Saved → {out_dir}/future_price_forecast.csv")
    return forecast_df


def run_pipeline(): #Code for dagster
    """
    Dagster implementation: 
    Executes the ingestion, cleaning, and enrichment of the data from data.gov.sg
    Loads results and trains the model using LGBMRegressor.
    """
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))  #Code for dagster
    coords_cache_path = os.path.join(SCRIPT_DIR, "data/coords_cache.json") #Code for dagster
    mrt_cache_path = os.path.join(SCRIPT_DIR, "data/mrt_lrt_cache.json") #Code for dagster
    schools_cache_path = os.path.join(SCRIPT_DIR, "data/primary_schools_cache.json") #Code for dagster
    shopping_malls_cache_path = os.path.join(SCRIPT_DIR, "data/shopping_malls_cache.json") #Code for dagster


    print("🚀 Starting the HDB Resale Data Pipeline...") #Code for dagster

    load_dotenv()

    print("""
    # ===============================================================================================================================
    # STEP 1: Connect to Data.gov.sg Collection Endpoint & Extract Dataset IDs
    # ===============================================================================================================================
    """)

    # 1 Query the HDB resale price API and read the structure
    print("Connecting to Data.gov.sg V2 Collection API...")
    collection_id = 189          
    collection_url = f"https://api-production.data.gov.sg/v2/public/api/collections/{collection_id}/metadata?withDatasetMetadata=true"
            
    response = requests.get(collection_url)
    # print(response.json())

    # 2 store the Json dictionary payload
    meta_res = response.json()
    

    # Extract the data set, note meed to set withDatasetMetadata in the above url
    dataset_list = meta_res['data']['datasetMetadata']

    # 3. Find latest data set, name, ID for download step
    print("\n--- Scanning and Parsing Timeframes ---")
    latest_date = None
    latest_dataset = None

    for ds in dataset_list:

        # 1. Clean the text string by cutting off the timezone suffix (e.g., "2024-04-08T00:00:00+08:00")
        clean_date_str = ds['coverageEnd'].split("+")[0]

        # 2. Parse the string directly into an official Python Datetime Object
        parsed_date = datetime.strptime(clean_date_str, "%Y-%m-%dT%H:%M:%S")

        print(f"📦 ID: {ds['datasetId']} ➔ Coverage Ends: {parsed_date.strftime('%B %d, %Y')}")

        # 3. Chronologically track and isolate the most recent date object
        if latest_date is None or parsed_date > latest_date:
            latest_date = parsed_date
            latest_dataset = ds
        
    latest_id = latest_dataset["datasetId"]
    print("=====================================================================")
    print(f"🎯 Data set name: {latest_dataset['name']}")
    print(f"   Dataset ID: {latest_id}")
    print(f"   Coverage End Date:          {latest_date.strftime('%Y-%m-%d')}")
    print("=====================================================================")   

    print("""
    # ===============================================================================================================================
    # STEP 2: Execute Data.gov.sg Official Download Handshake (Initiate & Poll)
    # ===============================================================================================================================
    """)

    print(f"\nInitiating download for the latest data segment...")
    initiate_url = f"https://api-open.data.gov.sg/v1/public/api/datasets/{latest_id}/initiate-download"
    init_res = requests.get(initiate_url).json()
    poll_url = f"https://api-open.data.gov.sg/v1/public/api/datasets/{latest_id}/poll-download"
    poll_res = requests.get(poll_url).json()
    final_download_url = poll_res["data"]["url"]
    print(f"✅ Download link resolved! Streaming rows from cloud storage...")

    #Pull only the latest time-slice directly into a single dataframe
    df = pd.read_csv(final_download_url)
    print(f"🚀 Loaded {len(df):,} latest active transaction records into memory.")



    print("""
    # ===============================================================================================================================
    # STEP 3: Request OneMap Token
    # ===============================================================================================================================
    """)

    
    def get_current_onemap_token():
        """
        Automated credential authentication wrapper for the OneMap gateway engine.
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
            "email" : email,
            "password" : password
        }

        try:
            response_obj = requests.post(login_url, json=payload)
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

    access_token_1 = get_current_onemap_token()
    headers = {"Authorization": access_token_1} 


    print("""
    # ===============================================================================================================================
    # STEP 4: OneMap Incremental Geocoding Cache Engine
    # ===============================================================================================================================
    """)

  
    df["full_address"] = df["block"] + " " + df["street_name"]
  
    unique_addresses = df["full_address"].unique()

    if os.path.exists(coords_cache_path):
        with open(coords_cache_path, "r") as f:
            cache = json.load(f)
    else:
        cache = {}

    # headers = {"Authorization": token}
    new_geocodes = 0
    if access_token_1:
        print("   Scanning and geocoding missing properties...")
        for i, addr in enumerate(unique_addresses):
            if addr in cache:
                continue
            
            # 🔴 ADD THIS PROGRESS INDICATOR BLOCK DIRECTLY HERE:
            if i % 100 == 0:
                print(f"   Processed {i}/{len(unique_addresses)} addresses... (New geocodes found: {new_geocodes})")

            search_url = f"https://www.onemap.gov.sg/api/common/elastic/search?searchVal={addr}&returnGeom=Y&getAddrDetails=Y&pageNum=1"
            try:
                    res = requests.get(search_url, headers=headers).json()
                    if res.get("results") and len(res["results"]) > 0:
                        result_node = res["results"][0] # Grab the first search result match
                        
                        cache[addr] = {
                            "lat": float(result_node["LATITUDE"]),
                            "lon": float(result_node["LONGITUDE"]),
                            "x": float(result_node["X"]),   # ◄ ADD THIS: SVY21 X coordinate (metres)
                            "y": float(result_node["Y"])    # ◄ ADD THIS: SVY21 Y coordinate (metres)
                        }
                        new_geocodes += 1
            except:
                    # keeps your pipeline running smootjhlly if an address fails
                    continue
                
            if new_geocodes % 50 == 0 and new_geocodes > 0:
                    time.sleep(0.2)

        # with open('scripts/coords_cache.json', "w") as f: # dagster
        with open(coords_cache_path, "w") as f:
            json.dump(cache, f, indent=4)
        print(f"   Cache update complete. Added {new_geocodes} new address mappings.")

    # Map coordinates from cache directly back into the dataframe rows
    df["lat"] = df["full_address"].map(lambda x: cache.get(x, {}).get("lat", np.nan))
    df["lon"] = df["full_address"].map(lambda x: cache.get(x, {}).get("lon", np.nan))
    df["x"] = df["full_address"].map(lambda x: cache.get(x, {}).get("x", np.nan)) # ◄ NEW
    df["y"] = df["full_address"].map(lambda x: cache.get(x, {}).get("y", np.nan)) # ◄ NEW

    # Drop rows that failed to geocode to prevent math errors
    df = df.dropna(subset=["lat", "lon"]).copy()
    df = df.dropna(subset=["x", "y"]).copy()
   

    print("""
    # ===============================================================================================================================
    # STEP 5: Polycentric Matrix Math Engine 
    # ===============================================================================================================================
    """)
    # UPDATED GOVT POLICY ECONOMIC NODES (URA Master Plan Hierarchy)

    # --- REVISED HUBS DICTIONARY (SVY21 METRES) ---
    hubs = {
        "Jurong_Lake_District": (1.3194, 103.7317),
        "Tampines_Regional_Centre": (1.3533, 103.9455),
        "Woodlands_Regional_Centre": (1.4328, 103.7806),
        "Paya_Lebar_Central": (1.3168, 103.8887),
        "One_North_Hub": (1.3015, 103.7854),
        "Punggol_Digital_District": (1.4010, 103.9080),
        "Bishan_Sub_Regional_Centre": (1.3520, 103.8542),
        "Seletar_Aerospace_Park": (1.4116, 103.8724),
        "Changi_Business_Park": (1.3323, 103.9635),
        "International_Business_Park": (1.3181, 103.7371)
    }

    # --- AUTHORITATIVE NON-"SHOPPING" RETAIL NODES (SVY21 METRES) ---
    # --- AUTHORITATIVE NON-"SHOPPING" RETAIL NODES (CORRECTED SVY21 METRES) ---
    FIXED_MALLS = [
        {"mall_name": "Amk Hub", "lat": 1.3725, "lng": 103.8475},
        {"mall_name": "Ion Orchard", "lat": 1.3033, "lng": 103.8322},
        {"mall_name": "Ngee Ann City", "lat": 1.3020, "lng": 103.8333},
        {"mall_name": "Vivocity", "lat": 1.2647, "lng": 103.8201},
        {"mall_name": "Plaza Singapura", "lat": 1.3005, "lng": 103.8466},
        {"mall_name": "Bugis Junction", "lat": 1.3003, "lng": 103.8566},
        {"mall_name": "Nex", "lat": 1.3508, "lng": 103.8755},
        {"mall_name": "Jem", "lat": 1.3197, "lng": 103.7311},
        {"mall_name": "Westgate", "lat": 1.3210, "lng": 103.7302},
        {"mall_name": "Tampines Mall", "lat": 1.3535, "lng": 103.9458}
    ]


    ###############################################
    # Fetch Primary School from OneMap API or cache
    ###############################################
    def fetch_primary_schools_svy21(token):
    # Define a tracking path inside your working repository
        # cache_file = "scripts/primary_schools_cache.json" # dagster
        cache_file = schools_cache_path
        
        # ─── STEP A: CHECK LOCAL STORAGE CACHE WITH 30-DAY TTL ───
        # 30 days in seconds = 30 * 24 * 60 * 60 = 2,592,000 seconds
        EXPIRATION_PERIOD_SECONDS = 2592000

        if os.path.exists(cache_file):
            # Calculate how many seconds ago the file was modified
            file_age_seconds = time.time() - os.path.getmtime(cache_file)

            if file_age_seconds < EXPIRATION_PERIOD_SECONDS:
                print("\n💾 Loading Primary School data from local JSON storage cache...")
                try:
                    with open(cache_file, "r") as f:
                        cached_data = json.load(f)
                    df_sch = pd.DataFrame(cached_data)
                    print(f"✔ Cache hit. Loaded {len(df_sch)} official primary schools instantly.")
                    return df_sch
                except Exception as e:
                    print(f"⚠ Cache corrupted, falling back to network request: {e}")
            
            else:
                days_old = round(file_age_seconds / (24 * 3600), 1)
                print(f"\n⏳ School cache file exists but is outdated ({days_old} days old). Triggering auto-refresh...")

        # ─── STEP B: FALLBACK TO LIVE NETWORK CALLS ───
        print("\n🌐 Cache miss! Downloading Primary School dataset from official OneMap API...")

        schools = []
        current_page = 1
        total_pages = 1
        headers = {"Authorization": token} 
        
        while current_page <= total_pages:
            # Construct the URL with the active page number variable    
            url = f"https://www.onemap.gov.sg/api/common/elastic/search?searchVal=PRIMARY%20SCHOOL&returnGeom=Y&getAddrDetails=Y&pageNum={current_page}"   
        
            try:
                response = requests.get(url, headers=headers)
            
                # Guard check: Ensure the server returned a valid 200 OK code
                if response.status_code != 200:
                    print(f"❌ Server Error on Page {current_page}: Received status code {response.status_code}")
                    break
                
                res = response.json()
                # pprint(res)
        
                # Update total pages dynamically from the API's first metadata response
                if current_page == 1:
                    total_pages = int(res.get("totalNumPages", 1))
                    print(f"Total pages to retrieve: {total_pages}")

                # Extract items from results dictionary array
                items = res.get("results", [])
                for item in items:
                    name = item.get("SEARCHVAL", "").upper()

                    # 2. Establish strict string exclusions for student care, enrichment, and preschools
                    is_student_care = "STUDENT CARE" in name or "ENRICHMENT" in name or "PRESCHOOL" in name

                    # Verify that it is an official Primary School asset
                    if "PRIMARY SCHOOL" in name and not is_student_care:
                        schools.append({
                            "school_name": name.title(),
                            "sch_x": float(item["X"]),
                            "sch_y": float(item["Y"])
                        })

                print(f"Processed Page {current_page}/{total_pages}...")
                current_page += 1
                time.sleep(0.2)  # Short pause to satisfy OneMap rate-limiting rules

            except Exception as e:
                print(f"❌ Connection or JSON parsing failed on page {current_page}: {e}")
                break

        df_sch = pd.DataFrame(schools)
        print(f"✅ Filter complete. Isolated {len(df_sch)} official primary schools.")

        # ─── STEP C: SAVE DOWNLOADED OBJECT TO CACHE ───
        if not df_sch.empty:
            try:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                # Convert dataframe records to a clean dictionary list object for tracking
                with open(cache_file, "w") as f:
                    json.dump(df_sch.to_dict(orient="records"), f, indent=4)
                print(f"💾 Successfully saved schools collection cache to: {cache_file}")
            except Exception as e:
                print(f"⚠ Failed to save local backup file: {e}")
                
        return df_sch

    ###############################################
    # Fetch MRT/LRT from OneMap API or cache
    ###############################################
    def fetch_MRT_LRT_svy21(token):
    # Define a tracking path inside your working repository
        # cache_file = "scripts/mrt_lrt_cache.json" # dagster
        cache_file = mrt_cache_path
        
        # ─── STEP A: CHECK LOCAL STORAGE CACHE WITH 30-DAY TTL ───
        # 30 days in seconds = 30 * 24 * 60 * 60 = 2,592,000 seconds
        EXPIRATION_PERIOD_SECONDS = 2592000

        if os.path.exists(cache_file):
            # Calculate how many seconds ago the file was modifled
            file_age_seconds = time.time() - os.path.getmtime(cache_file)

            if file_age_seconds < EXPIRATION_PERIOD_SECONDS:            
                print("\n💾 Loading MRT/LRT data from local JSON storage cache...")
                try:
                    with open(cache_file, "r") as f:
                        cached_data = json.load(f)
                    df_stations = pd.DataFrame(cached_data)
                    print(f"✔ Cache hit. Loaded {len(df_stations)} MRT/LRT instantly.")
                    return df_stations
                except Exception as e:
                    print(f"⚠ Cache corrupted, falling back to network request: {e}")

            else:
                days_old = round(file_age_seconds / (24*3600),1)
                print(f"\n⏳ Cache file exists but is outdated ({days_old} days old). Triggering auto-refresh...")

        # ─── STEP B: FALLBACK TO LIVE NETWORK CALLS ───
        print("\n🌐 Cache miss! Downloading MRT/LRT dataset from official OneMap API...")

        search_queries = ["MRT STATION", "LRT STATION"]
        stations_dict = {}
        headers = {"Authorization": token} 

        for query in search_queries:
            encoded_query = query.replace(" ", "%20")
            current_page = 1
            total_pages = 1
        
            print(f"🛰 Scanning endpoint layer for: {query}")

            while current_page <= total_pages:
                # Construct the URL with the active page number variable    
                url = f"https://www.onemap.gov.sg/api/common/elastic/search?searchVal={encoded_query}&returnGeom=Y&getAddrDetails=Y&pageNum={current_page}"   
            
                try:
                    response = requests.get(url, headers=headers)
                
                    # Guard check: Ensure the server returned a valid 200 OK code
                    if response.status_code != 200:
                        print(f"❌ Server Error on Page {current_page}: Received status code {response.status_code}")
                        break
                    
                    res = response.json()
                    # pprint(res)
            
                    # Update total pages dynamically from the API's first metadata response
                    if current_page == 1:
                        total_pages = int(res.get("totalNumPages", 1))
                        print(f"Total pages to retrieve: {total_pages}")

                    # Extract items from results dictionary array
                    items = res.get("results", [])
                    for item in items:
                        name = item.get("SEARCHVAL", "").upper()

                        # 2. Establish strict string exclusions for student care, enrichment, and preschools
                        # is_student_care = "STUDENT CARE" in name or "ENRICHMENT" in name or "PRESCHOOL" in name

                        # 🌟 EXCLUSION FLAGS: Identify exits, bus terminals, and depots
                        is_station = "MRT STATION" in name or "LRT STATION" in name
                        is_noise = "EXIT" in name or "BUS INTERCHANGE" in name or "DEPOT" in name
                        # Verify that it is an official Primary School asset
                        if is_station and not is_noise:
                            # Title case the name cleanly (e.g., "Ang Mo Kio Mrt Station")
                            clean_name = name.strip().title()

                            stations_dict[clean_name] = {
                                "station_name": clean_name,
                                "station_x": float(item["X"]),
                                "station_y": float(item["Y"])
                            }

                    print(f"Processed Page {current_page}/{total_pages}...")
                    current_page += 1
                    time.sleep(0.2)  # Short pause to satisfy OneMap rate-limiting rules

                except Exception as e:
                    print(f"❌ Connection or JSON parsing failed on page {current_page}: {e}")
                    break

        df_stations = pd.DataFrame(list(stations_dict.values()))
        print(f"✅ Filter complete. Isolated {len(df_stations)} MRT/LRT stations.")

        # ─── STEP C: SAVE DOWNLOADED OBJECT TO CACHE ───
        if not df_stations.empty:
            try:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                # Convert dataframe records to a clean dictionary list object for tracking
                with open(cache_file, "w") as f:
                    json.dump(df_stations.to_dict(orient="records"), f, indent=4)
                print(f"💾 Successfully saved schools collection cache to: {cache_file}")
            except Exception as e:
                print(f"⚠ Failed to save local backup file: {e}")
                
        return df_stations


    def fetch_shopping_malls_svy21(token):
        """
        Automated Themes API ingestion engine with 30-Day TTL caching layer 
        built exclusively to map Singapore's shopping mall network infrastructure.
        """
        # ─── STEP A: CHECK LOCAL STORAGE CACHE WITH 30-DAY TTL ───
        # 30 days in seconds = 30 * 24 * 60 * 60 = 2,592,000 seconds
        # cache_file = "scripts/shopping_malls_cache.json" # dagster
        cache_file = shopping_malls_cache_path
        EXPIRATION_PERIOD_SECONDS = 2592000 # 30 Days

        if os.path.exists(cache_file):
            file_age_seconds = time.time() - os.path.getmtime(cache_file)
            
            if file_age_seconds < EXPIRATION_PERIOD_SECONDS:            
                print("\n💾 Loading Shopping mall data from local JSON storage cache...")
                try:
                    with open(cache_file, "r") as f:
                        cached_data = json.load(f)
                    df_mall = pd.DataFrame(cached_data)
                    print(f"✔ Cache hit. Loaded {len(df_mall)} shopping mall instantly.")
                    return df_mall
                except Exception as e:
                    print(f"⚠ Cache corrupted, falling back to network request: {e}")

            else:
                days_old = round(file_age_seconds / (24*3600),1)
                print(f"\n⏳ Cache file exists but is outdated ({days_old} days old). Triggering auto-refresh...")

        # ─── STEP B: FALLBACK TO LIVE NETWORK CALLS ───
        print("\n🌐 Cache miss! Requesting full retail layer from OpenStreetMap Overpass API...")
        
        # Initialize coordinate transformer (WGS84 Lat/Lng -> Singapore SVY21)
        transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3414", always_xy=True)
        
        overpass_url = "https://overpass-api.de/api/interpreter"
        
        # ─── FIXED: ADDING HEADERS TO PREVENT 406 BLOCKS ───
        headers = {
            # Overpass requires a descriptive custom User-Agent. Do not use stock python-requests.
            "User-Agent": "SingaporeMallDataFetcher/1.0 (contact: your_email@domain.com)",
            "Accept": "application/json"
        }
        
        overpass_query = """
        [out:json][timeout:30];
        area["ISO3166-1"="SG"]->.searchArea;
        (
        node["shop"="mall"](area.searchArea);
        way["shop"="mall"](area.searchArea);
        rel["shop"="mall"](area.searchArea);
        );
        out center;
        """
        
        shopping_malls = []
        
        try:
            # Pass the newly defined headers alongside your data payload
            response = requests.post(overpass_url, data={'data': overpass_query}, headers=headers, timeout=35)
            
            if response.status_code != 200:
                print(f"❌ Overpass API Error: Received status code {response.status_code}")
                if response.status_code == 406:
                    print("💡 Tip: The server rejected the client identity. Ensure the custom User-Agent header is set correctly.")
                return []
                
            res = response.json()
            elements = res.get('elements', [])
            
            print(f"Total entries fetched from OpenStreetMap: {len(elements)}")
            
            for item in elements:
                tags = item.get('tags', {})
                name = tags.get('name') or tags.get('name:en')
                
                if not name:
                    continue
                    
                if 'center' in item:
                    lat = item['center']['lat']
                    lon = item['center']['lon']
                else:
                    lat = item.get('lat')
                    lon = item.get('lon')
                    
                if lat and lon:
                    try:
                        mall_x, mall_y = transformer.transform(lon, lat)
                        
                        shopping_malls.append({
                            "mall_name": name.title(),
                            "mall_x": round(float(mall_x), 3),
                            "mall_y": round(float(mall_y), 3)
                        })
                    except Exception as conversion_error:
                        print(f"⚠️ Coordinate projection failed for {name}: {conversion_error}")
                        
            # Deduplicate results
            unique_malls = {m['mall_name'].lower(): m for m in shopping_malls}.values()
            shopping_malls = list(unique_malls)
            
            print(f"✅ Successfully compiled and projected {len(shopping_malls)} unique malls to SVY21 format.")
            
        except Exception as e:
            print(f"❌ Connection or parsing failed during Overpass API execution: {e}")
        
        # [Insert this directly inside fetch_shopping_malls_svy21, after Step B's while loop completes]
        df_mall = pd.DataFrame(shopping_malls)
            
        # --- FIXED INJECTION METHOD ---
        print("\nInjecting fixed non-'shopping' destination nodes into baseline framework...")
        df_fixed = pd.DataFrame(FIXED_MALLS)
            
        # Deduplicate to prevent overlapping duplicate values if your keyword script also catches them
        if not df_mall.empty:
            df_mall = pd.concat([df_mall, df_fixed], ignore_index=True)
            df_mall = df_mall.drop_duplicates(subset=["mall_name"]).reset_index(drop=True)
        else:
            df_mall = df_fixed

        print(f"✅ Filter complete. Isolated {len(df_mall)} shopping mall.")

        # ─── STEP C: SAVE DOWNLOADED OBJECT TO CACHE ───
        if not df_mall.empty:
            try:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                # Convert dataframe records to a clean dictionary list object for tracking
                with open(cache_file, "w") as f:
                    json.dump(df_mall.to_dict(orient="records"), f, indent=4)
                print(f"💾 Successfully saved shopping mall collection cache to: {cache_file}")
            except Exception as e:
                print(f"⚠ Failed to save local backup file: {e}")
                
        return df_mall


    # =====================================================================
    # PHASE 1: HUB DISTANCE TRACKING MATRIX
    # =====================================================================
 

    def haversine_km(lat1, lon1, lat2, lon2):
        # Convert to radians explicitly
        phi1, lambda1 = np.radians(lat1), np.radians(lon1)
        phi2, lambda2 = np.radians(lat2), np.radians(lon2)
        
        dphi = phi2 - phi1
        dlambda = lambda2 - lambda1
        
        a = np.sin(dphi/2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda/2)**2
        # c is the angular distance in radians
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        
        # R * c gives the distance
        return 6371 * c

    print("\n📐 Computing distances to URA Master Plan Economic Hubs...")


    # Compute straight-line distances using the flat cartesian coorindates
    for hub_name, (hub_x, hub_y) in hubs.items():
        col_name = f"dist_to_{hub_name.lower()}"
        df[col_name] = df.apply(lambda row: haversine_km(row['lat'], row['lon'], hub_x, hub_y), axis=1)

    # Calculate proximity to the absolute closest economic hub
    dist_cols = [f"dist_to_{hub_name.lower()}" for hub_name in hubs.keys()]
    df["min_distance_to_regional_hub_km"] = df[dist_cols].min(axis=1)
    df["closest_regional_hub_name"] = df[dist_cols].idxmin(axis=1).str.replace("dist_", "")

    print("   ✅ Commercial Hub straight-line matrix calculations complete!")

    # =====================================================================
    # PHASE 2: PRIMARY SCHOOL DISTANCE TRACKING MATRIX
    # =====================================================================
    print("\n📐 Executing straight-line matrix calculations for Primary Schools...")

    df_schools = fetch_primary_schools_svy21(access_token_1)

    if not df_schools.empty:
        # Convert your 231k HDB rows into arrays for vector math
        # 1. Extract inputs into clean, flat NumPy arrays
        hdb_x = df["x"].to_numpy() # Shape: (231770)
        hdb_y = df["y"].to_numpy() 

        # Convert your primary school coordinates into arrays
        sch_x = df_schools["sch_x"].to_numpy()     # Shape: (NumPrimarySchools,)
        sch_y = df_schools["sch_y"].to_numpy()     # Shape: (NumPrimarySchools,)
        sch_names = df_schools["school_name"].to_numpy()

        # 2. Instantiate blank pre-allocated storage structures for speed
        total_rows = len(df)
        schools_1km = np.zeros(total_rows, dtype=int)
        schools_2km = np.zeros(total_rows, dtype=int)
        closest_names = []
        closest_distances = np.zeros(total_rows, dtype=float)

        # 3. Process in chunks of 20,000 rows to completely eliminate OOM crashes
        chunk_size = 20000
        print(f"Processing calculations in blocks of {chunk_size} HDB rows...")

        for i in range(0, total_rows,chunk_size):
            end_idx = min(i + chunk_size, total_rows)

            # Reshape coordinates for broadcasting: Shape (Chunk_Rows, 1)
            chunk_x = hdb_x[i:end_idx][:, np.newaxis]
            chunk_y = hdb_y[i:end_idx][:, np.newaxis]

            # Broadcast subtraction: (Chunk_rows, 1) - (1, 197) -> Shape (Chunk_Rows, 197)
            dx_sch = chunk_x - sch_x
            dy_sch = chunk_y - sch_y
            dist_matrix_sch = np.sqrt(dx_sch**2 + dy_sch**2)

            schools_1km[i:end_idx] = np.sum(dist_matrix_sch <= 1000.0, axis = 1)
            schools_2km[i:end_idx] = np.sum(dist_matrix_sch <= 2000.0, axis = 1)

            # Pull min index map positions and exact distance values
            min_idx = np.argmin(dist_matrix_sch, axis=1)
            closest_names.extend(sch_names[min_idx])
            closest_distances[i:end_idx] = np.min(dist_matrix_sch, axis=1) / 1000.0

    # 4. Save results back into your primary dataframe
        df["primary_schools_within_1km"] = schools_1km
        df["primary_schools_within_2km"] = schools_2km
        df["closest_primary_school_name"] = closest_names
        df["dist_to_closest_primary_school_km"] = closest_distances

        print("Primary School proximity calculations successfully completed! ✅")
        
    else:
        print("⚠ Calculation skipped: Primary School DataFrame is empty.")

       

    # =====================================================================
    # PHASE 3: MAJOR TRANSPORT NODES DISTANCE TRACKING MATRIX (MRT,LRT)
    # =====================================================================
    print("\n📐 Executing straight-line matrix calculations for MRT/LRT...")

    df_train_stations = fetch_MRT_LRT_svy21(access_token_1)
    print(df_train_stations.head(5))

    if not df_train_stations.empty:
        # Separate between MRT and LRT
        is_LRT_mask = df_train_stations['station_name'].str.contains("Lrt|LRT",case=False, na=False)

        df_LRT = df_train_stations[is_LRT_mask].copy()
        df_MRT = df_train_stations[~is_LRT_mask].copy()

        print(f"Isolated: {len(df_MRT)} MRT Stations vs. {len(df_LRT)} LRT Stations.")

        # Convert your 231k HDB rows into arrays for vector math
        # 1. Extract inputs into clean, flat NumPy arrays
        hdb_x = df["x"].to_numpy() # Shape: (231770)
        hdb_y = df["y"].to_numpy() 

        # Extract mrt arrays
        mrt_x = df_MRT["station_x"].to_numpy()    
        mrt_y = df_MRT["station_y"].to_numpy()     
        mrt_names = df_MRT["station_name"].to_numpy()

        # Extract lrt arrays
        lrt_x = df_LRT["station_x"].to_numpy()    
        lrt_y = df_LRT["station_y"].to_numpy()     
        lrt_names = df_LRT["station_name"].to_numpy()

        # 2. Instantiate blank pre-allocated storage structures for speed
        total_rows = len(df)
        mrt_within_500m = np.zeros(total_rows, dtype=int)
        mrt_within_1km = np.zeros(total_rows, dtype=int)
        closest_mrt_names = []
        closest_mrt_distances = np.zeros(total_rows, dtype=float)

        lrt_within_500m = np.zeros(total_rows, dtype=int)
        closest_lrt_names = []
        closest_lrt_distances = np.zeros(total_rows, dtype=float)

        # 3. Process in chunks of 20,000 rows to completely eliminate OOM crashes
        chunk_size = 20000
        print(f"Processing calculations in blocks of {chunk_size} HDB rows...")

        for i in range(0, total_rows,chunk_size):
            end_idx = min(i + chunk_size, total_rows)

            # Reshape coordinates for broadcasting: Shape (Chunk_Rows, 1)
            chunk_x = hdb_x[i:end_idx][:, np.newaxis]
            chunk_y = hdb_y[i:end_idx][:, np.newaxis]

            # ---- COMPUTE MRT METRICS ONLY ----
            
            # Broadcast subtraction: (Chunk_rows, 1) - (1, 197) -> Shape (Chunk_Rows, 197)
            if len(mrt_names) > 0: 
                dx_mrt = chunk_x - mrt_x
                dy_mrt = chunk_y - mrt_y
                dist_mrt = np.sqrt(dx_mrt**2 + dy_mrt**2)

                mrt_within_500m[i:end_idx] = np.sum(dist_mrt <= 500.0, axis = 1)
                mrt_within_1km[i:end_idx] = np.sum(dist_mrt <= 1000.0, axis = 1)

                # Pull min index map positions and exact distance values
                min_mrt_idx = np.argmin(dist_mrt, axis=1)
                closest_mrt_names.extend(mrt_names[min_mrt_idx])
                closest_mrt_distances[i:end_idx] = np.min(dist_mrt, axis=1) / 1000.0

            # ---- COMPUTE LRT METRICS ONLY ----
            if len(lrt_names) > 0: 
                dx_lrt = chunk_x - lrt_x
                dy_lrt = chunk_y - lrt_y
                dist_lrt = np.sqrt(dx_lrt**2 + dy_lrt**2)

                lrt_within_500m[i:end_idx] = np.sum(dist_lrt <= 500.0, axis = 1)
            
                # Pull min index map positions and exact distance values
                min_lrt_idx = np.argmin(dist_lrt, axis=1)
                closest_lrt_names.extend(lrt_names[min_lrt_idx])
                closest_lrt_distances[i:end_idx] = np.min(dist_lrt, axis=1) / 1000.0 

    # 4. Save results back into your primary dataframe
        df["mrt_within_500m"] = mrt_within_500m
        df["mrt_within_1km"] = mrt_within_1km
        # Check if we actually captured any MRT names before binding
        if len(closest_mrt_names) == total_rows:
            df["closest_mrt_name"] = closest_mrt_names
            df["dist_to_closest_mrt_km"] = closest_mrt_distances
        else:
            df["closest_mrt_name"] = "None"
            df["dist_to_closest_mrt_km"] = np.nan
            
        df["lrt_within_500m"] = lrt_within_500m
        
        # Check if we actually captured any LRT names before binding
        if len(closest_lrt_names) == total_rows:
            df["closest_lrt_name"] = closest_lrt_names
            df["dist_to_closest_lrt_km"] = closest_lrt_distances
        else:
            df["closest_lrt_name"] = "None"
            df["dist_to_closest_lrt_km"] = np.nan

        print("MRT and LRT separated proximity calculations successfully completed! 🚇✅")
   
    else:
        print("⚠ Calculation skipped: Could not load the transit station elements.")


    # =====================================================================
    # PHASE 4: COMMERCIAL LIFESTYLE PROXIMITY MATRIX (SHOPPING MALLS ONLY)
    # =====================================================================
    print("\n📐 Executing straight-line matrix calculations for Shopping Malls...")

    df_malls = fetch_shopping_malls_svy21(access_token_1)

    if not df_malls.empty:
        hdb_x = df["x"].to_numpy()
        hdb_y = df["y"].to_numpy()
        total_rows = len(df)
        chunk_size = 20000

        # Extract target array points
        mall_x = df_malls["mall_x"].to_numpy()
        mall_y = df_malls["mall_y"].to_numpy()
        mall_names = df_malls["mall_name"].to_numpy()

        # Pre-allocate feature columns for operational execution speed
        malls_within_500m = np.zeros(total_rows, dtype=int)
        malls_within_1km = np.zeros(total_rows, dtype=int)
        # closest_mall_names = []
        closest_mall_names = np.empty(total_rows, dtype=object) 
        closest_mall_distances = np.zeros(total_rows, dtype=float)

        print(f"Processing shopping mall allocations in blocks of {chunk_size} HDB rows...")
        for i in range(0, total_rows, chunk_size):
            end_idx = min(i + chunk_size, total_rows)
            chunk_x = hdb_x[i:end_idx][:, np.newaxis]
            chunk_y = hdb_y[i:end_idx][:, np.newaxis]
            # chunk_x = hdb_x[i:end_idx].reshape(-1, 1)
            # chunk_y = hdb_y[i:end_idx].reshape(-1, 1)

            # Cartesian broadcasting math (planar metric system calculations)
            # dx_m = chunk_x - mall_x.flatten()
            # dy_m = chunk_y - mall_y.flatten()
            dx_m = chunk_x - mall_x
            dy_m = chunk_y - mall_y
            dist_m = np.sqrt(dx_m**2 + dy_m**2)
            
            # Accumulate density maps based on SVY21 metric bounds (metres)
            malls_within_500m[i:end_idx] = np.sum(dist_m <= 500.0, axis=1)
            malls_within_1km[i:end_idx] = np.sum(dist_m <= 1000.0, axis=1)
            
            # Map nearest asset fields across rows
            min_m_idx = np.argmin(dist_m, axis=1)
            # closest_mall_names.extend((mall_names[min_m_idx]))
            closest_mall_names[i:end_idx] = mall_names[min_m_idx]
            closest_mall_distances[i:end_idx] = np.min(dist_m, axis=1) / 1000.0

        # Bind fields seamlessly back to central tracking database structure
        df["malls_within_500m"] = malls_within_500m
        df["malls_within_1km"] = malls_within_1km
        df["closest_shopping_mall_name"] = closest_mall_names
        df["dist_to_closest_shopping_mall_km"] = closest_mall_distances
        
        print("Shopping Mall matrix calculations completed successfully! 🛍️✅")
        
    else:
        print("⚠ Calculation skipped: Shopping Mall DataFrame could not be compiled.")
    
   
    CBD_LAT, CBD_LNG = 1.2841, 103.8516  # Raffles Place MRT
    
 
    df["dist_cbd_km"] = haversine_km(df["lat"], df["lon"], CBD_LAT, CBD_LNG)

    return df


def drop_incomplete_month(df: pd.DataFrame, today: Optional[date] = None) -> pd.DataFrame:
    """Sales are listed by registration month, and data.gov.sg adds them through the month,
    so the current month is always partial (on the 8th: ~25% of a month's sales). Leave it out."""
    today = today or date.today()
    month = pd.to_datetime(df["month"])
    keep = month < pd.Timestamp(today.year, today.month, 1)
    if (~keep).any():
        print(f"Leaving out {int((~keep).sum()):,} sales from {today:%Y-%m} (month not finished)")
    return df[keep].copy()


def main():
    parser = argparse.ArgumentParser(description="Train the HDB resale price model.")
    parser.add_argument("--from-parquet", metavar="PATH",
                        help="Train from an already-enriched dataset (e.g. notebooks/data/hdb_resale_price.parquet) "
                             "instead of downloading from data.gov.sg and OneMap.")
    parser.add_argument("--save-parquet", metavar="PATH", help="After downloading, save the enriched dataset here.")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir, out_dir = os.path.join(script_dir, "data"), os.path.join(script_dir, "outputs")

    if args.from_parquet:
        df_raw = pd.read_parquet(args.from_parquet)
        print(f"Loaded {len(df_raw):,} enriched rows from {args.from_parquet}")
    else:
        df_raw = run_pipeline()
        if args.save_parquet:
            df_raw.to_parquet(args.save_parquet, index=False)

    df_raw = drop_incomplete_month(df_raw)
    df = engineer_features(df_raw)
    results = train_models(df)
    save_artefacts(results, df, data_dir, out_dir)
    save_recent_transactions(df, data_dir)
    forecast_future(df, data_dir, out_dir)

    # Sample prediction through the same code path the API uses
    model = PriceModel(data_dir)
    sample = df[(df["town"] == "QUEENSTOWN") & (df["flat_type"] == "4 ROOM")].iloc[[-1]].copy()
    sample["year"], sample["month_num"] = 2027, 6
    print(f"      → Sample QUEENSTOWN 4 ROOM, 2027-06: S${model.predict(sample)[0]:,.0f}")
    print("\n✓ Pipeline completed.")


if __name__ == "__main__":
    main()
