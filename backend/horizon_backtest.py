"""Horizon backtest: how far off is the app's price for a sale 3 months to 5 years after the data ends?

For each past cutoff (every --step-months), train on sales up to the cutoff only, set up the model as the
API serves it (market level and town x flat type levels as at the month after the cutoff), and predict the
actual sales around 3 months, 1, 2, 3, 4 and 5 years later, as the 5-year projection would have:

  trend    market grown at the recent trend (what the app shows first)
  flat     no market change
  longrun  SCENARIO_LONG_RUN_GROWTH a year (measured over 2017-2026, so it has seen the future: optimistic)
  actual   the actual market level at the time of sale. Not a forecast: it isolates the flat-vs-market part
           (premium, lease getting shorter), so the error left is the model's, not the market's.

It also reports how often the actual price fell between the lowest and highest of the three scenarios,
and the spread of actual / predicted (trend) at each horizon. With --save-band that spread goes to
data/horizon_errors.json, which the API uses to draw the error band around the projection chart's trend line.

Run from backend/ (takes a while: one model per cutoff):
  python horizon_backtest.py --from-parquet ../notebooks/data/hdb_resale_price.parquet --save-band
Writes outputs/horizon_backtest.json and prints a summary per horizon.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import pipeline as P
from model_core import PriceModel, SCENARIO_LONG_RUN_GROWTH, trailing_market_levels

HORIZONS = {"3m": 3, "1y": 12, "2y": 24, "3y": 36, "4y": 48, "5y": 60}
WINDOW = 1           # test sales from (target month - WINDOW) to (target month + WINDOW): 3 months
MIN_TRAIN_MONTHS = 24
SCENARIOS = ["trend", "flat", "longrun", "actual"]
BAND = (0.10, 0.50, 0.90)   # error band on the chart: 8 in 10 past projections landed inside
BAND_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "horizon_errors.json")


def fmt(ym: int) -> str:
    return f"{ym // 12}-{ym % 12 + 1:02d}"


def served_model(booster, categories: dict, train: pd.DataFrame) -> PriceModel:
    """A PriceModel as the API would load it after training on `train`."""
    lookup = P.build_market_lookup(train)
    m = PriceModel.__new__(PriceModel)
    m.meta = {"categories": categories, "market_lookup": lookup}
    m.booster = booster
    m.as_of_ym = int(lookup["serve_ym"])
    m.market_psm = float(lookup["market_psm"])
    m.town_type_psm = lookup["town_type_psm"]
    m.annual_growth = float(lookup["annual_growth"])
    return m


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    ape = np.abs(p - y) / y
    return {"mape": float(ape.mean()), "median_ape": float(np.median(ape)), "bias": float(np.log(p / y).mean())}


def run(df: pd.DataFrame, n_trees: int, step: int):
    """Returns one row of scores per (cutoff, horizon), and per horizon all actual / trend-predicted ratios."""
    df = df.sort_values("ym").reset_index(drop=True)
    categories = P._categories(df)
    first, last = int(df["ym"].min()), int(df["ym"].max())
    # Actual market level as the training data defines it (median S$/sqm over the previous 3 months)
    market, _ = trailing_market_levels(df["ym"], df["resale_price"] / df["floor_area_sqm"], df["town"], df["flat_type"])

    # Cutoffs (last training month) aligned to June and December, with enough history and a 3-month test ahead
    cutoffs = [c for c in range(first + MIN_TRAIN_MONTHS - 1, last - HORIZONS["3m"] - WINDOW + 1)
               if (c % 12 + 1) % step == 0]
    rows, ratios = [], {h: [] for h in HORIZONS}
    for cut in cutoffs:
        targets = {h: cut + months for h, months in HORIZONS.items() if cut + months + WINDOW <= last}
        if not targets:
            continue
        t0 = time.time()
        train = df[df["ym"] <= cut]
        booster, _ = P._fit(train, categories, n_trees)
        model = served_model(booster, categories, train)
        line = []
        for h, target in targets.items():
            te = df[(df["ym"] >= target - WINDOW) & (df["ym"] <= target + WINDOW)]
            y = te[P.TARGET_COL].to_numpy()
            base = model.predict(te, 0.0)                        # no market growth after the cutoff
            growth = {"trend": model.annual_growth, "flat": 0.0, "longrun": SCENARIO_LONG_RUN_GROWTH}
            preds = {s: base * np.array([model.growth_factor(a, b, g) for a, b in zip(te["year"], te["month_num"])])
                     for s, g in growth.items()}
            preds["actual"] = base / model.market_psm * te["ym"].map(market).to_numpy()
            lo = np.minimum.reduce([preds[s] for s in growth]); hi = np.maximum.reduce([preds[s] for s in growth])
            years = (target - cut) / 12
            mkt_growth = (market[target] / model.market_psm) ** (1 / max(years, 1e-9)) - 1 if target in market else None
            row = {"cutoff": fmt(cut), "horizon": h, "test_months": f"{fmt(target - WINDOW)}..{fmt(target + WINDOW)}",
                   "n": int(len(te)), "trend_growth": model.annual_growth,
                   "actual_market_growth": None if mkt_growth is None else float(mkt_growth),
                   "inside_scenarios": float(((y >= lo) & (y <= hi)).mean())}
            for s in SCENARIOS:
                row[s] = scores(y, preds[s])
            rows.append(row)
            ratios[h].append(y / preds["trend"])
            line.append(f"{h} {row['trend']['mape']:.1%}")
        print(f"  cutoff {fmt(cut)} ({len(train):,} sales, growth {model.annual_growth:+.1%}/yr, "
              f"{time.time() - t0:.0f}s): trend MAPE " + ", ".join(line), flush=True)
    return rows, {h: np.concatenate(r) for h, r in ratios.items() if r}


def band_from_ratios(ratios: dict, rows: list) -> list:
    """Per horizon: quantiles of actual / predicted (trend scenario), pooled over every cutoff's test sales."""
    out = []
    for h, r in ratios.items():
        q = np.quantile(r, BAND)
        out.append({"months": HORIZONS[h], "cutoffs": sum(1 for x in rows if x["horizon"] == h), "sales": int(len(r)),
                    "p10": round(float(q[0]), 4), "p50": round(float(q[1]), 4), "p90": round(float(q[2]), 4)})
    return out


def summarise(rows: list) -> dict:
    out = {}
    for h in HORIZONS:
        r = [x for x in rows if x["horizon"] == h]
        if not r:
            continue
        s = {"cutoffs": len(r), "sales": int(sum(x["n"] for x in r)),
             "inside_scenarios": float(np.mean([x["inside_scenarios"] for x in r]))}
        for sc in SCENARIOS:
            mape = [x[sc]["mape"] for x in r]
            bias = [x[sc]["bias"] for x in r]
            s[sc] = {"mape_mean": float(np.mean(mape)), "mape_worst": float(np.max(mape)),
                     "bias_mean": float(np.mean(bias)), "bias_min": float(np.min(bias)), "bias_max": float(np.max(bias))}
        out[h] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-parquet", required=True, help="Enriched dataset, as for pipeline.py --from-parquet")
    ap.add_argument("--trees", type=int, default=3100, help="Trees per model (default: the deployed model's count)")
    ap.add_argument("--step-months", type=int, default=6, choices=[3, 6, 12], help="Months between cutoffs")
    ap.add_argument("--save-band", action="store_true", help=f"Also write the chart's error band to {BAND_FILE}")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "horizon_backtest.json"))
    args = ap.parse_args()

    df = P.engineer_features(P.drop_incomplete_month(pd.read_parquet(args.from_parquet)))
    print(f"Horizon backtest on {fmt(int(df['ym'].min()))}..{fmt(int(df['ym'].max()))}, {args.trees} trees, "
          f"cutoffs every {args.step_months} months")
    rows, ratios = run(df, args.trees, args.step_months)
    summary = summarise(rows)
    band = band_from_ratios(ratios, rows)

    print(f"\n{'horizon':>7} {'cutoffs':>7}  {'MAPE trend':>10} {'flat':>6} {'longrun':>7} {'actual mkt':>10}  "
          f"{'trend bias (min..max)':>22}  {'inside scenarios':>16}")
    for h, s in summary.items():
        print(f"{h:>7} {s['cutoffs']:>7}  {s['trend']['mape_mean']:>10.1%} {s['flat']['mape_mean']:>6.1%} "
              f"{s['longrun']['mape_mean']:>7.1%} {s['actual']['mape_mean']:>10.1%}  "
              f"{s['trend']['bias_mean']:>+7.1%} ({s['trend']['bias_min']:+.1%}..{s['trend']['bias_max']:+.1%})"
              f"  {s['inside_scenarios']:>16.0%}")
    print("\nActual / predicted (trend), 10th..90th percentile: " +
          ", ".join(f"{b['months']}m {b['p10']:.2f}..{b['p90']:.2f}" for b in band))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"data": f"{fmt(int(df['ym'].min()))}..{fmt(int(df['ym'].max()))}", "trees": args.trees,
                   "horizons_months": HORIZONS, "test_window_months": 2 * WINDOW + 1,
                   "summary": summary, "band": band, "runs": rows}, f, indent=1)
    print(f"\nSaved {args.out}")
    if args.save_band:
        data_range = f"{fmt(int(df['ym'].min()))}..{fmt(int(df['ym'].max()))}"
        with open(BAND_FILE, "w") as f:
            json.dump({"made_by": "horizon_backtest.py", "data": data_range, "trees": args.trees,
                       "step_months": args.step_months, "quantiles": list(BAND), "scenario": "trend",
                       "points": band}, f, indent=1)
        print(f"Saved {BAND_FILE}")


if __name__ == "__main__":
    main()
