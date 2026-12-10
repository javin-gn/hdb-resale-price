"""Primary schools for the "schools within 1 km / 2 km" and "closest primary school" features.

The list is MOE's own (data.gov.sg "General information of schools"): every primary school, plus the
schools that run from P1 to secondary. A OneMap search for "PRIMARY SCHOOL" is not enough: it misses
schools whose name lacks those words (Ai Tong School, Rosyth School, CHIJ ..., St. ...) and picks up
student care centres run inside schools ("Afterschool @ ... Primary School"), which count a school twice.

Each school is placed at its postal code, geocoded with OneMap (SVY21 metres). Cached for 30 days.
"""
import json
import os
import re
import time

import pandas as pd
import requests

MOE_SCHOOLS_URL = ("https://data.gov.sg/api/action/datastore_search"
                   "?resource_id=d_688b934f82c1059ed0a6993d2a829089&limit=1000")
PRIMARY_LEVELS = {"PRIMARY", "MIXED LEVEL (P1-S4)"}
ONEMAP_SEARCH = "https://www.onemap.gov.sg/api/common/elastic/search"
CACHE_TTL_SECONDS = 30 * 24 * 3600


def display_name(name: str) -> str:
    """MOE's upper-case name in title case: "ST. HILDA'S PRIMARY SCHOOL" -> "St. Hilda's Primary School"
    (str.title would give "Hilda'S"), keeping CHIJ in capitals."""
    out = re.sub(r"(^|[\s(\-/])([a-z])", lambda m: m.group(1) + m.group(2).upper(), name.lower())
    return re.sub(r"\bChij\b", "CHIJ", out)


def moe_primary_schools() -> list:
    """(name, postal code) for every school with primary levels, from MOE's list on data.gov.sg."""
    for attempt in range(3):
        try:
            r = requests.get(MOE_SCHOOLS_URL, timeout=30)
            r.raise_for_status()
            records = r.json()["result"]["records"]
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)
    return [(rec["school_name"], str(rec["postal_code"]).strip().zfill(6))
            for rec in records if rec["mainlevel_code"] in PRIMARY_LEVELS]


def geocode_postal(postal: str, token: str = None):
    """(x, y) in SVY21 metres for a Singapore postal code, or None if OneMap has no match."""
    headers = {"Authorization": token} if token else {}
    r = requests.get(ONEMAP_SEARCH, params={"searchVal": postal, "returnGeom": "Y", "getAddrDetails": "Y",
                                            "pageNum": 1}, headers=headers, timeout=30)
    r.raise_for_status()
    hits = [h for h in r.json().get("results", []) if h.get("POSTAL") == postal] or r.json().get("results", [])
    if not hits:
        return None
    return float(hits[0]["X"]), float(hits[0]["Y"])


def build_primary_schools(token: str = None) -> pd.DataFrame:
    """Columns school_name (title case), sch_x, sch_y: one row per school."""
    rows, missed = [], []
    for name, postal in moe_primary_schools():
        xy = geocode_postal(postal, token)
        time.sleep(0.2)   # OneMap rate limit
        if xy is None:
            missed.append(f"{name} ({postal})")
            continue
        rows.append({"school_name": display_name(name), "postal_code": postal, "sch_x": xy[0], "sch_y": xy[1]})
    if missed:
        print(f"⚠ No OneMap location for {len(missed)} school(s): {', '.join(missed)}")
    return pd.DataFrame(rows)


def load_primary_schools(cache_file: str, token: str = None) -> pd.DataFrame:
    """The cached school list if it is under 30 days old, else a fresh one from MOE + OneMap (saved to the cache).
    Falls back to an old cache if the refresh fails."""
    fresh = os.path.exists(cache_file) and time.time() - os.path.getmtime(cache_file) < CACHE_TTL_SECONDS
    if fresh:
        with open(cache_file) as f:
            df = pd.DataFrame(json.load(f))
        print(f"✔ Loaded {len(df)} primary schools from {cache_file}")
        return df
    print("\n🌐 Downloading the primary school list from MOE (data.gov.sg) and locating each with OneMap...")
    try:
        df = build_primary_schools(token)
    except Exception as e:
        if os.path.exists(cache_file):
            print(f"⚠ School refresh failed ({e}); using the old cache")
            with open(cache_file) as f:
                return pd.DataFrame(json.load(f))
        raise
    if len(df) >= 100:   # a short list means a partial download: don't overwrite a good cache with it
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        with open(cache_file, "w") as f:
            json.dump(df.to_dict(orient="records"), f, indent=1)
    print(f"✅ {len(df)} primary schools")
    return df
