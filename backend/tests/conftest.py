import os
import sys

import pytest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    import main
    with TestClient(main.app) as c:   # runs startup; OneMap login is skipped without credentials
        yield c


@pytest.fixture(scope="session")
def meta():
    import main
    return main.price_model.meta


# A typical 4-room flat in Queenstown, in the shape the frontend sends
FLAT = {
    "year": 2026, "month_num": 6, "floor_area_sqm": 93, "storey_midpoint": 8, "lease_commence_date": 1990,
    "town": "QUEENSTOWN", "flat_type": "4 ROOM", "flat_models": "Model A",
    "dist_to_closest_mrt_km": 0.5, "dist_to_closest_shopping_mall_km": 0.6,
    "dist_to_closest_primary_school_km": 0.4, "min_distance_to_regional_hub_km": 4.0, "dist_cbd_km": 6.0,
    "sch_within_1km": 2, "sch_within_2km": 6, "mrt_within_500m": 1, "mrt_within_1km": 2,
    "malls_within_500m": 0, "mall_count": 1,
}
