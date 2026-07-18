import pandas as pd
import pytest

from eta_prototype.model import FEATURE_COLUMNS, prepare_features


def test_prepare_features_uses_request_time_and_route_inputs():
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2026-01-05 09:30"]),
            "PULocationID": [10],
            "DOLocationID": [20],
        }
    )
    routes = pd.DataFrame(
        {
            "PULocationID": [10],
            "DOLocationID": [20],
            "haversine_distance_m": [1000.0],
            "road_distance_m": [1400.0],
            "free_flow_time_s": [180.0],
            "detour_ratio": [1.4],
            "connector_distance_m": [25.0],
            "low_route_quality": [False],
        }
    )
    features = prepare_features(trips, routes)
    assert features.columns.tolist() == FEATURE_COLUMNS
    assert features.loc[0, "hour"] == 9
    assert features.loc[0, "day_of_week"] == 0
    assert features.loc[0, "road_distance_m"] == 1400.0


def test_prepare_features_rejects_missing_routes():
    trips = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2026-01-05 09:30"]),
            "PULocationID": [10],
            "DOLocationID": [20],
        }
    )
    routes = pd.DataFrame(columns=[
        "PULocationID", "DOLocationID", "haversine_distance_m", "road_distance_m",
        "free_flow_time_s", "detour_ratio", "connector_distance_m", "low_route_quality",
    ])
    with pytest.raises(ValueError, match="missing for one or more trips"):
        prepare_features(trips, routes)
