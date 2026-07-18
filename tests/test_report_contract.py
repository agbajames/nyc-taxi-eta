import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_published_route_matrix_contract():
    routes = pd.read_parquet(ROOT / "data/derived/zone_route_matrix.parquet")
    assert len(routes) == 263 * 263
    assert not routes.duplicated(["PULocationID", "DOLocationID"]).any()
    non_self = routes["PULocationID"] != routes["DOLocationID"]
    assert (routes.loc[non_self, "road_distance_m"] > 0).all()
    assert (routes.loc[non_self, "free_flow_time_s"] > 0).all()
    assert (routes.loc[non_self, "detour_ratio"] >= 0.99).all()


def test_published_report_matches_headline_claims():
    report = json.loads((ROOT / "reports/model/gbm_report.json").read_text())
    metrics = report["metrics"]
    assert report["split"]["validation_rows"] == 786_468
    assert metrics["lightgbm"]["mae_seconds"] < metrics["hierarchical_historical_median"]["mae_seconds"]
    assert metrics["lightgbm"]["mae_seconds"] < metrics["lightgbm_without_road_features"]["mae_seconds"]
    assert report["improvement"]["mae_vs_historical_percent"] > 19.9
    assert report["latency_single_thread"]["single_row_median_ms"] < 1.0
