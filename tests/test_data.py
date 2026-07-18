import pandas as pd
import pytest

from eta_prototype.data import chronological_split, clean_trips


def test_clean_trips_reports_attrition():
    frame = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime([
                "2026-01-01 10:00", "2026-01-01 10:00", "2026-01-01 10:00", "2026-01-01 10:00"
            ]),
            "tpep_dropoff_datetime": pd.to_datetime([
                "2026-01-01 10:10", "2026-01-01 09:59", "2026-01-01 13:00", "2026-01-01 10:10"
            ]),
            "PULocationID": [1, 1, 1, 264],
            "DOLocationID": [2, 2, 2, 2],
        }
    )
    cleaned, report = clean_trips(frame)
    assert cleaned["duration_seconds"].tolist() == [600.0]
    assert report.output_rows == 1
    assert report.non_positive_duration_rows == 1
    assert report.implausible_duration_rows == 1
    assert report.invalid_zone_rows == 1


def test_clean_trips_enforces_expected_pickup_month():
    frame = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2026-01-31 23:55", "2026-02-01 00:05"]),
            "tpep_dropoff_datetime": pd.to_datetime(["2026-02-01 00:05", "2026-02-01 00:15"]),
            "PULocationID": [1, 1],
            "DOLocationID": [2, 2],
        }
    )
    cleaned, report = clean_trips(frame, expected_month="2026-01")
    assert len(cleaned) == 1
    assert report.outside_expected_month_rows == 1


def test_chronological_split_holds_out_final_days():
    frame = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range("2026-01-01", periods=10, freq="D"),
            "duration_seconds": [600.0] * 10,
        }
    )
    train, validation, cutoff = chronological_split(frame, validation_days=3)
    assert cutoff == pd.Timestamp("2026-01-08")
    assert len(train) == 7
    assert len(validation) == 3


def test_chronological_split_rejects_empty_partition():
    frame = pd.DataFrame(
        {"tpep_pickup_datetime": pd.to_datetime(["2026-01-01"]), "duration_seconds": [600.0]}
    )
    with pytest.raises(ValueError, match="empty partition"):
        chronological_split(frame)
