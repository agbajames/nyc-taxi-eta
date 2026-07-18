import numpy as np
import pandas as pd

from eta_prototype.baselines import HistoricalMedianETA


def trips(durations, pickup_zone=10, dropoff_zone=20, start="2026-01-05 09:00"):
    count = len(durations)
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range(start, periods=count, freq="7D"),
            "PULocationID": [pickup_zone] * count,
            "DOLocationID": [dropoff_zone] * count,
            "duration_seconds": durations,
        }
    )


def test_hierarchical_baseline_uses_specific_group_then_global():
    train = trips([600.0, 660.0, 720.0])
    validation = pd.concat(
        [
            trips([1.0], start="2026-02-02 09:00"),
            trips([1.0], pickup_zone=99, dropoff_zone=100, start="2026-02-02 09:00"),
        ],
        ignore_index=True,
    )
    prediction, source = HistoricalMedianETA(min_group_count=2).fit(train).predict(validation)
    assert np.allclose(prediction, [660.0, 660.0])
    assert source.tolist() == ["od_hour_key", "global"]
