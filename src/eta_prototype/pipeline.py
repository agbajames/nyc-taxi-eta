from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
import re

from .baselines import HistoricalMedianETA, global_median_prediction
from .data import PICKUP, chronological_split, clean_trips, read_trips
from .metrics import regression_metrics


def run_baseline_pipeline(
    input_path: str | Path,
    *,
    max_rows: int | None = None,
    validation_days: int = 7,
    min_group_count: int = 20,
    expected_month: str | None = None,
) -> dict:
    if expected_month is None:
        match = re.search(r"yellow_tripdata_(\d{4}-\d{2})\.parquet$", str(input_path))
        expected_month = match.group(1) if match else None
    raw = read_trips(input_path, max_rows=max_rows)
    clean, cleaning = clean_trips(raw, expected_month=expected_month)
    train, validation, cutoff = chronological_split(clean, validation_days=validation_days)
    actual = validation["duration_seconds"].to_numpy()

    global_prediction = global_median_prediction(train, validation)
    model = HistoricalMedianETA(min_group_count=min_group_count).fit(train)
    hierarchical_prediction, source = model.predict(validation)

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "input": {
            "path": str(input_path),
            "max_rows": max_rows,
            "validation_days": validation_days,
            "min_group_count": min_group_count,
            "expected_month": expected_month,
        },
        "cleaning": cleaning.to_dict(),
        "split": {
            "cutoff": cutoff.isoformat(),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "train_start": train[PICKUP].min().isoformat(),
            "train_end": train[PICKUP].max().isoformat(),
            "validation_start": validation[PICKUP].min().isoformat(),
            "validation_end": validation[PICKUP].max().isoformat(),
        },
        "metrics": {
            "global_median": regression_metrics(actual, global_prediction),
            "hierarchical_historical_median": regression_metrics(actual, hierarchical_prediction),
        },
        "hierarchical_fallback_coverage": {
            key: count for key, count in sorted(Counter(source.tolist()).items())
        },
    }
