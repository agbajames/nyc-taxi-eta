from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


PICKUP = "tpep_pickup_datetime"
DROPOFF = "tpep_dropoff_datetime"
PU_ZONE = "PULocationID"
DO_ZONE = "DOLocationID"
REQUIRED_COLUMNS = [PICKUP, DROPOFF, PU_ZONE, DO_ZONE]


@dataclass(frozen=True)
class CleaningReport:
    input_rows: int
    null_required_rows: int
    outside_expected_month_rows: int
    non_positive_duration_rows: int
    implausible_duration_rows: int
    invalid_zone_rows: int
    output_rows: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def read_trips(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=REQUIRED_COLUMNS)
    if max_rows is not None:
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        frame = frame.head(max_rows).copy()
    return frame


def clean_trips(
    frame: pd.DataFrame,
    *,
    min_duration_seconds: int = 60,
    max_duration_seconds: int = 7_200,
    expected_month: str | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    work = frame[REQUIRED_COLUMNS].copy()
    work[PICKUP] = pd.to_datetime(work[PICKUP], errors="coerce")
    work[DROPOFF] = pd.to_datetime(work[DROPOFF], errors="coerce")
    work[PU_ZONE] = pd.to_numeric(work[PU_ZONE], errors="coerce")
    work[DO_ZONE] = pd.to_numeric(work[DO_ZONE], errors="coerce")

    null_mask = work[REQUIRED_COLUMNS].isna().any(axis=1)
    if expected_month is None:
        month_mask = pd.Series(True, index=work.index)
    else:
        try:
            expected_period = pd.Period(expected_month, freq="M")
        except ValueError as exc:
            raise ValueError("expected_month must use YYYY-MM format") from exc
        month_mask = work[PICKUP].dt.to_period("M") == expected_period
    duration = (work[DROPOFF] - work[PICKUP]).dt.total_seconds()
    non_positive_mask = duration <= 0
    implausible_mask = (duration < min_duration_seconds) | (duration > max_duration_seconds)
    valid_zone_mask = work[PU_ZONE].between(1, 263) & work[DO_ZONE].between(1, 263)

    keep = ~null_mask & month_mask & ~non_positive_mask & ~implausible_mask & valid_zone_mask
    cleaned = work.loc[keep].copy()
    cleaned["duration_seconds"] = duration.loc[keep].astype("float64")
    cleaned[PU_ZONE] = cleaned[PU_ZONE].astype("int16")
    cleaned[DO_ZONE] = cleaned[DO_ZONE].astype("int16")
    cleaned = cleaned.sort_values(PICKUP, kind="stable").reset_index(drop=True)

    report = CleaningReport(
        input_rows=len(work),
        null_required_rows=int(null_mask.sum()),
        outside_expected_month_rows=int((~null_mask & ~month_mask).sum()),
        non_positive_duration_rows=int((~null_mask & month_mask & non_positive_mask).sum()),
        implausible_duration_rows=int((~null_mask & month_mask & ~non_positive_mask & implausible_mask).sum()),
        invalid_zone_rows=int((~null_mask & month_mask & ~non_positive_mask & ~implausible_mask & ~valid_zone_mask).sum()),
        output_rows=len(cleaned),
    )
    if cleaned.empty:
        raise ValueError("no rows remain after cleaning")
    return cleaned, report


def chronological_split(
    frame: pd.DataFrame,
    *,
    validation_days: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if validation_days <= 0:
        raise ValueError("validation_days must be positive")
    if PICKUP not in frame or frame.empty:
        raise ValueError("a non-empty frame with pickup timestamps is required")

    final_day = frame[PICKUP].max().normalize()
    cutoff = final_day - pd.Timedelta(validation_days - 1, unit="D")
    train = frame.loc[frame[PICKUP] < cutoff].copy()
    validation = frame.loc[frame[PICKUP] >= cutoff].copy()
    if train.empty or validation.empty:
        raise ValueError("chronological split produced an empty partition")
    return train, validation, cutoff
