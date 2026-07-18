from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import add_request_time_features


@dataclass
class HistoricalMedianETA:
    min_group_count: int = 20

    def fit(self, frame: pd.DataFrame) -> "HistoricalMedianETA":
        if self.min_group_count <= 0:
            raise ValueError("min_group_count must be positive")
        work = add_request_time_features(frame)
        self.global_median_ = float(work["duration_seconds"].median())
        self.tables_ = {}
        for key in ("od_hour_key", "od_key", "pu_hour_key"):
            grouped = work.groupby(key, observed=True)["duration_seconds"].agg(["median", "count"])
            self.tables_[key] = grouped.loc[grouped["count"] >= self.min_group_count, "median"]
        return self

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "tables_"):
            raise RuntimeError("fit must be called before predict")
        work = add_request_time_features(frame)
        prediction = pd.Series(np.nan, index=work.index, dtype="float64")
        source = pd.Series("global", index=work.index, dtype="object")

        for key in ("od_hour_key", "od_key", "pu_hour_key"):
            candidate = work[key].map(self.tables_[key])
            use = prediction.isna() & candidate.notna()
            prediction.loc[use] = candidate.loc[use]
            source.loc[use] = key
        prediction = prediction.fillna(self.global_median_)
        return prediction.to_numpy(), source.to_numpy()


def global_median_prediction(train: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    median = float(train["duration_seconds"].median())
    return np.full(len(validation), median, dtype="float64")
