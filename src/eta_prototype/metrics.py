from __future__ import annotations

import math

import numpy as np


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("actual and predicted must be non-empty and have the same shape")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("metrics require finite values")
    error = predicted - actual
    absolute = np.abs(error)
    return {
        "mae_seconds": float(absolute.mean()),
        "median_absolute_error_seconds": float(np.median(absolute)),
        "rmse_seconds": float(math.sqrt(np.mean(np.square(error)))),
        "p90_absolute_error_seconds": float(np.quantile(absolute, 0.90)),
        "mean_error_seconds": float(error.mean()),
    }
