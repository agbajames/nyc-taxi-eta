import numpy as np

from eta_prototype.metrics import regression_metrics


def test_regression_metrics_are_in_seconds():
    metrics = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert metrics["mae_seconds"] == 15.0
    assert metrics["median_absolute_error_seconds"] == 15.0
    assert metrics["mean_error_seconds"] == -5.0
