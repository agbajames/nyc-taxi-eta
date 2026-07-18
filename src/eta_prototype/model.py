from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .baselines import HistoricalMedianETA, global_median_prediction
from .data import DO_ZONE, PICKUP, PU_ZONE, chronological_split, clean_trips, read_trips
from .metrics import regression_metrics


CATEGORICAL_FEATURES = ["pickup_zone", "dropoff_zone"]
FEATURE_COLUMNS = [
    "pickup_zone",
    "dropoff_zone",
    "hour",
    "day_of_week",
    "hour_of_week",
    "hour_sin",
    "hour_cos",
    "week_sin",
    "week_cos",
    "haversine_distance_m",
    "road_distance_m",
    "free_flow_time_s",
    "detour_ratio",
    "connector_distance_m",
    "low_route_quality",
    "same_zone",
]
ROUTE_FEATURES = [
    "haversine_distance_m",
    "road_distance_m",
    "free_flow_time_s",
    "detour_ratio",
    "connector_distance_m",
    "low_route_quality",
]
NO_ROAD_FEATURES = [
    "pickup_zone",
    "dropoff_zone",
    "hour",
    "day_of_week",
    "hour_of_week",
    "hour_sin",
    "hour_cos",
    "week_sin",
    "week_cos",
]


@dataclass(frozen=True)
class LatencyReport:
    batch_rows: int
    batch_median_ms: float
    batch_p95_ms: float
    throughput_rows_per_second: float
    single_row_median_ms: float
    single_row_p95_ms: float


def prepare_features(trips: pd.DataFrame, route_matrix: pd.DataFrame) -> pd.DataFrame:
    required_routes = {PU_ZONE, DO_ZONE, *ROUTE_FEATURES}
    missing = sorted(required_routes - set(route_matrix.columns))
    if missing:
        raise ValueError(f"route matrix is missing columns: {missing}")
    if route_matrix.duplicated([PU_ZONE, DO_ZONE]).any():
        raise ValueError("route matrix must contain one row per origin-destination pair")

    merged = trips[[PICKUP, PU_ZONE, DO_ZONE]].merge(
        route_matrix[[PU_ZONE, DO_ZONE, *ROUTE_FEATURES]],
        on=[PU_ZONE, DO_ZONE],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if merged[ROUTE_FEATURES].isna().any().any():
        raise ValueError("route features are missing for one or more trips")

    pickup = merged[PICKUP]
    hour = pickup.dt.hour.astype("int8")
    day_of_week = pickup.dt.dayofweek.astype("int8")
    hour_of_week = (day_of_week.astype("int16") * 24 + hour.astype("int16")).astype("int16")
    result = pd.DataFrame(index=merged.index)
    category_values = list(range(1, 264))
    result["pickup_zone"] = pd.Categorical(merged[PU_ZONE], categories=category_values)
    result["dropoff_zone"] = pd.Categorical(merged[DO_ZONE], categories=category_values)
    result["hour"] = hour
    result["day_of_week"] = day_of_week
    result["hour_of_week"] = hour_of_week
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    result["week_sin"] = np.sin(2 * np.pi * hour_of_week / 168).astype("float32")
    result["week_cos"] = np.cos(2 * np.pi * hour_of_week / 168).astype("float32")
    for column in ROUTE_FEATURES:
        if column == "low_route_quality":
            result[column] = merged[column].astype("int8")
        else:
            result[column] = merged[column].astype("float32")
    result["same_zone"] = (merged[PU_ZONE] == merged[DO_ZONE]).astype("int8")
    return result[FEATURE_COLUMNS]


def model_parameters(n_estimators: int, n_jobs: int) -> dict:
    return {
        "objective": "regression_l1",
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": -1,
        "min_child_samples": 500,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "max_bin": 127,
        "force_col_wise": True,
        "random_state": 42,
        "n_jobs": n_jobs,
        "verbosity": -1,
    }


def benchmark_latency(model: lgb.LGBMRegressor, features: pd.DataFrame) -> LatencyReport:
    batch = features.head(min(10_000, len(features)))
    single = features.iloc[[0]]
    booster = model.booster_
    booster.predict(batch, num_threads=1)
    booster.predict(single, num_threads=1)

    batch_times = []
    for _ in range(12):
        started = time.perf_counter()
        booster.predict(batch, num_threads=1)
        batch_times.append((time.perf_counter() - started) * 1_000)
    single_times = []
    for _ in range(200):
        started = time.perf_counter()
        booster.predict(single, num_threads=1)
        single_times.append((time.perf_counter() - started) * 1_000)

    batch_median = float(np.median(batch_times))
    return LatencyReport(
        batch_rows=len(batch),
        batch_median_ms=batch_median,
        batch_p95_ms=float(np.quantile(batch_times, 0.95)),
        throughput_rows_per_second=float(len(batch) / (batch_median / 1_000)),
        single_row_median_ms=float(np.median(single_times)),
        single_row_p95_ms=float(np.quantile(single_times, 0.95)),
    )


def metric_slice(actual: np.ndarray, predicted: np.ndarray, labels: pd.Series) -> dict[str, dict]:
    output: dict[str, dict] = {}
    labels = labels.astype("string").fillna("missing")
    for label in sorted(labels.unique()):
        mask = (labels == label).to_numpy()
        if not mask.any():
            continue
        output[str(label)] = {"rows": int(mask.sum()), **regression_metrics(actual[mask], predicted[mask])}
    return output


def error_slices(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    route_matrix: pd.DataFrame,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, dict]:
    od_train_count = train.groupby([PU_ZONE, DO_ZONE], observed=True).size().rename("train_count")
    validation_context = validation[[PICKUP, PU_ZONE, DO_ZONE]].copy()
    validation_context = validation_context.join(od_train_count, on=[PU_ZONE, DO_ZONE])
    validation_context["train_count"] = validation_context["train_count"].fillna(0)
    validation_context["route_familiarity"] = pd.cut(
        validation_context["train_count"],
        bins=[-1, 0, 19, 99, np.inf],
        labels=["unseen", "1-19", "20-99", "100+"],
    )

    route_context = route_matrix[[PU_ZONE, DO_ZONE, "road_distance_m", "low_route_quality", "pickup_borough"]]
    validation_context = validation_context.merge(
        route_context, on=[PU_ZONE, DO_ZONE], how="left", validate="many_to_one", sort=False
    )
    validation_context["distance_band"] = pd.cut(
        validation_context["road_distance_m"],
        bins=[-0.1, 2_000, 5_000, 10_000, 20_000, np.inf],
        labels=["0-2km", "2-5km", "5-10km", "10-20km", "20km+"],
    )
    hour = validation_context[PICKUP].dt.hour
    validation_context["time_band"] = np.where(
        ((hour >= 7) & (hour < 10)) | ((hour >= 16) & (hour < 19)), "commute_peak", "off_peak"
    )
    validation_context["route_quality"] = np.where(
        validation_context["low_route_quality"], "low_proxy_quality", "standard"
    )
    return {
        "route_familiarity": metric_slice(actual, predicted, validation_context["route_familiarity"]),
        "distance_band": metric_slice(actual, predicted, validation_context["distance_band"]),
        "time_band": metric_slice(actual, predicted, validation_context["time_band"]),
        "pickup_borough": metric_slice(actual, predicted, validation_context["pickup_borough"]),
        "route_quality": metric_slice(actual, predicted, validation_context["route_quality"]),
    }


def save_figures(
    output_dir: Path,
    validation: pd.DataFrame,
    actual: np.ndarray,
    model_prediction: np.ndarray,
    metrics: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = ["Global\nmedian", "Historical\nmedian", "GBM without\nroad features", "Geospatial\nLightGBM"]
    metric_keys = ["global_median", "hierarchical_historical_median", "lightgbm_without_road_features", "lightgbm"]
    mae = [metrics[key]["mae_seconds"] / 60 for key in metric_keys]
    p90 = [metrics[key]["p90_absolute_error_seconds"] / 60 for key in metric_keys]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(names))
    width = 0.36
    ax.bar(x - width / 2, mae, width, label="MAE")
    ax.bar(x + width / 2, p90, width, label="P90 absolute error")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("Minutes")
    ax.set_title("Chronological ETA benchmark — final seven days")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "benchmark_metrics.png", dpi=180)
    plt.close(fig)

    hourly = pd.DataFrame(
        {
            "hour": validation[PICKUP].dt.hour.to_numpy(),
            "absolute_error_minutes": np.abs(model_prediction - actual) / 60,
            "signed_error_minutes": (model_prediction - actual) / 60,
        }
    ).groupby("hour").agg(
        mae_minutes=("absolute_error_minutes", "mean"),
        mean_error_minutes=("signed_error_minutes", "mean"),
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(hourly.index, hourly["mae_minutes"], marker="o", label="MAE")
    ax.plot(hourly.index, hourly["mean_error_minutes"], marker="o", label="Bias")
    ax.axhline(0, color="#6B7280", linewidth=0.8)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("Minutes")
    ax.set_title("LightGBM error by pickup hour")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "error_by_hour.png", dpi=180)
    plt.close(fig)


def run_model_pipeline(
    input_path: str | Path,
    route_matrix_path: str | Path,
    output_dir: str | Path,
    *,
    expected_month: str = "2026-01",
    validation_days: int = 7,
    tuning_days: int = 3,
    min_group_count: int = 20,
    n_jobs: int = -1,
) -> dict:
    started = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = read_trips(input_path)
    clean, cleaning = clean_trips(raw, expected_month=expected_month)
    train, validation, cutoff = chronological_split(clean, validation_days=validation_days)
    routes = pd.read_parquet(route_matrix_path)
    if len(routes) != 263 * 263:
        raise ValueError("route matrix must contain all 69,169 taxi-zone pairs")
    features = prepare_features(clean, routes)
    train_mask = clean[PICKUP] < cutoff
    validation_mask = ~train_mask
    train_features = features.loc[train_mask].reset_index(drop=True)
    validation_features = features.loc[validation_mask].reset_index(drop=True)
    y_train = train["duration_seconds"].to_numpy(dtype="float32")
    y_validation = validation["duration_seconds"].to_numpy(dtype="float32")

    tuning_cutoff = cutoff - pd.Timedelta(tuning_days, unit="D")
    core_mask = (train[PICKUP] < tuning_cutoff).to_numpy()
    tune_mask = ~core_mask
    tuning_model = lgb.LGBMRegressor(**model_parameters(n_estimators=1_200, n_jobs=n_jobs))
    tuning_model.fit(
        train_features.loc[core_mask],
        y_train[core_mask],
        eval_X=train_features.loc[tune_mask],
        eval_y=y_train[tune_mask],
        eval_metric="mae",
        categorical_feature=CATEGORICAL_FEATURES,
        callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
    )
    best_iteration = int(tuning_model.best_iteration_ or 1_200)
    del tuning_model
    gc.collect()

    model = lgb.LGBMRegressor(**model_parameters(n_estimators=best_iteration, n_jobs=n_jobs))
    model.fit(train_features, y_train, categorical_feature=CATEGORICAL_FEATURES)
    model_prediction = model.predict(validation_features)
    model.booster_.save_model(output_dir / "lightgbm_eta_model.txt")

    no_road_model = lgb.LGBMRegressor(**model_parameters(n_estimators=best_iteration, n_jobs=n_jobs))
    no_road_model.fit(
        train_features[NO_ROAD_FEATURES],
        y_train,
        categorical_feature=CATEGORICAL_FEATURES,
    )
    no_road_prediction = no_road_model.predict(validation_features[NO_ROAD_FEATURES])
    del no_road_model
    gc.collect()

    global_prediction = global_median_prediction(train, validation)
    historical = HistoricalMedianETA(min_group_count=min_group_count).fit(train)
    historical_prediction, historical_source = historical.predict(validation)
    metrics = {
        "global_median": regression_metrics(y_validation, global_prediction),
        "hierarchical_historical_median": regression_metrics(y_validation, historical_prediction),
        "lightgbm_without_road_features": regression_metrics(y_validation, no_road_prediction),
        "lightgbm": regression_metrics(y_validation, model_prediction),
    }
    importance = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "gain": model.booster_.feature_importance(importance_type="gain"),
            "split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    importance["gain_share"] = importance["gain"] / importance["gain"].sum()
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    slices = error_slices(train, validation, routes, y_validation, model_prediction)
    latency = benchmark_latency(model, validation_features)
    save_figures(output_dir / "figures", validation, y_validation, model_prediction, metrics)

    low_quality_zone_ids = sorted(
        set(routes.loc[routes["pickup_snap_distance_m"] > 500, PU_ZONE].astype(int))
        | set(routes.loc[routes["dropoff_snap_distance_m"] > 500, DO_ZONE].astype(int))
    )
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "runtime_seconds": time.perf_counter() - started,
        "input": {
            "trip_file": str(input_path),
            "route_matrix": str(route_matrix_path),
            "expected_month": expected_month,
            "validation_days": validation_days,
            "tuning_days": tuning_days,
            "min_group_count": min_group_count,
        },
        "cleaning": cleaning.to_dict(),
        "split": {
            "tuning_cutoff": tuning_cutoff.isoformat(),
            "validation_cutoff": cutoff.isoformat(),
            "core_train_rows": int(core_mask.sum()),
            "tuning_rows": int(tune_mask.sum()),
            "full_train_rows": len(train),
            "validation_rows": len(validation),
        },
        "route_matrix": {
            "rows": len(routes),
            "max_snap_distance_m": float(max(routes["pickup_snap_distance_m"].max(), routes["dropoff_snap_distance_m"].max())),
            "low_quality_zone_ids": low_quality_zone_ids,
        },
        "model": {
            "algorithm": "LightGBM gradient-boosted decision trees",
            "objective": "L1 / median regression",
            "best_iteration": best_iteration,
            "parameters": model.get_params(),
            "features": FEATURE_COLUMNS,
            "feature_importance": importance.head(16).to_dict("records"),
        },
        "metrics": metrics,
        "improvement": {
            "mae_vs_global_percent": 100 * (metrics["global_median"]["mae_seconds"] - metrics["lightgbm"]["mae_seconds"]) / metrics["global_median"]["mae_seconds"],
            "mae_vs_historical_percent": 100 * (metrics["hierarchical_historical_median"]["mae_seconds"] - metrics["lightgbm"]["mae_seconds"]) / metrics["hierarchical_historical_median"]["mae_seconds"],
            "p90_vs_historical_percent": 100 * (metrics["hierarchical_historical_median"]["p90_absolute_error_seconds"] - metrics["lightgbm"]["p90_absolute_error_seconds"]) / metrics["hierarchical_historical_median"]["p90_absolute_error_seconds"],
            "mae_from_road_features_percent": 100 * (metrics["lightgbm_without_road_features"]["mae_seconds"] - metrics["lightgbm"]["mae_seconds"]) / metrics["lightgbm_without_road_features"]["mae_seconds"],
        },
        "historical_fallback_coverage": pd.Series(historical_source).value_counts().sort_index().to_dict(),
        "latency_single_thread": asdict(latency),
        "error_slices": slices,
    }
    (output_dir / "gbm_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark a geospatial LightGBM ETA model.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-month", default="2026-01")
    parser.add_argument("--validation-days", type=int, default=7)
    parser.add_argument("--tuning-days", type=int, default=3)
    parser.add_argument("--min-group-count", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    report = run_model_pipeline(
        args.input,
        args.routes,
        args.output_dir,
        expected_month=args.expected_month,
        validation_days=args.validation_days,
        tuning_days=args.tuning_days,
        min_group_count=args.min_group_count,
        n_jobs=args.n_jobs,
    )
    print(json.dumps({"metrics": report["metrics"], "improvement": report["improvement"], "latency": report["latency_single_thread"]}, indent=2))


if __name__ == "__main__":
    main()
