# Model card: NYC zone-to-zone ETA predictor

## Summary

This model estimates elapsed Yellow Taxi journey time from pickup time, pickup taxi zone and destination taxi zone. It is a portfolio prototype demonstrating leakage-safe temporal validation, locally computed road-network features, strong baselines, gradient boosting, ablation, operational error slices and latency measurement.

It is not a production model and should not be used to quote journey times to passengers or make dispatch, pricing or driver-allocation decisions.

## Model and inputs

- Algorithm: LightGBM gradient-boosted decision trees
- Objective: L1 / conditional median regression
- Trees selected on: 22–24 January 2026
- Final fit: 1–24 January 2026
- Test: 25–31 January 2026
- Inputs: pickup/destination zone IDs, cyclic calendar features, haversine distance, local road distance, static free-flow time, detour ratio, road-access connector distance and route-quality indicators
- Explicitly excluded: realised trip distance, drop-off time, fares, payment type and all post-request outcomes

## Evaluation

The final holdout contains 786,468 journeys.

| Metric | Geospatial LightGBM | Historical median |
|---|---:|---:|
| MAE | 327.6 s | 409.4 s |
| Median absolute error | 191.4 s | 220.0 s |
| RMSE | 524.9 s | 701.3 s |
| P90 absolute error | 781.6 s | 981.5 s |
| Mean error | −240.5 s | −301.0 s |

The model improves MAE by 20.0% and P90 error by 20.4% versus the strongest historical baseline. Removing road-network features worsens MAE from 327.6 to 335.8 seconds, a 2.45% ablation effect.

Single-thread inference benchmarks on the development machine produced 0.38 ms median single-row latency, 0.40 ms P95 single-row latency and approximately 21,400 rows/second for a 10,000-row batch. These figures exclude network transport, feature lookup, validation and service overhead.

## Known failure modes

- Systematic underprediction: mean error is −240.5 seconds on the final week.
- Sparse routes: MAE is 634.6 seconds on unseen origin–destination pairs.
- Long journeys: MAE is 644.3 seconds above 20 km.
- Geographic imbalance: Manhattan accounts for most journeys and has substantially lower error than outer boroughs.
- Static routing: free-flow features do not respond to congestion, incidents, closures or weather.
- Coarse geography: a taxi zone cannot encode exact pickup position, map matching or driver approach time.

## Data quality and representativeness

The pipeline read 3,724,889 January records and retained 3,613,238. It removed or flagged out-of-month timestamps, non-positive and implausible durations, unknown/outside zones and geometry-to-road access anomalies.

TLC records describe Yellow Taxi operations, not Wheely's premium pre-booked marketplace. Results should not be assumed to transfer between those populations.

## Fairness and safety

The model does not use passenger demographics or payment information. However, location is correlated with socioeconomic and demographic characteristics, and error differs across boroughs. A production assessment would require neighbourhood-level service-quality evaluation, accessibility analysis, monitoring of systematic underestimation and explicit controls against downstream pricing or allocation harms.

## Required work before production consideration

1. Multi-month rolling backtests covering seasonality, holidays and severe weather.
2. Exact coordinates or road-edge locations with map matching.
3. Live traffic, incident and weather inputs with freshness guarantees.
4. Prediction intervals or calibrated quantiles rather than a point estimate alone.
5. Online feature definitions, drift monitoring and end-to-end latency measurement.
6. Borough and neighbourhood error targets with operational escalation thresholds.
