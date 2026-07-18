# Leakage-safe geospatial ETA prediction for NYC taxis

An end-to-end applied machine-learning project that predicts zone-to-zone journey duration using 3.72 million NYC Yellow Taxi records, a locally constructed OpenStreetMap driving graph and LightGBM.

The project was designed around the kinds of questions that matter in a real-time mobility marketplace: what is known when a journey is requested, whether validation respects time, whether road-network features add measurable value, how the model behaves in the error tail and whether inference is fast enough for an online service.

![Chronological benchmark](reports/model/figures/benchmark_metrics.png)

## Results

The untouched test set contains 786,468 trips from the final seven days of January 2026. Model selection used 22–24 January; the headline holdout was not used for tuning.

| Method | MAE | Median AE | RMSE | P90 AE |
|---|---:|---:|---:|---:|
| Global median | 598 s | 379 s | 937 s | 1,389 s |
| Hierarchical historical median | 409 s | 220 s | 701 s | 982 s |
| LightGBM without road features | 336 s | 194 s | 543 s | 799 s |
| **Geospatial LightGBM** | **328 s** | **191 s** | **525 s** | **782 s** |

The geospatial model achieved:

- **45.2% lower MAE** than the global median;
- **20.0% lower MAE** and **20.4% lower P90 error** than the strongest historical baseline;
- **2.45% lower MAE** than an otherwise identical LightGBM ablation without road-network features;
- **0.38 ms median single-row inference** and approximately **21,400 rows/second** in a single-thread 10,000-row batch benchmark.

Free-flow road time accounted for 59.0% of total gain importance. This is not interpreted causally: it is correlated with road distance and destination identity. The controlled no-road-feature ablation is the stronger evidence that routing features add value.

## System design

```mermaid
flowchart LR
    A["NYC TLC monthly Parquet"] --> C["Schema and quality controls"]
    B["Official taxi-zone geometry"] --> D["263 representative points"]
    E["OpenStreetMap road data"] --> F["Cached local driving graph"]
    D --> G["69,169 origin-destination pairs"]
    F --> G
    G --> H["Road distance, free-flow time, detour and connector features"]
    C --> I["Chronological split"]
    H --> J["Prediction-time feature join"]
    I --> J
    J --> K["LightGBM tuning: 22–24 Jan"]
    K --> L["Refit: 1–24 Jan"]
    L --> M["Untouched test: 25–31 Jan"]
    M --> N["Baselines, ablation, tail slices and latency"]
```

### Prediction contract

The model estimates elapsed journey time at request time, assuming pickup time, pickup taxi zone and destination taxi zone are known. Realised `trip_distance`, drop-off timestamps, fares and payment fields are never used as inputs because they are unavailable when the prediction is made.

Current TLC records expose taxi-zone IDs rather than trip-level coordinates or trajectories. This is therefore honestly described as **zone-to-zone ETA prediction**, not map matching or street-level routing.

## Geospatial pipeline

The official 263-zone shapefile is projected to EPSG:2263 before calculating representative points, then transformed to WGS84 for road-network matching.

A one-time OSMnx build produced a cached graph covering the entire taxi-zone envelope, including Newark Airport:

- 105,135 nodes and 269,598 directed edges before strong-component restriction;
- 104,745 nodes and 269,098 edges in the routing component;
- 69,169 ordered zone pairs;
- locally computed shortest-path distance and static free-flow time;
- explicit access connectors between each zone representative and its snapped road node;
- a quality flag for seven zones whose representative points are more than 500 metres from a driveable node.

No bulk requests are made to a public routing API. The downloaded graph is cached and every origin–destination feature is computed locally. Static speeds are approximations, not live traffic observations.

## Validation design

| Partition | Dates | Rows | Purpose |
|---|---|---:|---|
| Core training | 1–21 Jan 2026 | 2,413,890 | Fit candidate model |
| Tuning | 22–24 Jan 2026 | 412,880 | Select boosting iteration |
| Full refit | 1–24 Jan 2026 | 2,826,770 | Fit final model |
| Final holdout | 25–31 Jan 2026 | 786,468 | One-time headline evaluation |

The hierarchical baseline is fitted only on pre-holdout journeys. Its fallback order is origin–destination–hour of week, origin–destination, pickup zone–hour of week and finally the global median.

## What the error analysis says

The final model still underpredicts by 241 seconds on average. Bias is largest around midday and during commute peaks, signalling missing time-varying conditions rather than a reason to calibrate against the test set.

![Error by pickup hour](reports/model/figures/error_by_hour.png)

Important slices:

- MAE is 306 seconds on origin–destination pairs seen at least 100 times, but 635 seconds on 2,501 unseen-pair trips.
- MAE rises from 230 seconds below 2 km to 644 seconds above 20 km.
- Commute-peak MAE is 374 seconds versus 306 seconds off-peak.
- Manhattan dominates the sample and performs best; Bronx, Queens and Brooklyn errors are materially higher.

These results argue for multi-month rolling backtests, live traffic/weather features and a more granular location representation before any production claim.

## Reproduce the project

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,geo]'
pytest
```

Download the official sources:

```bash
python -m eta_prototype.download \
  --month 2026-01 \
  --output data/raw/yellow_tripdata_2026-01.parquet

python -m eta_prototype.download \
  --taxi-zones \
  --output data/raw/taxi_zones.zip

unzip data/raw/taxi_zones.zip -d data/raw/taxi_zones
```

Build the cached road graph and all-pairs feature matrix. The graph download and shortest-path stage are intentionally one-time operations.

```bash
eta-build-routes \
  --zones data/raw/taxi_zones/taxi_zones/taxi_zones.shp \
  --graph data/derived/nyc_drive.graphml \
  --output data/derived/zone_route_matrix.parquet \
  --build-graph
```

Run the baseline and supervised benchmarks:

```bash
eta-baseline \
  --input data/raw/yellow_tripdata_2026-01.parquet \
  --output reports/baseline_2026-01.json

eta-train-gbm \
  --input data/raw/yellow_tripdata_2026-01.parquet \
  --routes data/derived/zone_route_matrix.parquet \
  --output-dir reports/model
```

The repository includes the derived route matrix, exact JSON reports, feature importance and figures. Raw TLC data, the 158 MB GraphML cache and the fitted 17 MB model are excluded from version control and can be rebuilt with the commands above.

## Repository structure

```text
src/eta_prototype/
  data.py          schema validation, cleaning and chronological split
  geospatial.py    zone representatives, graph build and local route matrix
  baselines.py     global and hierarchical historical baselines
  model.py         LightGBM tuning, ablation, evaluation, slices and latency
  metrics.py       regression metrics in operational units
tests/              deterministic unit tests
data/derived/       reproducible origin-destination route matrix
reports/            exact benchmark outputs and figures
MODEL_CARD.md       intended use, evidence and limitations
DATA_AND_LICENSES.md source provenance and attribution
```

## Limitations

- Taxi zones are coarse and cannot represent street-level pickup, map matching, driver approach time or route choice.
- Static OpenStreetMap speeds are only a free-flow proxy; they do not encode incidents, weather or live congestion.
- One month is insufficient for seasonality, holidays or robust drift conclusions.
- Yellow Taxi operations differ from a pre-booked premium chauffeuring marketplace.
- TLC states that its trip records are provider-submitted and may contain inaccuracies.
- The model has not been evaluated for production safety, fairness or commercial deployment.

See [MODEL_CARD.md](MODEL_CARD.md) for the complete evaluation statement and [DATA_AND_LICENSES.md](DATA_AND_LICENSES.md) for provenance and attribution.

## Sources

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [NYC TLC Yellow Taxi data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)
- [Official taxi-zone shapefile](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)
- [OSMnx documentation](https://osmnx.readthedocs.io/en/stable/)
- [OpenStreetMap copyright and attribution](https://www.openstreetmap.org/copyright)
- [LightGBM documentation](https://lightgbm.readthedocs.io/)
