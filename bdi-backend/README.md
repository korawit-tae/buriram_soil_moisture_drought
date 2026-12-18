# Buriram Research API (FastAPI)

FastAPI backend for district-month satellite/climate records, CHIRPS-derived SPI-3 reference labels, Buriram district lookup, and an experimental three-level drought-risk classifier.

## Important interpretation

- Historical SPI-3 and 3-month rainfall are returned as reference data; they are not model inputs because SPI-3 is derived from rainfall and using either to predict that same SPI-3 label would leak the target.
- Model inputs include same-month satellite/climate features (including Sentinel-1 VV/VH, vegetation indices, and temperature) plus cyclic month features. The response separately returns rainfall/SPI-3 reference values when available.
- The model predicts three classes: low (SPI-3 > -1), moderate (-1.5 < SPI-3 <= -1), and high (SPI-3 <= -1.5). The API intentionally groups severe and extreme drought into the high class and does not return separate severe/extreme scores.
- Random Forest and HistGradientBoosting are compared using five-fold district-grouped cross-validation on 2015-2023 training rows only. The better candidate by macro-F1, balanced accuracy, then accuracy is packaged with the CV metrics. The current selected Random Forest has macro-F1 0.711, balanced accuracy 0.688, and accuracy 0.906 (majority-class baseline 0.852; 2,415 out-of-fold training rows across 23 districts). These are not 2024-2026 holdout scores. Model probabilities are **not calibrated** and results are not independently verified agricultural damage; do not use for operational warnings.
- Prediction uses same-month satellite/climate features already stored for the requested month. It is a retrospective reconstruction, not an advance forecast. Months without stored features return 404, and required core features with inadequate coverage are rejected.

## Setup

From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Generate the soil-moisture anomaly benchmark, evaluation metrics, and serving artifacts from the repository root before starting the API:

```powershell
Set-Location ..
python -m research.soil_moisture.benchmark_soil_moisture_anomaly_regression
```

The API uses the `AnomalyExtraTrees` artifact when present and falls back to the nested spatial Extra Trees artifact otherwise. The generated joblib files are local model artifacts and are not tracked by Git.

To reproduce the previous direct-model artifact and run the anomaly benchmark plus leakage, nested spatial-holdout, same-test-set, and residual audit from the repository root:

```powershell
python -m research.soil_moisture.benchmark_soil_moisture_models_spatial --final-only --candidate extra_trees_leaf2
python -m research.soil_moisture.benchmark_soil_moisture_anomaly_regression
python -m research.soil_moisture.audit_soil_moisture_anomaly
python -m research.soil_moisture.run_spatial_generalization_experiments
python -m research.soil_moisture.run_soil_moisture_bias_experiments
python -m research.drought.evaluate_random_forest_temporal_holdout
python -m research.drought.temporal_recall_experiment
```

The audit and follow-up experiments write spatial out-of-fold metrics, feature permutation importance, train-only bias tables, and temporal drought class recall under `09_results\soil_moisture_regression\anomaly_regression\` and `09_results\spi3_drought_classification\random_forest_temporal_holdout\`. Spatial feature validation uses contiguous district blocks because the training table has no SMAP cell IDs.

The default CSV paths point to the existing research project next to `bdi-backend`:

- `..\06_processed\district_month_rice_weighted.csv`
- `..\09_results\spi3_drought_classification\spi3_district_month_labels.csv`

Import/reimport both CSVs into SQLite (the import validates unique district-month keys and replaces both tables in one transaction):

```powershell
python -m scripts.import_data
```

Build and evaluate the experimental three-level risk model. Random Forest and HistGradientBoosting are compared with district-grouped cross-validation using only 2015-2023 training rows; held-out 2024-2026 rows are not used in fitting or selection:

```powershell
python -m scripts.train_risk_model
```

Start the API:

```powershell
uvicorn app.main:app --reload
```

Swagger UI: <http://127.0.0.1:8000/docs>  
Health: <http://127.0.0.1:8000/health>

## Environment variables

- `BDI_DATABASE_PATH`: SQLite file (default `data/bdi.sqlite3`)
- `BDI_DATA_DIR`: default parent directory for the SQLite file
- `BDI_MODEL_PATH`: Joblib classifier artifact path
- `BDI_DISTRICT_GEOJSON`: district GeoJSON path
- `BDI_CORS_ORIGINS`: comma-separated allowed origins (defaults include localhost and 127.0.0.1 on port 3000)
- `BDI_CORS_ORIGIN_REGEX`: optional regular expression for additional allowed origins (defaults to Vercel deployments)

## Endpoints

- `GET /api/v1/historical?district_code=...&from_month=YYYY-MM&to_month=YYYY-MM&limit=100&offset=0` — CHIRPS-derived SPI-3 reference history (1981-2026), with matching satellite/climate features where available.
- `GET /api/v1/districts` — district codes/names available in the imported feature data.
- `GET /api/v1/districts/geojson` — boundary FeatureCollection (requires the configured GeoJSON file).
- `POST /api/v1/predictions` — JSON body `{"district_code":"...","month":"2024-01"}`; requires imported feature data and the trained artifact. The response includes the top risk class, scores for low/moderate/high, model input summary, and separate rainfall/SPI-3 reference values. The returned scores are not calibrated probabilities.
- `GET /api/v1/soil-moisture?district_code=...&from_month=2021-01&to_month=2026-10` — train-only district-month climatology plus experimental Extra Trees anomaly estimates compared with the SMAP surface-moisture reference; dates with inadequate input coverage have a null estimate and an explicit status.
- `GET /api/v1/performance` — validation metrics for anomaly regression, contiguous spatial-block feature experiments, permutation importance, train-only bias correction, residual diagnostics, and Random Forest spatial CV plus 2024–2026 temporal class recall.

The historical response's `data` contains the original district-month feature row. Label fields (`spi3`, `spi3_class`, and `precip_3m_mm`) are returned separately to distinguish observations/reference labels from model predictions. The model never reads those label fields as predictors.

## Validation

```powershell
python -m pytest -q
```

If running from the research root instead, change directory into `bdi-backend` first so the `app` and `scripts` modules resolve consistently.

The Next.js dashboard is in `..\bdi-frontend`; see its README for frontend setup and run instructions.
