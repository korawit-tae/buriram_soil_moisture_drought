# Buriram Research API (FastAPI)

FastAPI backend for district-month satellite/climate records, CHIRPS-derived SPI-3 reference labels, Buriram district lookup, and an experimental three-level drought-risk classifier.

## Important interpretation

- Historical SPI-3 and 3-month rainfall are returned as reference data; they are not model inputs because SPI-3 is derived from rainfall and using either to predict that same SPI-3 label would leak the target.
- Model inputs include same-month satellite/climate features (including Sentinel-1 VV/VH, vegetation indices, and temperature) plus cyclic month features. The response separately returns rainfall/SPI-3 reference values when available.
- The model predicts three classes: low (SPI-3 > -1), moderate (-1.5 < SPI-3 <= -1), and high (SPI-3 <= -1.5). Severe and extreme are combined because the 2021-2023 training period has no extreme-class samples; separate extreme-risk probabilities are not supported.
- Random Forest and HistGradientBoosting are compared using five-fold district-grouped cross-validation on training years 2021-2023 only. The better candidate by macro-F1, balanced accuracy, then accuracy is packaged with the CV metrics. Model probabilities are **not calibrated** and results are not independently verified agricultural damage; do not use for operational warnings.
- Prediction uses same-month satellite/climate features already stored for the requested month. It is a retrospective reconstruction, not an advance forecast. Months without stored features return 404, and required core features with inadequate coverage are rejected.

## Setup

From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The default CSV paths point to the existing research project next to `bdi-backend`:

- `..\06_processed\district_month_rice_weighted.csv`
- `..\09_results\spi3_drought_classification\spi3_district_month_labels.csv`

Import/reimport both CSVs into SQLite (the import validates unique district-month keys and replaces both tables in one transaction):

```powershell
python -m scripts.import_data
```

Build and evaluate the experimental three-level risk model. Random Forest and HistGradientBoosting are compared with district-grouped cross-validation using only 2021-2023 training rows; held-out 2024-2026 rows are not used in fitting or selection:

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
- `BDI_CORS_ORIGINS`: comma-separated allowed origins (default `http://localhost:3000`)

## Endpoints

- `GET /api/v1/historical?district_code=...&from_month=YYYY-MM&to_month=YYYY-MM&limit=100&offset=0` — CHIRPS-derived SPI-3 reference history (1981-2026), with matching satellite/climate features where available.
- `GET /api/v1/districts` — district codes/names available in the imported feature data.
- `GET /api/v1/districts/geojson` — boundary FeatureCollection (requires the configured GeoJSON file).
- `POST /api/v1/predictions` — JSON body `{"district_code":"...","month":"2024-01"}`; requires imported feature data and the trained artifact. The response includes the top risk class, scores for low/moderate/high, model input summary, and separate rainfall/SPI-3 reference values. The returned scores are not calibrated probabilities.
- `GET /api/v1/soil-moisture?district_code=...&from_month=2021-01&to_month=2026-10` — experimental model estimates compared with the SMAP surface-moisture reference; dates with inadequate input coverage have a null estimate and an explicit status.
- `GET /api/v1/performance` — validation metrics for the drought-risk and soil-moisture models, including grouped out-of-fold confusion matrix.

The historical response's `data` contains the original district-month feature row. Label fields (`spi3`, `spi3_class`, and `precip_3m_mm`) are returned separately to distinguish observations/reference labels from model predictions. The model never reads those label fields as predictors.

## Validation

```powershell
python -m pytest -q
```

If running from the research root instead, change directory into `bdi-backend` first so the `app` and `scripts` modules resolve consistently.

The Next.js dashboard is in `..\bdi-frontend`; see its README for frontend setup and run instructions.
