# Buriram Drought Intelligence (BDI)

Next.js dashboard for Buriram district-level drought research. Current scope includes the M1 dashboard and map, historical district analysis, the M2 experimental risk reconstruction, soil-moisture estimates, and available model validation results.

## Start the application

1. Start the FastAPI backend in a separate terminal:

```powershell
Set-Location ..\bdi-backend
python -m scripts.import_data
python -m scripts.train_risk_model
uvicorn app.main:app --reload
```

The soil-moisture artifact served by the API is `..\09_results\soil_moisture_regression\nested_model_benchmark\soil_moisture_nested_selected_model_2015_2023.joblib` (currently `extra_trees_leaf2`, trained on 2015–2023). The dashboard reads its model name and training years from the API.

2. In another terminal, run the web app:

```powershell
Set-Location ..\bdi-frontend
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

Open <http://localhost:3000>. Set `NEXT_PUBLIC_BDI_API_URL` in `.env.local` if FastAPI is hosted elsewhere. The backend's `BDI_CORS_ORIGINS` must include the frontend origin.

## Included screens

- **Drought Map:** switch between historical CHIRPS-derived SPI-3 reference labels and experimental same-month model reconstructions; click a district to select it.
- **District Analysis:** rainfall and SPI-3 history for the selected district.
- **Soil Moisture:** time series of model estimates beside the SMAP reference. This is a satellite-reference estimate, not field-validated soil moisture.
- **Rainfall & SPI-3:** district history and year-over-year comparison.
- **Model Performance:** serving anomaly-regression temporal and spatial holdout metrics, contiguous spatial-block feature experiments, train-only bias correction and residual diagnostics, permutation importance, and Random Forest temporal class recall alongside spatial cross-validation.
- **Historical Analysis:** monthly and annual summaries across 2015–2026 (2026 is partial through October), with district CSV export.
- **Per-class risk scores:** low/moderate/high model scores for the selected district and month; scores are not calibrated probabilities.

## Research safeguards

The model map explicitly says "Model estimate" and is a reconstruction from same-month features, not a future forecast. Rainfall and SPI-3 are displayed only as historical reference data and are not passed into the risk classifier. Model risk scores are not calibrated probabilities. The API groups severe and extreme SPI-3 into one high-risk class and does not return separate class scores. Evaluation targets are satellite-derived references, not independent agricultural damage observations.

## Current validation snapshot

The dashboard loads detailed evaluation values from `/api/v1/performance`. The serving soil-moisture model is Extra Trees anomaly regression, and is shown separately from the direct and nested benchmarks:

- Anomaly Extra Trees (rice-area weighted): RMSE 0.0218/0.0238/0.0288 and anomaly correlation 0.745/0.780/0.731 in 2024/2025/2026*; pooled RMSE 0.0247 vs district-month climatology 0.0417.
- Spatial anomaly audit (5-fold held-out districts, 2015–2023): direct ExtraTrees RMSE 0.0317 vs anomaly ExtraTrees 0.0345; both beat the fold-trained global-month climatology (0.0641). This is a different transfer test from the same-district temporal holdout.
- Temporal residuals have rice-area-weighted mean error +0.0129; highest district RMSEs are Non Din Daeng 0.0376 and Lahan Sai 0.0343. Positive residuals indicate overestimation.
- Contiguous-block spatial validation (five adjacent district groups, 2015–2023) gives RMSE 0.0466 for anomaly ExtraTrees and 0.0354 after adding district centroid coordinates; source rows are district-month aggregates, not SMAP cells.
- Month-stratified permutation importance ranks rainfall windows highest (mean Δ anomaly RMSE +0.0207), then temperature (+0.0050), Sentinel-1 (+0.0039), and centroid coordinates (+0.0026); NDVI and NDMI add little measurable signal in this experiment.
- Train-only OOF bias corrections reduce pooled temporal-test RMSE from 0.02472 to 0.02302 at best; corrections remain experimental. Training residuals vary by moisture tercile and month.
- Direct HistGradientBoosting temporal holdout remains a separate baseline: 2024 MAE/RMSE/R² = 0.0413/0.0509/0.645; 2025 = 0.0353/0.0440/0.817; 2026* = 0.0380/0.0486/0.648.
- Nested spatially selected soil-moisture model: five-fold district holdout with model selection confined to each training fold; all outer folds selected Extra Trees `min_samples_leaf=2`.
- API drought-risk model: Random Forest, five-fold district-grouped cross-validation using 2015–2023 training rows only (2,415 rows, 23 districts); macro-F1 0.711, balanced accuracy 0.688, accuracy 0.906, versus majority-class accuracy baseline 0.852.
- Separate Random Forest temporal holdout (2024–2026): low/moderate/high recall is 0.857/0.167/not defined in 2024, 0.956/0.667/not defined in 2025, and 0.880/0.171/0.000 in partial 2026 (12 high-class cases).

`*` 2026 includes eligible records through October only. SMAP is a satellite-model reference, not in-situ soil-moisture ground truth. SPI-3 labels are CHIRPS-derived; the API risk scores are uncalibrated. High-risk recall is undefined in 2024–2025 because those holdouts contain no high-class examples.
