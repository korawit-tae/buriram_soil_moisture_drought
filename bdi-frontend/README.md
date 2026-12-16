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

The soil-moisture artifact is the existing research artifact at `..\09_results\soil_moisture_regression\nested_model_benchmark\soil_moisture_nested_selected_model_2021_2023.joblib`.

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
- **Model Performance:** held-out soil-moisture MAE/RMSE/R² and spatially grouped risk-model F1/accuracy/confusion matrix.
- **Historical Analysis:** monthly and annual summaries across 2021–2026 (2026 is partial through October), with district CSV export.
- **Per-class risk scores:** low/moderate/high model scores for the selected district and month; scores are not calibrated probabilities.

## Research safeguards

The model map explicitly says "Model estimate" and is a reconstruction from same-month features, not a future forecast. Rainfall and SPI-3 are displayed only as historical reference data and are not passed into the risk classifier. Model risk scores are not calibrated probabilities. High risk combines severe and extreme SPI-3 because the training years do not include extreme-class examples. Evaluation targets are satellite-derived references, not independent agricultural damage observations.
