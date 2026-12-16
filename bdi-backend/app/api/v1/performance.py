import csv
import json

import joblib
from fastapi import APIRouter, HTTPException

from app.config import MODEL_PATH, PROJECT_DIR

router = APIRouter(prefix="/performance", tags=["model performance"])
REGRESSION_METRICS_PATH = PROJECT_DIR / "09_results" / "soil_moisture_regression" / "regression_metrics.csv"
REGRESSION_SUMMARY_PATH = PROJECT_DIR / "09_results" / "soil_moisture_regression" / "training_summary.json"
CLIMATOLOGY_METRICS_PATH = PROJECT_DIR / "09_results" / "climatology_baseline" / "climatology_vs_models_metrics.csv"
SPATIAL_POOLED_PATH = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "nested_model_benchmark" / "outer_spatial_pooled_metrics.csv"
)


@router.get("")
def read_model_performance():
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="Risk model artifact is not available")
    if not REGRESSION_METRICS_PATH.is_file():
        raise HTTPException(status_code=503, detail="Soil-moisture validation metrics are not available")

    try:
        bundle = joblib.load(MODEL_PATH)
        with REGRESSION_METRICS_PATH.open("r", encoding="utf-8-sig", newline="") as source:
            regression_rows = list(csv.DictReader(source))
        training_years = list(bundle.get("training_years", []))
        if REGRESSION_SUMMARY_PATH.is_file():
            summary_data = json.loads(REGRESSION_SUMMARY_PATH.read_text(encoding="utf-8"))
            soil_training_years = summary_data.get("training_years", training_years)
        else:
            soil_training_years = training_years
        climatology_by_year = {}
        if CLIMATOLOGY_METRICS_PATH.is_file():
            with CLIMATOLOGY_METRICS_PATH.open("r", encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if (
                        row.get("evaluation_suite") == "temporal_same_district_holdout"
                        and row.get("metric_weighting") == "rice_area_weighted"
                        and row.get("split_year") in {"2024", "2025", "2026"}
                    ):
                        year = int(row["split_year"])
                        entry = climatology_by_year.setdefault(year, {})
                        if row.get("model") == "MonthClimatology":
                            entry["month_climatology_rmse"] = float(row["RMSE"])
                            entry["month_climatology_r2"] = float(row["R2"])
                        elif row.get("model") == "HistGradientBoosting":
                            anom_r = row.get("anomaly_pearson_r_vs_month_clim")
                            entry["anomaly_pearson_r"] = float(anom_r) if anom_r not in {None, "", "nan"} else None
        spatial_nested_by_year = []
        if SPATIAL_POOLED_PATH.is_file():
            with SPATIAL_POOLED_PATH.open("r", encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if row.get("model") == "NestedSpatiallySelectedModel" and row.get("weighting") == "rice_area_weighted":
                        spatial_nested_by_year.append({
                            "year": int(row["year"]),
                            "model": row["model"],
                            "weighting": row["weighting"],
                            "n": int(row["sample_count"]),
                            "mae": float(row["MAE"]),
                            "rmse": float(row["RMSE"]),
                            "r2": float(row["R2"]),
                        })
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=500, detail=f"Unable to load model evaluation metrics: {error}") from error

    risk_metrics = bundle.get("candidate_grouped_spatial_cv", {}).get(bundle.get("selected_model"))
    if not risk_metrics or "confusion_matrix" not in risk_metrics:
        raise HTTPException(status_code=503, detail="Risk-model grouped validation metrics are missing; retrain the risk model")

    selected_regression = [
        {
            "year": int(row["split_year"]),
            "model": row["model"],
            "weighting": row["metric_weighting"],
            "n": int(row["n_district_months"]),
            "mae": float(row["MAE"]),
            "rmse": float(row["RMSE"]),
            "r2": float(row["R2"]),
            **(climatology_by_year.get(int(row["split_year"]), {}) if row["metric_weighting"] == "rice_area_weighted" else {}),
        }
        for row in regression_rows
        if row["model"] == "HistGradientBoosting"
    ]
    return {
        "risk_model": {
            "model_name": bundle["model_name"],
            "selected_model": bundle["selected_model"],
            "target": bundle["target"],
            "training_years": bundle["training_years"],
            "metrics": risk_metrics,
            "classes": [
                {"class_id": int(class_id), "risk_level": details[0], "description": details[1]}
                for class_id, details in sorted(bundle["risk_classes"].items(), key=lambda item: int(item[0]))
            ],
            "probabilities_calibrated": bundle["probabilities_calibrated"],
            "validation_note": bundle["validation_note"],
        },
        "soil_moisture_model": {
            "model": "HistGradientBoosting regression against SMAP reference",
            "target": "SMAP surface soil moisture reference; not field measurements",
            "training_years": soil_training_years,
            "weighting": "rice_area_weighted & district_month_equal",
            "metrics_by_year": selected_regression,
            "spatial_nested_by_year": spatial_nested_by_year,
        },
        "classification_confusion_matrix_labels": ["Low", "Moderate", "High (severe/extreme)"],
        "regression_metric_definition": "MAE/RMSE/R² from held-out-year evaluation against SMAP reference (with 2015–2023 MonthClimatology comparison); 2026 covers January–October.",
    }
