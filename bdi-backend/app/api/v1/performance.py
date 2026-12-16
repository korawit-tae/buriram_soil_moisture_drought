import csv

import joblib
from fastapi import APIRouter, HTTPException

from app.config import MODEL_PATH, PROJECT_DIR

router = APIRouter(prefix="/performance", tags=["model performance"])
REGRESSION_METRICS_PATH = PROJECT_DIR / "09_results" / "soil_moisture_regression" / "regression_metrics.csv"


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
            "weighting": "district_month_equal",
            "metrics_by_year": selected_regression,
        },
        "classification_confusion_matrix_labels": ["Low", "Moderate", "High (severe/extreme)"],
        "regression_metric_definition": "MAE/RMSE/R² from held-out-year evaluation; 2026 covers January-October.",
    }
