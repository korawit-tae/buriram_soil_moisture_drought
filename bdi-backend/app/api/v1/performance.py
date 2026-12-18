import csv
import json
import math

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
ANOMALY_METRICS_PATH = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "anomaly_regression" / "anomaly_regression_metrics.csv"
)
ANOMALY_MODEL_PATH = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "anomaly_regression" / "anomalyextratrees_2015_2023.joblib"
)
ANOMALY_AUDIT_SUMMARY_PATH = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "anomaly_regression" / "anomaly_audit_summary.json"
)
SPATIAL_FEATURE_SUMMARY_PATH = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "anomaly_regression"
    / "spatial_feature_experiments" / "spatial_feature_experiment_summary.json"
)
BIAS_EXPERIMENT_DIR = (
    PROJECT_DIR / "09_results" / "soil_moisture_regression" / "anomaly_regression"
    / "bias_correction_experiments"
)
BIAS_METRICS_PATH = BIAS_EXPERIMENT_DIR / "temporal_test_bias_metrics.csv"
BIAS_DISTRICT_RESIDUALS_PATH = BIAS_EXPERIMENT_DIR / "training_oof_residual_by_district.csv"
BIAS_MONTH_RESIDUALS_PATH = BIAS_EXPERIMENT_DIR / "training_oof_residual_by_month.csv"
BIAS_MOISTURE_RESIDUALS_PATH = (
    BIAS_EXPERIMENT_DIR / "training_oof_residual_by_observed_moisture_tercile.csv"
)
RANDOM_FOREST_HOLDOUT_DIR = (
    PROJECT_DIR / "09_results" / "spi3_drought_classification"
    / "random_forest_temporal_holdout"
)
RANDOM_FOREST_HOLDOUT_METRICS_PATH = (
    RANDOM_FOREST_HOLDOUT_DIR / "random_forest_temporal_metrics.csv"
)
RANDOM_FOREST_HOLDOUT_RECALL_PATH = (
    RANDOM_FOREST_HOLDOUT_DIR / "random_forest_temporal_class_recall.csv"
)


def _optional_float(value):
    if value in {None, "", "nan", "NaN"}:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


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
        anomaly_by_year = []
        if ANOMALY_METRICS_PATH.is_file():
            with ANOMALY_METRICS_PATH.open("r", encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if (
                        row.get("model") == "AnomalyExtraTrees"
                        and row.get("weighting") == "rice_area_weighted"
                        and row.get("year") in {"2024", "2025", "2026"}
                    ):
                        anomaly_by_year.append({
                            "year": int(row["year"]),
                            "model": row["model"],
                            "n": int(row["sample_count"]),
                            "mae": float(row["MAE"]),
                            "rmse": float(row["RMSE"]),
                            "climatology_rmse": float(row["climatology_RMSE"]),
                            "anomaly_correlation": float(row["anomaly_correlation"]),
                        })
        anomaly_spatial_metrics = []
        worst_temporal_districts = []
        worst_spatial_districts = []
        temporal_residual_findings = {}
        spatial_feature_metrics = []
        spatial_permutation_importance = []
        bias_correction_metrics = []
        training_residual_by_district = []
        training_residual_by_month = []
        training_residual_by_moisture = []
        risk_temporal_metrics = []
        risk_temporal_class_recall = []
        if ANOMALY_AUDIT_SUMMARY_PATH.is_file():
            audit_summary = json.loads(
                ANOMALY_AUDIT_SUMMARY_PATH.read_text(encoding="utf-8")
            )
            anomaly_spatial_metrics = [
                {
                    "model": row["model"],
                    "n": int(row["sample_count"]),
                    "rmse": float(row["RMSE"]),
                    "climatology_rmse": float(row["climatology_RMSE"]),
                    "anomaly_correlation": row["anomaly_correlation"],
                }
                for row in audit_summary["spatial_pooled_rice_area_weighted_metrics"]
            ]
            worst_temporal_districts = [
                {
                    "district_name": row["district_name"],
                    "n": int(row["sample_count"]),
                    "me": float(row["ME_pred_minus_SMAP"]),
                    "mae": float(row["MAE"]),
                    "rmse": float(row["RMSE"]),
                }
                for row in audit_summary["largest_temporal_error_districts"]
            ]
            worst_spatial_districts = [
                {
                    "district_name": row["district_name"],
                    "n": int(row["sample_count"]),
                    "me": float(row["ME_pred_minus_SMAP"]),
                    "mae": float(row["MAE"]),
                    "rmse": float(row["RMSE"]),
                }
                for row in audit_summary["largest_spatial_error_districts"]
            ]
            residual_findings = audit_summary["temporal_residual_findings"]
            temporal_residual_findings = {
                "sample_count": int(residual_findings["sample_count"]),
                "weighted_mean_error": float(
                    residual_findings["rice_area_weighted_mean_error"]
                ),
                "absolute_error_over_0_05_count": int(
                    residual_findings["absolute_error_over_0_05_count"]
                ),
                "absolute_error_over_0_05_fraction": float(
                    residual_findings["absolute_error_over_0_05_fraction"]
                ),
            }
        if SPATIAL_FEATURE_SUMMARY_PATH.is_file():
            spatial_feature_summary = json.loads(
                SPATIAL_FEATURE_SUMMARY_PATH.read_text(encoding="utf-8")
            )
            spatial_feature_metrics = [
                {
                    "model": row["model"],
                    "n": int(row["sample_count"]),
                    "mae": float(row["MAE"]),
                    "rmse": float(row["RMSE"]),
                    "mean_error": float(row["ME_pred_minus_SMAP"]),
                    "anomaly_correlation": _optional_float(
                        row.get("anomaly_correlation")
                    ),
                }
                for row in spatial_feature_summary["pooled_rice_area_weighted_metrics"]
            ]
            spatial_permutation_importance = [
                {
                    "feature_group": row["feature_group"],
                    "mean_delta_anomaly_rmse": float(row["mean_delta_anomaly_rmse"]),
                    "mean_delta_anomaly_correlation": float(
                        row["mean_delta_anomaly_correlation"]
                    ),
                    "folds": int(row["folds"]),
                    "permutation_runs": int(row["permutation_runs"]),
                }
                for row in spatial_feature_summary["permutation_importance"]["ranking"]
            ]
        if BIAS_METRICS_PATH.is_file():
            with BIAS_METRICS_PATH.open("r", encoding="utf-8-sig", newline="") as source:
                bias_correction_metrics = [
                    {
                        "correction": row["correction"],
                        "n": int(row["sample_count"]),
                        "mean_error": float(row["mean_error"]),
                        "mae": float(row["mae"]),
                        "rmse": float(row["rmse"]),
                        "r2": float(row["r2"]),
                    }
                    for row in csv.DictReader(source)
                    if row.get("year") == "2024-2026_pooled"
                    and row.get("weighting") == "rice_area_weighted"
                ]
        if BIAS_DISTRICT_RESIDUALS_PATH.is_file():
            with BIAS_DISTRICT_RESIDUALS_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                training_residual_by_district = sorted(
                    [
                        {
                            "district_name": row["district_name"],
                            "n": int(row["sample_count"]),
                            "mean_error": float(row["weighted_mean_error"]),
                            "rmse": float(row["weighted_rmse"]),
                        }
                        for row in csv.DictReader(source)
                    ],
                    key=lambda row: row["rmse"],
                    reverse=True,
                )[:5]
        if BIAS_MONTH_RESIDUALS_PATH.is_file():
            with BIAS_MONTH_RESIDUALS_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                training_residual_by_month = [
                    {
                        "month": int(row["month_number"]),
                        "n": int(row["sample_count"]),
                        "mean_error": float(row["weighted_mean_error"]),
                        "rmse": float(row["weighted_rmse"]),
                    }
                    for row in csv.DictReader(source)
                ]
        if BIAS_MOISTURE_RESIDUALS_PATH.is_file():
            with BIAS_MOISTURE_RESIDUALS_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                training_residual_by_moisture = [
                    {
                        "moisture_level": row["observed_moisture_tercile"],
                        "n": int(row["sample_count"]),
                        "mean_error": float(row["weighted_mean_error"]),
                        "rmse": float(row["weighted_rmse"]),
                    }
                    for row in csv.DictReader(source)
                ]
        if RANDOM_FOREST_HOLDOUT_METRICS_PATH.is_file():
            with RANDOM_FOREST_HOLDOUT_METRICS_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                risk_temporal_metrics = [
                    {
                        "year": row["split"],
                        "n": int(row["sample_count"]),
                        "accuracy": float(row["accuracy"]),
                        "macro_recall": float(row["macro_recall"]),
                    }
                    for row in csv.DictReader(source)
                    if row.get("estimator") == "RandomForest"
                    and row.get("weighting") == "district_month_equal"
                    and row.get("split") != "2024-2026_pooled"
                ]
        if RANDOM_FOREST_HOLDOUT_RECALL_PATH.is_file():
            with RANDOM_FOREST_HOLDOUT_RECALL_PATH.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                risk_temporal_class_recall = [
                    {
                        "year": row["split"],
                        "class_id": int(row["class_id"]),
                        "class_name": row["class_name"],
                        "n": int(row["support_count"]),
                        "recall": _optional_float(row.get("recall")),
                    }
                    for row in csv.DictReader(source)
                    if row.get("estimator") == "RandomForest"
                    and row.get("weighting") == "district_month_equal"
                    and row.get("split") != "2024-2026_pooled"
                ]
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
            "temporal_holdout": {
                "metrics_by_year": risk_temporal_metrics,
                "class_recall_by_year": risk_temporal_class_recall,
            },
        },
        "soil_moisture_model": {
            "model": "HistGradientBoosting regression against SMAP reference",
            "serving_model": (
                "AnomalyExtraTrees district-month anomaly regression"
                if ANOMALY_MODEL_PATH.is_file()
                else "Nested spatially selected ExtraTrees regression"
            ),
            "target": "SMAP surface soil moisture reference; not field measurements",
            "training_years": soil_training_years,
            "weighting": "rice_area_weighted & district_month_equal",
            "metrics_by_year": selected_regression,
            "spatial_nested_by_year": spatial_nested_by_year,
            "anomaly_by_year": anomaly_by_year,
            "anomaly_spatial_metrics": anomaly_spatial_metrics,
            "worst_temporal_districts": worst_temporal_districts,
            "worst_spatial_districts": worst_spatial_districts,
            "temporal_residual_findings": temporal_residual_findings,
            "spatial_feature_metrics": spatial_feature_metrics,
            "spatial_permutation_importance": spatial_permutation_importance,
            "bias_correction_metrics": bias_correction_metrics,
            "training_residual_by_district": training_residual_by_district,
            "training_residual_by_month": training_residual_by_month,
            "training_residual_by_moisture": training_residual_by_moisture,
        },
        "classification_confusion_matrix_labels": ["Low", "Moderate", "High (severe/extreme)"],
        "regression_metric_definition": "MAE/RMSE/R² from held-out-year evaluation against SMAP reference (with 2015–2023 MonthClimatology comparison); 2026 covers January–October.",
    }
