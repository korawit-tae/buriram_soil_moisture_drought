import calendar
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "06_processed" / "district_month_rice_weighted.csv"
OUTPUT_DIR = ROOT / "09_results" / "soil_moisture_regression"
TARGET = "sm_surface_mean_rice_weighted_mean"
TARGET_COVERAGE = "sm_surface_mean_valid_rice_area_fraction"
TARGET_COUNT = "smap_valid_obs_count_rice_weighted_mean"
AREA_WEIGHT = "rice_area_stack_grid_km2"

# SMAP soil-moisture bands are excluded as predictors to avoid target leakage.
FEATURES = [
    "s1_vv_db_rice_weighted_mean",
    "s1_vh_db_rice_weighted_mean",
    "s1_vv_vh_linear_ratio_rice_weighted_mean",
    "ndvi_rice_weighted_mean",
    "ndmi_rice_weighted_mean",
    "evi_rice_weighted_mean",
    "lswi_rice_weighted_mean",
    "rainfall_30d_mm_rice_weighted_mean",
    "rainfall_60d_mm_rice_weighted_mean",
    "rainfall_90d_mm_rice_weighted_mean",
    "temperature_c_mean_rice_weighted_mean",
    "temperature_c_max_rice_weighted_mean",
    "soil_temperature_c_level1_rice_weighted_mean",
    "potential_evaporation_mm_rice_weighted_mean",
    "total_evaporation_mm_rice_weighted_mean",
]
FEATURE_COVERAGE = {
    feature: feature.removesuffix("_rice_weighted_mean") + "_valid_rice_area_fraction"
    for feature in FEATURES
}


def expected_days(month, window_days):
    if window_days == 0:
        year, month_number = (int(part) for part in month.split("-"))
        return calendar.monthrange(year, month_number)[1]
    return window_days


def prepare_samples(input_path=INPUT):
    if not input_path.exists():
        raise FileNotFoundError(f"Missing district-month table: {input_path}")
    frame = pd.read_csv(input_path)
    required = {
        "month", "year", "district_code", "district_name", "mask_year", "mask_status",
        TARGET, TARGET_COVERAGE, TARGET_COUNT, AREA_WEIGHT,
        *FEATURES, *FEATURE_COVERAGE.values(),
        "chirps_valid_day_count_rice_weighted_mean",
        "chirps_valid_days_30d_rice_weighted_mean",
        "chirps_valid_days_60d_rice_weighted_mean",
        "chirps_valid_days_90d_rice_weighted_mean",
        "era5_valid_day_count_rice_weighted_mean",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"District-month table is missing required columns: {missing}")

    frame = frame.loc[frame["district_code"] != "BOUNDARY_UNALLOCATED"].copy()
    frame["month_number"] = frame["month"].str[-2:].astype(int)
    frame["month_sin"] = np.sin(2 * np.pi * frame["month_number"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["month_number"] / 12)
    features = FEATURES + ["month_sin", "month_cos"]

    for feature, coverage_column in FEATURE_COVERAGE.items():
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        coverage = pd.to_numeric(frame[coverage_column], errors="coerce").fillna(0)
        frame.loc[coverage < 0.8, feature] = np.nan

    # Require nearly complete rainfall windows and ERA5/SMAP coverage. Partial
    # months remain in the output table but are not used for model fitting/evaluation.
    coverage_checks = [
        ("chirps_valid_day_count_rice_weighted_mean", 0),
        ("chirps_valid_days_30d_rice_weighted_mean", 30),
        ("chirps_valid_days_60d_rice_weighted_mean", 60),
        ("chirps_valid_days_90d_rice_weighted_mean", 90),
        ("era5_valid_day_count_rice_weighted_mean", 0),
    ]
    eligible = pd.Series(True, index=frame.index)
    for column, window in coverage_checks:
        actual = pd.to_numeric(frame[column], errors="coerce")
        if window == 0:
            expected = frame["month"].map(lambda value: expected_days(value, 0))
        else:
            expected = window
        eligible &= actual >= 0.9 * expected

    target_count = pd.to_numeric(frame[TARGET_COUNT], errors="coerce")
    expected_smap_observations = frame["month"].map(
        lambda value: expected_days(value, 0) * 8
    )
    eligible &= target_count >= 0.9 * expected_smap_observations
    eligible &= pd.to_numeric(frame[TARGET_COVERAGE], errors="coerce") >= 0.99
    eligible &= pd.to_numeric(frame[AREA_WEIGHT], errors="coerce") > 0
    eligible &= pd.to_numeric(frame[TARGET], errors="coerce").between(0, 1, inclusive="both")

    for feature in features:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")

    samples = frame.loc[eligible].copy()
    if samples.empty:
        raise RuntimeError("No samples remain after target and coverage checks")
    if not np.isfinite(samples[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("Target contains non-finite values")
    if not np.isfinite(samples[AREA_WEIGHT].to_numpy(dtype=float)).all():
        raise ValueError("Rice-area sample weights contain non-finite values")
    predictors = samples[features].to_numpy(dtype=float)
    if np.isinf(predictors).any():
        raise ValueError("Predictor matrix contains infinite values")
    return samples, features


def compute_metrics(y_true, y_pred, weights, split, model_name, weighting):
    selected_weights = weights if weighting == "rice_area_weighted" else None
    squared_error = mean_squared_error(y_true, y_pred, sample_weight=selected_weights)
    return {
        "split_year": split,
        "model": model_name,
        "metric_weighting": weighting,
        "n_district_months": int(len(y_true)),
        "ME_pred_minus_SMAP": float(np.average(y_pred - y_true, weights=selected_weights)),
        "MAE": float(mean_absolute_error(y_true, y_pred, sample_weight=selected_weights)),
        "RMSE": float(np.sqrt(squared_error)),
        "R2": float(r2_score(y_true, y_pred, sample_weight=selected_weights)),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = prepare_samples()
    train = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    evaluation = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if train.empty or evaluation.empty:
        raise RuntimeError(
            f"Expected training years {config.TRAIN_YEARS} and evaluation years {config.TEST_YEARS}"
        )
    if set(train["year"]).intersection(evaluation["year"]):
        raise RuntimeError("Temporal split leaked a year between train and evaluation")

    x_train = train[features]
    y_train = train[TARGET].to_numpy(dtype=float)
    train_weights = train[AREA_WEIGHT].to_numpy(dtype=float)

    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=7,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(x_train, y_train, sample_weight=train_weights)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(np.zeros((len(train), 1)), y_train, sample_weight=train_weights)

    metric_rows = []
    prediction_rows = []
    for year in sorted(evaluation["year"].unique()):
        test = evaluation.loc[evaluation["year"] == year].copy()
        x_test = test[features]
        y_test = test[TARGET].to_numpy(dtype=float)
        weights = test[AREA_WEIGHT].to_numpy(dtype=float)
        predictions = model.predict(x_test)
        baseline_predictions = baseline.predict(np.zeros((len(test), 1)))

        for name, predicted in (("HistGradientBoosting", predictions), ("TrainingMeanBaseline", baseline_predictions)):
            for weighting in ("district_month_equal", "rice_area_weighted"):
                metric_rows.append(compute_metrics(y_test, predicted, weights, int(year), name, weighting))

        for index, (_, row) in enumerate(test.iterrows()):
            prediction_rows.append({
                "month": row["month"],
                "year": int(row["year"]),
                "district_code": row["district_code"],
                "district_name": row["district_name"],
                "mask_year": int(row["mask_year"]),
                "mask_status": row["mask_status"],
                "rice_area_stack_grid_km2": float(row[AREA_WEIGHT]),
                "smap_reference_sm_surface": float(y_test[index]),
                "predicted_sm_surface": float(predictions[index]),
                "prediction_error_pred_minus_smap": float(predictions[index] - y_test[index]),
                "training_mean_baseline": float(baseline_predictions[index]),
                "ndvi_missing": bool(pd.isna(row["ndvi_rice_weighted_mean"])),
                "evaluation_note": (
                    "partial_2026; rainfall completeness checks applied"
                    if int(year) == 2026
                    else "temporal_holdout; rice mask is fixed 2024 reference"
                    if int(year) == 2025
                    else "temporal_validation"
                ),
            })

    metrics_path = OUTPUT_DIR / "regression_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    predictions_path = OUTPUT_DIR / "heldout_predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    model_path = OUTPUT_DIR / "soil_moisture_hist_gradient_boosting.joblib"
    joblib.dump({
        "model": model,
        "features": features,
        "target": TARGET,
        "training_years": list(config.TRAIN_YEARS),
        "description": "Experimental district-month rice-weighted SMAP surface-soil-moisture regression; not field validation.",
    }, model_path)

    summary = {
        "input": config.relative_path(INPUT),
        "training_years": list(config.TRAIN_YEARS),
        "evaluation_years": list(config.TEST_YEARS),
        "training_samples": int(len(train)),
        "training_districts": int(train["district_code"].nunique()),
        "evaluation_samples_by_year": {
            str(int(year)): int((evaluation["year"] == year).sum())
            for year in sorted(evaluation["year"].unique())
        },
        "features": features,
        "excluded_zone": "BOUNDARY_UNALLOCATED",
        "target": TARGET,
        "target_interpretation": "SMAP reference, not field measurements",
        "coverage_rules": {
            "target_smap_valid_fraction_min": 0.99,
            "target_smap_observations_min_fraction_of_8_per_day": 0.9,
            "rainfall_window_valid_days_min_fraction": 0.9,
            "era5_valid_days_min_fraction": 0.9,
            "predictor_valid_rice_area_fraction_min": 0.8,
            "missing_satellite_indices": "left as NaN (e.g. missing Sentinel-1 in 2015-2016 or cloudy Sentinel-2); handled natively by HistGradientBoostingRegressor",
        },
        "spatial_validation": (
            "separate modules (research.soil_moisture.run_spatial_cross_validation, "
            "research.soil_moisture.run_spatial_holdout, and "
            "research.soil_moisture.benchmark_soil_moisture_models_spatial); "
            "this temporal holdout script assesses "
            "later-year generalization across the same 23 districts"
        ),
        "outputs": {
            "metrics": config.relative_path(metrics_path),
            "predictions": config.relative_path(predictions_path),
            "model": config.relative_path(model_path),
        },
    }
    summary_path = OUTPUT_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Training samples: {len(train)} across {train['district_code'].nunique()} districts "
        f"({config.TRAIN_START_YEAR}-{config.TRAIN_END_YEAR})"
    )
    print("Held-out samples by year:", summary["evaluation_samples_by_year"])
    for row in metric_rows:
        print(
            f"{row['split_year']} {row['model']} {row['metric_weighting']}: "
            f"n={row['n_district_months']}, ME={row['ME_pred_minus_SMAP']:.5f}, "
            f"MAE={row['MAE']:.5f}, RMSE={row['RMSE']:.5f}, R2={row['R2']:.4f}"
        )
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Model: {model_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
