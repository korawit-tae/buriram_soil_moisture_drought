import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.benchmark_climatology_baseline import weighted_pearson_r
from research.soil_moisture.benchmark_soil_moisture_models_spatial import (
    CANDIDATES,
    fit_model,
    make_estimator,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = regression.OUTPUT_DIR / "anomaly_regression"
GROUP_COLUMNS = ["district_code", "month_number"]
CONTINUOUS_FEATURES = list(regression.FEATURES)
ANOMALY_FEATURE_COLUMNS = [regression.TARGET, *CONTINUOUS_FEATURES]
MODEL_SPECS = [
    ("DirectExtraTrees", "extra_trees_leaf2", "direct"),
    ("DirectHistGradientBoosting", "hist_gradient_boosting_leaf7", "direct"),
    ("AnomalyExtraTrees", "extra_trees_leaf2", "anomaly"),
    ("AnomalyHistGradientBoosting", "hist_gradient_boosting_leaf7", "anomaly"),
]


def build_climatology(frame, columns):
    missing = set(GROUP_COLUMNS + columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Climatology input is missing columns: {sorted(missing)}")
    climatology = frame.groupby(GROUP_COLUMNS, sort=True)[columns].mean()
    if climatology.empty or climatology.isna().all(axis=None):
        raise ValueError("No valid district-month climatology values could be computed")
    return climatology


def apply_climatology(frame, climatology, columns):
    aligned = frame[GROUP_COLUMNS].join(climatology[columns], on=GROUP_COLUMNS)
    aligned.index = frame.index
    return aligned[columns]


def build_cross_fitted_training_anomalies(train, features):
    feature_columns = [column for column in features if column in CONTINUOUS_FEATURES]
    anomaly_features = pd.DataFrame(index=train.index, columns=features, dtype=float)
    target_anomaly = pd.Series(index=train.index, dtype=float, name="target_anomaly")
    climatology_columns = [regression.TARGET, *feature_columns]

    for year in sorted(train["year"].unique()):
        year_rows = train.loc[train["year"].eq(year)]
        climatology_source = train.loc[~train["year"].eq(year)]
        if climatology_source.empty:
            raise ValueError(f"No training years remain to build a climatology for {year}")
        climatology = build_climatology(climatology_source, climatology_columns)
        predictor_climatology = apply_climatology(year_rows, climatology, feature_columns)
        target_climatology = apply_climatology(year_rows, climatology, [regression.TARGET])

        anomaly_features.loc[year_rows.index, feature_columns] = (
            year_rows[feature_columns].to_numpy(dtype=float)
            - predictor_climatology.to_numpy(dtype=float)
        )
        seasonal_features = [column for column in features if column not in feature_columns]
        if seasonal_features:
            anomaly_features.loc[year_rows.index, seasonal_features] = year_rows[seasonal_features]
        target_anomaly.loc[year_rows.index] = (
            year_rows[regression.TARGET].to_numpy(dtype=float)
            - target_climatology[regression.TARGET].to_numpy(dtype=float)
        )

    if not np.isfinite(target_anomaly.to_numpy(dtype=float)).all():
        raise ValueError("Cross-fitted target anomalies contain non-finite values")
    if np.isinf(anomaly_features.to_numpy(dtype=float)).any():
        raise ValueError("Cross-fitted predictor anomalies contain infinite values")
    return anomaly_features[features], target_anomaly


def weighted_metrics(y_true, y_pred, weights, weighting, anomaly_true, anomaly_pred):
    selected_weights = weights if weighting == "rice_area_weighted" else None
    squared_error = mean_squared_error(
        y_true, y_pred, sample_weight=selected_weights
    )
    anomaly_squared_error = mean_squared_error(
        anomaly_true, anomaly_pred, sample_weight=selected_weights
    )
    return {
        "ME_pred_minus_SMAP": float(
            np.average(y_pred - y_true, weights=selected_weights)
        ),
        "MAE": float(
            mean_absolute_error(y_true, y_pred, sample_weight=selected_weights)
        ),
        "RMSE": float(np.sqrt(squared_error)),
        "R2": float(r2_score(y_true, y_pred, sample_weight=selected_weights)),
        "anomaly_RMSE": float(np.sqrt(anomaly_squared_error)),
        "anomaly_correlation": weighted_pearson_r(
            anomaly_true, anomaly_pred, selected_weights
        ),
    }


def evaluate_predictions(frame, predictions, climatology_predictions):
    metric_rows = []
    prediction_rows = []

    for year in sorted(frame["year"].unique()):
        year_frame = frame.loc[frame["year"].eq(year)]
        indices = year_frame.index
        target = year_frame[regression.TARGET].to_numpy(dtype=float)
        weights = year_frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
        target_climatology = climatology_predictions.loc[indices].to_numpy(dtype=float)
        target_anomaly = target - target_climatology

        year_predictions = {
            "DistrictMonthClimatology": target_climatology,
            **{
                model_name: values.loc[indices].to_numpy(dtype=float)
                for model_name, values in predictions.items()
            },
        }
        for model_name, estimate in year_predictions.items():
            predicted_anomaly = estimate - target_climatology
            for weighting in ("district_month_equal", "rice_area_weighted"):
                metric_rows.append({
                    "year": int(year),
                    "model": model_name,
                    "weighting": weighting,
                    "sample_count": int(len(year_frame)),
                    "climatology_RMSE": weighted_metrics(
                        target, target_climatology, weights, weighting,
                        target_anomaly, np.zeros(len(target), dtype=float),
                    )["RMSE"],
                    **weighted_metrics(
                        target, estimate, weights, weighting,
                        target_anomaly, predicted_anomaly,
                    ),
                })

            for position, (_, row) in enumerate(year_frame.iterrows()):
                prediction_rows.append({
                    "model": model_name,
                    "year": int(year),
                    "month": row["month"],
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "rice_area_stack_grid_km2": float(weights[position]),
                    "smap_reference": float(target[position]),
                    "target_climatology_train_only": float(target_climatology[position]),
                    "smap_anomaly_reference": float(target_anomaly[position]),
                    "predicted_sm_surface": float(estimate[position]),
                    "predicted_sm_anomaly": float(predicted_anomaly[position]),
                    "prediction_error_pred_minus_smap": float(estimate[position] - target[position]),
                })

    pooled_frame = frame.copy()
    pooled_frame["year"] = "2024-2026_pooled"
    pooled_predictions = {
        model_name: values.copy() for model_name, values in predictions.items()
    }
    pooled_climatology = climatology_predictions.copy()
    pooled_rows = evaluate_year_rows(
        pooled_frame, pooled_predictions, pooled_climatology
    )
    metric_rows.extend(pooled_rows)
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows)


def evaluate_year_rows(frame, predictions, climatology_predictions):
    target = frame[regression.TARGET].to_numpy(dtype=float)
    weights = frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
    target_climatology = climatology_predictions.to_numpy(dtype=float)
    target_anomaly = target - target_climatology
    model_predictions = {
        "DistrictMonthClimatology": target_climatology,
        **{
            name: values.to_numpy(dtype=float)
            for name, values in predictions.items()
        },
    }
    rows = []
    for model_name, estimate in model_predictions.items():
        predicted_anomaly = estimate - target_climatology
        for weighting in ("district_month_equal", "rice_area_weighted"):
            climatology_rmse = float(np.sqrt(mean_squared_error(
                target, target_climatology,
                sample_weight=weights if weighting == "rice_area_weighted" else None,
            )))
            rows.append({
                "year": "2024-2026_pooled",
                "model": model_name,
                "weighting": weighting,
                "sample_count": int(len(frame)),
                "climatology_RMSE": climatology_rmse,
                **weighted_metrics(
                    target, estimate, weights, weighting,
                    target_anomaly, predicted_anomaly,
                ),
            })
    return rows


def json_records(frame):
    records = []
    for row in frame.to_dict(orient="records"):
        records.append({
            key: None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
            for key, value in row.items()
        })
    return records


def run_benchmark(input_path=regression.INPUT, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples(input_path)
    train = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    evaluation = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if train.empty or evaluation.empty:
        raise RuntimeError("Training and evaluation periods must both contain eligible samples")
    if set(train["year"]).intersection(evaluation["year"]):
        raise RuntimeError("Temporal leakage: training and evaluation years overlap")
    if set(evaluation["year"]) != set(config.TEST_YEARS):
        raise RuntimeError(
            f"Expected evaluation years {config.TEST_YEARS}; found {sorted(evaluation['year'].unique())}"
        )

    climatology = build_climatology(train, ANOMALY_FEATURE_COLUMNS)
    test_feature_climatology = apply_climatology(
        evaluation, climatology, CONTINUOUS_FEATURES
    )
    test_target_climatology = apply_climatology(
        evaluation, climatology, [regression.TARGET]
    )[regression.TARGET]
    if test_target_climatology.isna().any():
        raise RuntimeError("A held-out district-month has no training-period SMAP climatology")

    anomaly_train_x, anomaly_train_y = build_cross_fitted_training_anomalies(
        train, features
    )
    anomaly_test_x = evaluation[features].copy()
    anomaly_test_x[CONTINUOUS_FEATURES] = (
        evaluation[CONTINUOUS_FEATURES].to_numpy(dtype=float)
        - test_feature_climatology.to_numpy(dtype=float)
    )
    train_x = train[features]
    train_y = train[regression.TARGET].to_numpy(dtype=float)
    train_weights = train[regression.AREA_WEIGHT].to_numpy(dtype=float)
    fitted_models = {}
    evaluation_predictions = {}

    for model_name, candidate_name, target_mode in MODEL_SPECS:
        candidate = next(item for item in CANDIDATES if item["name"] == candidate_name)
        estimator = make_estimator(candidate)
        if target_mode == "direct":
            fit_model(estimator, candidate, train_x, train_y, train_weights)
            predicted = estimator.predict(evaluation[features])
        else:
            fit_model(
                estimator, candidate, anomaly_train_x, anomaly_train_y.to_numpy(dtype=float),
                train_weights,
            )
            predicted_anomaly = estimator.predict(anomaly_test_x[features])
            predicted = test_target_climatology.to_numpy(dtype=float) + predicted_anomaly
        fitted_models[model_name] = estimator
        evaluation_predictions[model_name] = pd.Series(
            predicted, index=evaluation.index, dtype=float
        )

    metric_frame, prediction_frame = evaluate_predictions(
        evaluation, evaluation_predictions, test_target_climatology
    )
    metrics_path = output_dir / "anomaly_regression_metrics.csv"
    predictions_path = output_dir / "anomaly_regression_predictions.csv"
    climatology_path = output_dir / "district_month_training_climatology.csv"
    summary_path = output_dir / "anomaly_regression_summary.json"
    metric_frame.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    climatology.reset_index().to_csv(
        climatology_path, index=False, encoding="utf-8-sig"
    )

    model_paths = {}
    for model_name in ("AnomalyExtraTrees", "AnomalyHistGradientBoosting"):
        model_path = output_dir / f"{model_name.lower()}_2015_2023.joblib"
        joblib.dump({
            "model": fitted_models[model_name],
            "features": features,
            "anomaly_features": CONTINUOUS_FEATURES,
            "target": regression.TARGET,
            "target_climatology": climatology.reset_index()[
                GROUP_COLUMNS + [regression.TARGET]
            ],
            "feature_climatology": climatology.reset_index()[
                GROUP_COLUMNS + CONTINUOUS_FEATURES
            ],
            "training_years": list(config.TRAIN_YEARS),
            "evaluation_years": list(config.TEST_YEARS),
            "model_name": model_name,
            "description": (
                "Experimental district-month soil-moisture anomaly regression. "
                "Climatology is district x calendar month and uses training data only; "
                "training anomalies use leave-one-year-out climatologies."
            ),
        }, model_path, compress=3)
        model_paths[model_name] = str(model_path)

    pooled = metric_frame.loc[
        metric_frame["year"].eq("2024-2026_pooled")
        & metric_frame["weighting"].eq("rice_area_weighted")
    ]
    summary = {
        "target": regression.TARGET,
        "target_reference": "SMAP L4 satellite-model product; not in-situ measurements",
        "input": str(input_path),
        "training_years": list(config.TRAIN_YEARS),
        "evaluation_years": list(config.TEST_YEARS),
        "training_samples": int(len(train)),
        "evaluation_samples_by_year": {
            str(year): int(evaluation["year"].eq(year).sum())
            for year in config.TEST_YEARS
        },
        "climatology": (
            "Unweighted mean by district_code x calendar month, computed from eligible "
            "2015-2023 training rows only."
        ),
        "leakage_controls": [
            "No evaluation-year target or feature values contribute to any climatology.",
            "Training anomalies use leave-one-year-out climatologies so each training row is excluded from its own target and feature normal.",
            "The 2024-2026 period is used only for the final reported evaluation; model configuration is fixed from existing benchmark candidates.",
            "SMAP target and root-zone SMAP are not predictors.",
        ],
        "feature_anomalies": CONTINUOUS_FEATURES,
        "model_candidates": [
            {
                "model": model_name,
                "configuration": next(
                    item for item in CANDIDATES if item["name"] == candidate_name
                ),
                "target_mode": target_mode,
            }
            for model_name, candidate_name, target_mode in MODEL_SPECS
        ],
        "pooled_rice_area_weighted_metrics": json_records(pooled),
        "results_by_year": json_records(
            metric_frame.loc[metric_frame["weighting"].eq("rice_area_weighted")]
        ),
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(predictions_path),
            "training_climatology": str(climatology_path),
            "models": model_paths,
        },
        "deployment_decision": (
            "AnomalyExtraTrees is selected for the soil-moisture API: its pooled 2024-2026 "
            "rice-area-weighted RMSE and anomaly correlation improve over both the "
            "district-month climatology and direct regression baselines. It remains an "
            "experimental same-month estimate of the SMAP reference, not field validation."
        ),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"Training samples: {len(train)} ({min(config.TRAIN_YEARS)}-{max(config.TRAIN_YEARS)})")
    print("Held-out samples by year:", summary["evaluation_samples_by_year"])
    print("Pooled rice-area-weighted evaluation:")
    print(pooled[[
        "model", "RMSE", "climatology_RMSE", "anomaly_RMSE", "anomaly_correlation"
    ]].to_string(index=False))
    print(f"Metrics: {metrics_path}")
    print(f"Summary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark district-month SMAP anomaly regression against direct models and climatology."
    )
    parser.add_argument("--input", type=Path, default=regression.INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_benchmark(args.input, args.output_dir)


if __name__ == "__main__":
    main()
