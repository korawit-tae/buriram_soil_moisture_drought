import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.benchmark_soil_moisture_anomaly_regression import (
    CONTINUOUS_FEATURES,
    GROUP_COLUMNS,
    apply_climatology,
    build_climatology,
    build_cross_fitted_training_anomalies,
)
from research.soil_moisture.benchmark_soil_moisture_models_spatial import (
    CANDIDATES,
    fit_model,
    make_estimator,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = regression.OUTPUT_DIR / "anomaly_regression" / "bias_correction_experiments"
MOISTURE_BIN_NAMES = ["Low moisture", "Mid moisture", "High moisture"]
BIAS_SHRINKAGE_PRIOR = 5


def build_anomaly_design_matrix(frame, features, climatology):
    feature_climatology = apply_climatology(
        frame, climatology, CONTINUOUS_FEATURES
    )
    target_climatology = apply_climatology(
        frame, climatology, [regression.TARGET]
    )[regression.TARGET]
    if target_climatology.isna().any():
        raise ValueError("A district-month target climatology is unavailable")
    predictors = frame[features].copy()
    predictors[CONTINUOUS_FEATURES] = (
        frame[CONTINUOUS_FEATURES].to_numpy(dtype=float)
        - feature_climatology.to_numpy(dtype=float)
    )
    return predictors, target_climatology


def weighted_error_summary(frame, prediction):
    target = frame[regression.TARGET].to_numpy(dtype=float)
    weights = frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
    residual = prediction - target
    return {
        "sample_count": int(len(frame)),
        "mean_error": float(np.average(residual, weights=weights)),
        "mae": float(mean_absolute_error(target, prediction, sample_weight=weights)),
        "rmse": float(np.sqrt(mean_squared_error(
            target, prediction, sample_weight=weights
        ))),
    }


def summarize_residual_groups(frame, grouping_columns):
    records = []
    for keys, group in frame.groupby(grouping_columns, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        prediction = group["predicted_sm_surface"].to_numpy(dtype=float)
        target = group[regression.TARGET].to_numpy(dtype=float)
        weights = group[regression.AREA_WEIGHT].to_numpy(dtype=float)
        residual = prediction - target
        record = dict(zip(grouping_columns, keys, strict=True))
        record.update({
            "sample_count": int(len(group)),
            "weighted_mean_error": float(np.average(residual, weights=weights)),
            "weighted_mae": float(np.average(np.abs(residual), weights=weights)),
            "weighted_rmse": float(np.sqrt(np.average(residual ** 2, weights=weights))),
            "max_absolute_error": float(np.max(np.abs(residual))),
        })
        if "district_code" in grouping_columns and "district_name" in group:
            record["district_name"] = group["district_name"].iloc[0]
        records.append(record)
    return pd.DataFrame(records)


def moisture_edges(values):
    quantiles = np.quantile(np.asarray(values, dtype=float), [0, 1 / 3, 2 / 3, 1])
    interior = np.unique(quantiles[1:-1])
    if len(interior) != 2:
        raise ValueError("Training predictions do not support three distinct moisture bins")
    return np.concatenate(([-np.inf], interior, [np.inf]))


def add_moisture_bin(frame, values, edges, column):
    bins = np.digitize(np.asarray(values, dtype=float), edges[1:-1], right=False)
    result = frame.copy()
    result[column] = [MOISTURE_BIN_NAMES[index] for index in bins]
    return result


def fit_bias_lookup(training_oof, group_columns, prior_strength=BIAS_SHRINKAGE_PRIOR):
    residual = (
        training_oof["predicted_sm_surface"].to_numpy(dtype=float)
        - training_oof[regression.TARGET].to_numpy(dtype=float)
    )
    weights = training_oof[regression.AREA_WEIGHT].to_numpy(dtype=float)
    global_bias = float(np.average(residual, weights=weights))
    if not group_columns:
        return {
            "global_bias": global_bias,
            "group_columns": [],
            "lookup": {},
            "parameters": [{
                "key": "global",
                "sample_count": int(len(training_oof)),
                "raw_mean_residual": global_bias,
                "applied_correction": global_bias,
            }],
        }

    lookup = {}
    parameters = []
    for keys, group in training_oof.groupby(group_columns, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        group_residual = (
            group["predicted_sm_surface"].to_numpy(dtype=float)
            - group[regression.TARGET].to_numpy(dtype=float)
        )
        group_weights = group[regression.AREA_WEIGHT].to_numpy(dtype=float)
        raw_mean = float(np.average(group_residual, weights=group_weights))
        count = len(group)
        shrinkage = count / (count + prior_strength)
        correction = global_bias + shrinkage * (raw_mean - global_bias)
        key = tuple(keys)
        lookup[key] = correction
        parameters.append({
            "key": "|".join(map(str, key)),
            "sample_count": int(count),
            "raw_mean_residual": raw_mean,
            "shrinkage_fraction": float(shrinkage),
            "applied_correction": float(correction),
        })
    return {
        "global_bias": global_bias,
        "group_columns": list(group_columns),
        "lookup": lookup,
        "parameters": parameters,
    }


def apply_bias_lookup(frame, lookup):
    if not lookup["group_columns"]:
        return np.full(len(frame), lookup["global_bias"], dtype=float)
    columns = lookup["group_columns"]
    values = []
    for row in frame[columns].itertuples(index=False, name=None):
        key = tuple(row)
        values.append(lookup["lookup"].get(key, lookup["global_bias"]))
    return np.asarray(values, dtype=float)


def compute_temporal_oof_predictions(training, features, candidate):
    records = []
    for year in sorted(training["year"].unique()):
        fit_rows = training.loc[~training["year"].eq(year)].copy()
        heldout_rows = training.loc[training["year"].eq(year)].copy()
        if fit_rows.empty or heldout_rows.empty:
            raise RuntimeError(f"Training-only cross-fit could not hold out year {year}")
        if set(fit_rows["year"]).intersection(heldout_rows["year"]):
            raise RuntimeError(f"Year leakage in training-only cross-fit at {year}")

        climatology = build_climatology(
            fit_rows, [regression.TARGET, *CONTINUOUS_FEATURES]
        )
        anomaly_train_x, anomaly_train_y = build_cross_fitted_training_anomalies(
            fit_rows, features
        )
        anomaly_validation_x, target_climatology = build_anomaly_design_matrix(
            heldout_rows, features, climatology
        )
        model = make_estimator(candidate)
        fit_model(
            model,
            candidate,
            anomaly_train_x,
            anomaly_train_y.to_numpy(dtype=float),
            fit_rows[regression.AREA_WEIGHT].to_numpy(dtype=float),
        )
        prediction = (
            target_climatology.to_numpy(dtype=float)
            + model.predict(anomaly_validation_x)
        )
        heldout_output = heldout_rows[[
            "year", "month", "month_number", "district_code", "district_name",
            regression.AREA_WEIGHT, regression.TARGET,
        ]].copy()
        heldout_output["predicted_sm_surface"] = prediction
        heldout_output["target_climatology_train_only"] = target_climatology.to_numpy(dtype=float)
        records.extend(heldout_output.to_dict(orient="records"))
    result = pd.DataFrame(records)
    if result.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Training-only OOF predictions contain duplicate rows")
    if set(result["year"].unique()) != set(training["year"].unique()):
        raise RuntimeError("Training-only OOF predictions do not cover every training year")
    return result


def fit_final_model_predictions(training, evaluation, features, candidate):
    climatology = build_climatology(
        training, [regression.TARGET, *CONTINUOUS_FEATURES]
    )
    anomaly_train_x, anomaly_train_y = build_cross_fitted_training_anomalies(
        training, features
    )
    anomaly_evaluation_x, target_climatology = build_anomaly_design_matrix(
        evaluation, features, climatology
    )
    model = make_estimator(candidate)
    fit_model(
        model,
        candidate,
        anomaly_train_x,
        anomaly_train_y.to_numpy(dtype=float),
        training[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )
    result = evaluation[[
        "year", "month", "month_number", "district_code", "district_name",
        regression.AREA_WEIGHT, regression.TARGET,
    ]].copy()
    result["predicted_sm_surface"] = (
        target_climatology.to_numpy(dtype=float)
        + model.predict(anomaly_evaluation_x)
    )
    result["target_climatology_train_only"] = target_climatology.to_numpy(dtype=float)
    return result


def evaluation_metrics(frame, correction_predictions):
    records = []
    for split_name, group in [
        *((str(year), frame.loc[frame["year"].eq(year)]) for year in config.TEST_YEARS),
        ("2024-2026_pooled", frame),
    ]:
        if group.empty:
            continue
        for correction_name, column in correction_predictions.items():
            target = group[regression.TARGET].to_numpy(dtype=float)
            prediction = group[column].to_numpy(dtype=float)
            weights = group[regression.AREA_WEIGHT].to_numpy(dtype=float)
            for weighting in ("district_month_equal", "rice_area_weighted"):
                selected_weights = None if weighting == "district_month_equal" else weights
                records.append({
                    "year": split_name,
                    "correction": correction_name,
                    "weighting": weighting,
                    "sample_count": int(len(group)),
                    "mean_error": float(np.average(
                        prediction - target, weights=selected_weights
                    )),
                    "mae": float(mean_absolute_error(
                        target, prediction, sample_weight=selected_weights
                    )),
                    "rmse": float(np.sqrt(mean_squared_error(
                        target, prediction, sample_weight=selected_weights
                    ))),
                    "r2": float(r2_score(
                        target, prediction, sample_weight=selected_weights
                    )),
                })
    return pd.DataFrame(records)


def run_experiments(
    input_path=regression.INPUT,
    output_dir=OUTPUT_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples(input_path)
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    evaluation = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if set(training["year"]).intersection(evaluation["year"]):
        raise RuntimeError("Temporal training and test years overlap")
    if set(evaluation["year"].unique()) != set(config.TEST_YEARS):
        raise RuntimeError("Temporal evaluation does not contain all configured test years")
    candidate = next(
        item for item in CANDIDATES if item["name"] == "extra_trees_leaf2"
    )

    training_oof = compute_temporal_oof_predictions(training, features, candidate)
    training_oof["residual_pred_minus_SMAP"] = (
        training_oof["predicted_sm_surface"] - training_oof[regression.TARGET]
    )
    training_oof = add_moisture_bin(
        training_oof,
        training_oof[regression.TARGET],
        moisture_edges(training_oof[regression.TARGET]),
        "observed_moisture_tercile",
    )
    training_prediction_edges = moisture_edges(
        training_oof["predicted_sm_surface"]
    )
    training_oof = add_moisture_bin(
        training_oof,
        training_oof["predicted_sm_surface"],
        training_prediction_edges,
        "predicted_moisture_tercile",
    )

    test_predictions = fit_final_model_predictions(
        training, evaluation, features, candidate
    )
    test_predictions = add_moisture_bin(
        test_predictions,
        test_predictions[regression.TARGET],
        moisture_edges(training_oof[regression.TARGET]),
        "observed_moisture_tercile",
    )
    test_predictions = add_moisture_bin(
        test_predictions,
        test_predictions["predicted_sm_surface"],
        training_prediction_edges,
        "predicted_moisture_tercile",
    )
    correction_specs = {
        "No correction": [],
        "Global bias": [],
        "District bias": ["district_code"],
        "Month bias": ["month_number"],
        "District-month bias": ["district_code", "month_number"],
        "Predicted moisture tercile bias": ["predicted_moisture_tercile"],
    }
    correction_lookups = {}
    parameter_records = []
    corrected_columns = {"No correction": "predicted_sm_surface"}
    for correction_name, group_columns in correction_specs.items():
        if correction_name == "No correction":
            continue
        lookup = fit_bias_lookup(training_oof, group_columns)
        correction_lookups[correction_name] = lookup
        corrected_column = f"prediction_{correction_name.lower().replace(' ', '_').replace('×', 'by')}"
        test_predictions[corrected_column] = (
            test_predictions["predicted_sm_surface"]
            - apply_bias_lookup(test_predictions, lookup)
        )
        corrected_columns[correction_name] = corrected_column
        parameter_records.extend({
            "correction": correction_name,
            **parameter,
        } for parameter in lookup["parameters"])

    metrics = evaluation_metrics(test_predictions, corrected_columns)
    training_diagnostics = {
        "district": summarize_residual_groups(training_oof, ["district_code"]),
        "month": summarize_residual_groups(training_oof, ["month_number"]),
        "observed_moisture_tercile": summarize_residual_groups(
            training_oof, ["observed_moisture_tercile"]
        ),
        "predicted_moisture_tercile": summarize_residual_groups(
            training_oof, ["predicted_moisture_tercile"]
        ),
    }
    test_diagnostics = {
        "district": summarize_residual_groups(test_predictions, ["district_code"]),
        "month": summarize_residual_groups(test_predictions, ["month_number"]),
        "observed_moisture_tercile": summarize_residual_groups(
            test_predictions, ["observed_moisture_tercile"]
        ),
        "predicted_moisture_tercile": summarize_residual_groups(
            test_predictions, ["predicted_moisture_tercile"]
        ),
    }

    oof_path = output_dir / "training_only_oof_residuals.csv"
    predictions_path = output_dir / "temporal_test_bias_predictions.csv"
    metrics_path = output_dir / "temporal_test_bias_metrics.csv"
    parameters_path = output_dir / "train_only_bias_parameters.csv"
    summary_path = output_dir / "bias_correction_experiment_summary.json"
    training_oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
    test_predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(parameter_records).to_csv(
        parameters_path, index=False, encoding="utf-8-sig"
    )
    diagnostic_paths = {}
    for split_name, groups in (
        ("training_oof", training_diagnostics),
        ("temporal_test", test_diagnostics),
    ):
        for group_name, table in groups.items():
            path = output_dir / f"{split_name}_residual_by_{group_name}.csv"
            table.to_csv(path, index=False, encoding="utf-8-sig")
            diagnostic_paths[f"{split_name}_{group_name}"] = str(path)

    pooled = metrics.loc[
        metrics["year"].eq("2024-2026_pooled")
        & metrics["weighting"].eq("rice_area_weighted")
    ].to_dict(orient="records")
    summary = {
        "model": "AnomalyExtraTrees",
        "model_configuration": candidate,
        "training_years": list(config.TRAIN_YEARS),
        "evaluation_years": list(config.TEST_YEARS),
        "training_oof_samples": int(len(training_oof)),
        "evaluation_samples": int(len(test_predictions)),
        "leakage_controls": [
            "Train-only residual calibration uses year-held-out model predictions from 2015-2023.",
            "Each training OOF prediction is produced by a model and district-month climatology that exclude that row's calendar year.",
            "Correction lookup tables and moisture-bin cut points are estimated from training OOF rows only.",
            "2024-2026 labels are not used to fit, select, or tune any correction.",
        ],
        "bias_correction": {
            "definition": (
                "Residual is prediction minus SMAP. Corrected prediction subtracts the "
                "training-only weighted mean residual. Group corrections shrink toward "
                "the training-only global residual with n/(n+5)."
            ),
            "shrinkage_prior_rows": BIAS_SHRINKAGE_PRIOR,
            "moisture_bins": {
                "type": "terciles",
                "training_prediction_cut_points": [
                    float(value) for value in training_prediction_edges[1:-1]
                ],
                "labels": MOISTURE_BIN_NAMES,
            },
            "train_only_correction_parameters": {
                name: {
                    "group_columns": lookup["group_columns"],
                    "global_bias": lookup["global_bias"],
                    "group_count": len(lookup["lookup"]),
                    "parameters": lookup["parameters"],
                }
                for name, lookup in correction_lookups.items()
            },
        },
        "training_oof_residual_metrics": weighted_error_summary(
            training_oof,
            training_oof["predicted_sm_surface"].to_numpy(dtype=float),
        ),
        "temporal_test_rice_area_weighted_metrics": pooled,
        "residual_diagnostics": diagnostic_paths,
        "outputs": {
            "training_oof_residuals": str(oof_path),
            "temporal_test_predictions": str(predictions_path),
            "temporal_test_metrics": str(metrics_path),
            "train_only_bias_parameters": str(parameters_path),
            "summary": str(summary_path),
        },
        "deployment_decision": (
            "Bias corrections are experimental and not promoted to the serving model. "
            "Compare all train-only corrections on the same untouched 2024-2026 holdout "
            "and retain the uncorrected model unless a correction is justified by external validation."
        ),
    }
    safe_summary = json.loads(json.dumps(summary, default=lambda value: (
        value.item() if isinstance(value, np.generic) else str(value)
    )))
    summary_path.write_text(
        json.dumps(safe_summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print("Pooled temporal test, rice-area weighted:")
    print(metrics.loc[
        metrics["year"].eq("2024-2026_pooled")
        & metrics["weighting"].eq("rice_area_weighted"),
        ["correction", "mean_error", "mae", "rmse", "r2"],
    ].to_string(index=False))
    print(f"\nSummary: {summary_path}")
    return safe_summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze anomaly-regression residuals and evaluate train-only bias correction."
    )
    parser.add_argument("--input", type=Path, default=regression.INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_experiments(input_path=args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
