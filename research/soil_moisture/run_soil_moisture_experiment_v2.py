import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

import config
from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.audit_soil_moisture_anomaly import (
    prepare_spatial_fold_features,
)
from research.soil_moisture.benchmark_climatology_baseline import weighted_pearson_r
from research.soil_moisture.benchmark_soil_moisture_anomaly_regression import (
    CONTINUOUS_FEATURES,
    apply_climatology,
    build_climatology,
    build_cross_fitted_training_anomalies,
)
from research.soil_moisture.benchmark_soil_moisture_models_spatial import (
    CANDIDATES,
    fit_model,
    make_estimator,
)
from research.soil_moisture.run_spatial_generalization_experiments import (
    BOUNDARY_PATH,
    SPATIAL_BLOCK_COUNT,
    SPATIAL_BLOCK_SEED,
    SPATIAL_FEATURES,
    build_spatial_blocks,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = regression.OUTPUT_DIR / "anomaly_regression" / "experiment_v2"
MODEL_CONFIG = next(
    candidate for candidate in CANDIDATES
    if candidate["name"] == "extra_trees_leaf2"
)
DIRECT = "Direct ExtraTrees"
ANOMALY = "Anomaly ExtraTrees"
ANOMALY_BIAS = "Anomaly + Bias Correction"
ANOMALY_COORDINATES = "Anomaly + Coordinates"
ANOMALY_COORDINATES_BIAS = "Anomaly + Coordinates + Bias Correction"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_locked_years(samples):
    allowed_years = set(config.TRAIN_YEARS).union(config.TEST_YEARS)
    unexpected_years = set(samples["year"].unique()).difference(allowed_years)
    if unexpected_years:
        raise ValueError(f"Eligible rows fall outside the locked years: {sorted(unexpected_years)}")
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    temporal_test = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if set(training["year"].unique()) != set(config.TRAIN_YEARS):
        raise ValueError("Training data do not contain exactly the configured 2015-2023 years")
    if set(temporal_test["year"].unique()) != set(config.TEST_YEARS):
        raise ValueError("Temporal test data do not contain exactly the configured 2024-2026 years")
    if set(training["year"]).intersection(temporal_test["year"]):
        raise RuntimeError("Training and temporal test years overlap")
    row_keys = samples.apply(
        lambda row: f"{row['district_code']}|{int(row['year'])}|{row['month']}",
        axis=1,
    )
    if row_keys.duplicated().any():
        raise ValueError("Eligible district-month rows are not unique")
    return training, temporal_test, row_keys


def fit_weighted_global_bias(frame, prediction):
    if frame.empty or len(frame) != len(prediction):
        raise ValueError("Bias calibration requires aligned, non-empty training OOF rows")
    residual = (
        np.asarray(prediction, dtype=float)
        - frame[regression.TARGET].to_numpy(dtype=float)
    )
    weights = frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
    if not np.isfinite(residual).all() or not np.isfinite(weights).all():
        raise ValueError("Bias calibration inputs must be finite")
    if np.any(weights <= 0):
        raise ValueError("Bias calibration weights must be positive")
    return float(np.average(residual, weights=weights))


def anomaly_features_for_climatology(frame, features, climatology):
    predictors = frame[features].copy()
    feature_columns = [column for column in features if column in CONTINUOUS_FEATURES]
    feature_climatology = apply_climatology(
        frame, climatology, feature_columns
    )
    predictors[feature_columns] = (
        frame[feature_columns].to_numpy(dtype=float)
        - feature_climatology.to_numpy(dtype=float)
    )
    return predictors


def fit_anomaly_prediction(train, evaluation, features, candidate, spatial):
    if spatial:
        prepared = prepare_spatial_fold_features(train, evaluation, features)
        estimator = make_estimator(candidate)
        fit_model(
            estimator,
            candidate,
            prepared["anomaly_train_x"][features],
            prepared["anomaly_train_y"],
            prepared["train_weights"],
        )
        baseline = prepared["validation_climatology"]
        prediction = baseline + estimator.predict(
            prepared["anomaly_validation_x"][features]
        )
        return prediction, baseline

    climatology = build_climatology(
        train, [regression.TARGET, *CONTINUOUS_FEATURES]
    )
    training_x, training_y = build_cross_fitted_training_anomalies(train, features)
    evaluation_x = anomaly_features_for_climatology(
        evaluation, features, climatology
    )
    baseline = apply_climatology(
        evaluation, climatology, [regression.TARGET]
    )[regression.TARGET].to_numpy(dtype=float)
    estimator = make_estimator(candidate)
    fit_model(
        estimator,
        candidate,
        training_x,
        training_y.to_numpy(dtype=float),
        train[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )
    return baseline + estimator.predict(evaluation_x), baseline


def spatial_training_oof_bias(train, features, candidate):
    records = []
    blocks = sorted(train["spatial_block"].unique())
    if len(blocks) < 2:
        raise ValueError("Spatial bias calibration requires at least two training blocks")
    for inner_fold, heldout_block in enumerate(blocks, start=1):
        inner_train = train.loc[~train["spatial_block"].eq(heldout_block)].copy()
        inner_validation = train.loc[
            train["spatial_block"].eq(heldout_block)
        ].copy()
        if set(inner_train["district_code"]).intersection(
            inner_validation["district_code"]
        ):
            raise RuntimeError("District leakage in spatial bias calibration")
        prediction, baseline = fit_anomaly_prediction(
            inner_train, inner_validation, features, candidate, spatial=True
        )
        for position, (_, row) in enumerate(inner_validation.iterrows()):
            records.append({
                "inner_fold": inner_fold,
                "heldout_block": heldout_block,
                "year": int(row["year"]),
                "month": row["month"],
                "district_code": row["district_code"],
                "district_name": row["district_name"],
                "target": float(row[regression.TARGET]),
                "prediction": float(prediction[position]),
                "baseline": float(baseline[position]),
                "weight": float(row[regression.AREA_WEIGHT]),
            })
    oof = pd.DataFrame(records)
    if oof.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Spatial training OOF bias predictions contain duplicate rows")
    expected = set(train["district_code"].astype(str))
    actual = set(oof["district_code"].astype(str))
    if expected != actual:
        raise RuntimeError("Spatial training OOF bias predictions do not cover all training districts")
    bias_frame = pd.DataFrame({
        regression.TARGET: oof["target"],
        regression.AREA_WEIGHT: oof["weight"],
    })
    bias = fit_weighted_global_bias(bias_frame, oof["prediction"].to_numpy())
    return bias, oof


def temporal_training_oof_bias(train, features, candidate):
    records = []
    for heldout_year in sorted(train["year"].unique()):
        inner_train = train.loc[~train["year"].eq(heldout_year)].copy()
        inner_validation = train.loc[train["year"].eq(heldout_year)].copy()
        if set(inner_train["year"]).intersection(inner_validation["year"]):
            raise RuntimeError("Year leakage in temporal bias calibration")
        prediction, baseline = fit_anomaly_prediction(
            inner_train, inner_validation, features, candidate, spatial=False
        )
        for position, (_, row) in enumerate(inner_validation.iterrows()):
            records.append({
                "heldout_year": int(heldout_year),
                "year": int(row["year"]),
                "month": row["month"],
                "district_code": row["district_code"],
                "district_name": row["district_name"],
                "target": float(row[regression.TARGET]),
                "prediction": float(prediction[position]),
                "baseline": float(baseline[position]),
                "weight": float(row[regression.AREA_WEIGHT]),
            })
    oof = pd.DataFrame(records)
    if oof.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Temporal training OOF bias predictions contain duplicate rows")
    if set(oof["year"].unique()) != set(train["year"].unique()):
        raise RuntimeError("Temporal training OOF predictions do not cover all training years")
    bias_frame = pd.DataFrame({
        regression.TARGET: oof["target"],
        regression.AREA_WEIGHT: oof["weight"],
    })
    bias = fit_weighted_global_bias(bias_frame, oof["prediction"].to_numpy())
    return bias, oof


def direct_predictions(train, evaluation, features, candidate):
    estimator = make_estimator(candidate)
    fit_model(
        estimator,
        candidate,
        train[features],
        train[regression.TARGET].to_numpy(dtype=float),
        train[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )
    return estimator.predict(evaluation[features])


def metric_records(frame, prediction, baseline, model, evaluation, fold=None):
    target = frame[regression.TARGET].to_numpy(dtype=float)
    weights = frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
    rows = []
    for weighting in ("district_month_equal", "rice_area_weighted"):
        selected_weights = None if weighting == "district_month_equal" else weights
        rows.append({
            "evaluation": evaluation,
            "outer_fold": fold,
            "model": model,
            "weighting": weighting,
            "sample_count": int(len(frame)),
            "RMSE": float(np.sqrt(mean_squared_error(
                target, prediction, sample_weight=selected_weights
            ))),
            "MAE": float(mean_absolute_error(
                target, prediction, sample_weight=selected_weights
            )),
            "anomaly_correlation": weighted_pearson_r(
                target - baseline, prediction - baseline, selected_weights
            ),
            "mean_error_pred_minus_SMAP": float(np.average(
                prediction - target, weights=selected_weights
            )),
        })
    return rows


def append_predictions(
    records, frame, baseline, model_predictions, evaluation, outer_fold=None
):
    for model_name, (prediction, correction) in model_predictions.items():
        for position, (_, row) in enumerate(frame.iterrows()):
            records.append({
                "evaluation": evaluation,
                "outer_fold": outer_fold,
                "spatial_block": row.get("spatial_block", ""),
                "sample_id": f"{row['district_code']}|{int(row['year'])}|{row['month']}",
                "year": int(row["year"]),
                "month": row["month"],
                "district_code": row["district_code"],
                "district_name": row["district_name"],
                "target_smap": float(row[regression.TARGET]),
                "target_climatology_train_only": float(baseline[position]),
                "rice_area_weight_km2": float(row[regression.AREA_WEIGHT]),
                "model": model_name,
                "prediction": float(prediction[position]),
                "training_oof_bias_subtracted": float(correction),
            })


def run_experiments(
    input_path=regression.INPUT,
    boundary_path=BOUNDARY_PATH,
    output_dir=OUTPUT_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples(input_path)
    training, temporal_test, row_keys = validate_locked_years(samples)
    spatial_metadata = build_spatial_blocks(boundary_path)
    if set(training["district_name"]) != set(spatial_metadata["district_name"]):
        raise ValueError("Training district names do not match district boundary names")
    samples = samples.merge(
        spatial_metadata, on="district_name", how="left", validate="many_to_one"
    )
    row_keys = samples.apply(
        lambda row: f"{row['district_code']}|{int(row['year'])}|{row['month']}",
        axis=1,
    )
    if samples[["spatial_block", *SPATIAL_FEATURES]].isna().any(axis=None):
        raise ValueError("Eligible samples are missing spatial block metadata")
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    temporal_test = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if training["spatial_block"].nunique() != SPATIAL_BLOCK_COUNT:
        raise ValueError("Configured spatial block count does not match the data")

    spatial_splitter = GroupKFold(n_splits=SPATIAL_BLOCK_COUNT)
    spatial_folds = []
    fold_by_block = {}
    for fold_number, (train_positions, validation_positions) in enumerate(
        spatial_splitter.split(training, groups=training["spatial_block"]),
        start=1,
    ):
        fold_train = training.iloc[train_positions].copy()
        fold_validation = training.iloc[validation_positions].copy()
        heldout_blocks = sorted(fold_validation["spatial_block"].unique())
        if len(heldout_blocks) != 1:
            raise RuntimeError(f"Spatial fold {fold_number} does not hold out exactly one block")
        heldout_block = heldout_blocks[0]
        if set(fold_train["district_code"]).intersection(fold_validation["district_code"]):
            raise RuntimeError(f"District leakage in spatial outer fold {fold_number}")
        fold_by_block[heldout_block] = fold_number
        spatial_folds.append((fold_number, heldout_block, fold_train, fold_validation))

    direct_features = list(features)
    coordinate_features = [*features, *SPATIAL_FEATURES]
    prediction_records = []
    metric_rows = []
    fold_metric_rows = []
    calibration_records = []
    calibration_oof_records = []

    for fold_number, heldout_block, fold_train, fold_validation in spatial_folds:
        prepared = prepare_spatial_fold_features(
            fold_train, fold_validation, coordinate_features
        )
        direct_estimator = make_estimator(MODEL_CONFIG)
        fit_model(
            direct_estimator,
            MODEL_CONFIG,
            prepared["train_x"][direct_features],
            prepared["train_y"],
            prepared["train_weights"],
        )
        direct_prediction = direct_estimator.predict(
            prepared["validation_x"][direct_features]
        )
        anomaly_prediction = (
            prepared["validation_climatology"]
            + fit_spatial_model(
                prepared, direct_features
            ).predict(prepared["anomaly_validation_x"][direct_features])
        )
        coordinate_prediction = (
            prepared["validation_climatology"]
            + fit_spatial_model(
                prepared, coordinate_features
            ).predict(prepared["anomaly_validation_x"][coordinate_features])
        )

        anomaly_bias, anomaly_oof = spatial_training_oof_bias(
            fold_train, direct_features, MODEL_CONFIG
        )
        coordinate_bias, coordinate_oof = spatial_training_oof_bias(
            fold_train, coordinate_features, MODEL_CONFIG
        )
        model_predictions = {
            DIRECT: (direct_prediction, 0.0),
            ANOMALY: (anomaly_prediction, 0.0),
            ANOMALY_BIAS: (anomaly_prediction - anomaly_bias, anomaly_bias),
            ANOMALY_COORDINATES: (coordinate_prediction, 0.0),
            ANOMALY_COORDINATES_BIAS: (
                coordinate_prediction - coordinate_bias, coordinate_bias
            ),
        }
        baseline = prepared["validation_climatology"]
        evaluation = "Spatial 5-fold OOF (2015-2023)"
        append_predictions(
            prediction_records, fold_validation, baseline, model_predictions,
            evaluation, outer_fold=fold_number,
        )
        for model_name, (prediction, _) in model_predictions.items():
            fold_metric_rows.extend(metric_records(
                fold_validation, prediction, baseline, model_name,
                evaluation, fold=fold_number,
            ))
        for model_name, bias, oof in (
            (ANOMALY_BIAS, anomaly_bias, anomaly_oof),
            (ANOMALY_COORDINATES_BIAS, coordinate_bias, coordinate_oof),
        ):
            calibration_records.append({
                "calibration_evaluation": "spatial_inner_block_oof",
                "outer_fold": fold_number,
                "outer_heldout_block": heldout_block,
                "model": model_name,
                "training_oof_sample_count": int(len(oof)),
                "inner_fold_count": int(oof["inner_fold"].nunique()),
                "weighted_mean_error_pred_minus_SMAP": float(bias),
                "bias_subtracted_from_prediction": float(bias),
            })
            calibration_oof_records.extend({
                "calibration_evaluation": "spatial_inner_block_oof",
                "outer_fold": fold_number,
                "model": model_name,
                **record,
            } for record in oof.to_dict(orient="records"))

    spatial_predictions = pd.DataFrame([
        row for row in prediction_records
        if row["evaluation"] == "Spatial 5-fold OOF (2015-2023)"
    ])
    for model_name, model_rows in spatial_predictions.groupby("model", sort=False):
        aligned = model_rows.sort_values("sample_id")
        if aligned["sample_id"].duplicated().any():
            raise RuntimeError(f"Duplicate spatial predictions for {model_name}")
        if len(aligned) != len(training):
            raise RuntimeError(f"Incomplete spatial OOF coverage for {model_name}")
        aligned = aligned.sort_values(["year", "month", "district_code"])
        frame = aligned.rename(columns={
            "target_smap": regression.TARGET,
            "rice_area_weight_km2": regression.AREA_WEIGHT,
        })
        metric_rows.extend(metric_records(
            frame,
            aligned["prediction"].to_numpy(dtype=float),
            aligned["target_climatology_train_only"].to_numpy(dtype=float),
            model_name,
            "Spatial 5-fold OOF pooled (2015-2023)",
        ))

    temporal_train_oof = {}
    for model_name, model_features in (
        (ANOMALY_BIAS, direct_features),
        (ANOMALY_COORDINATES_BIAS, coordinate_features),
    ):
        bias, oof = temporal_training_oof_bias(
            training, model_features, MODEL_CONFIG
        )
        temporal_train_oof[model_name] = bias
        calibration_records.append({
            "calibration_evaluation": "temporal_year_heldout_oof",
            "outer_fold": "",
            "outer_heldout_block": "",
            "model": model_name,
            "training_oof_sample_count": int(len(oof)),
            "inner_fold_count": int(oof["heldout_year"].nunique()),
            "weighted_mean_error_pred_minus_SMAP": float(bias),
            "bias_subtracted_from_prediction": float(bias),
        })
        calibration_oof_records.extend({
            "calibration_evaluation": "temporal_year_heldout_oof",
            "outer_fold": "",
            "model": model_name,
            **record,
        } for record in oof.to_dict(orient="records"))

    temporal_baseline_climatology = build_climatology(
        training, [regression.TARGET, *CONTINUOUS_FEATURES]
    )
    temporal_baseline = apply_climatology(
        temporal_test, temporal_baseline_climatology, [regression.TARGET]
    )[regression.TARGET].to_numpy(dtype=float)
    direct_prediction = direct_predictions(
        training, temporal_test, direct_features, MODEL_CONFIG
    )
    anomaly_prediction, temporal_baseline = fit_anomaly_prediction(
        training, temporal_test, direct_features, MODEL_CONFIG, spatial=False
    )
    coordinate_prediction, _ = fit_anomaly_prediction(
        training, temporal_test, coordinate_features, MODEL_CONFIG, spatial=False
    )
    temporal_model_predictions = {
        DIRECT: (direct_prediction, 0.0),
        ANOMALY: (anomaly_prediction, 0.0),
        ANOMALY_BIAS: (
            anomaly_prediction - temporal_train_oof[ANOMALY_BIAS],
            temporal_train_oof[ANOMALY_BIAS],
        ),
        ANOMALY_COORDINATES: (coordinate_prediction, 0.0),
        ANOMALY_COORDINATES_BIAS: (
            coordinate_prediction - temporal_train_oof[ANOMALY_COORDINATES_BIAS],
            temporal_train_oof[ANOMALY_COORDINATES_BIAS],
        ),
    }
    append_predictions(
        prediction_records, temporal_test, temporal_baseline,
        temporal_model_predictions, "Temporal test (2024-2026)",
    )
    temporal_prediction_frame = pd.DataFrame([
        row for row in prediction_records
        if row["evaluation"] == "Temporal test (2024-2026)"
    ])
    for model_name, model_rows in temporal_prediction_frame.groupby("model", sort=False):
        for year in [*config.TEST_YEARS, "Temporal 2024-2026 pooled"]:
            selected = (
                model_rows
                if year == "Temporal 2024-2026 pooled"
                else model_rows.loc[model_rows["year"].eq(year)]
            )
            if selected.empty:
                continue
            frame = selected.rename(columns={
                "target_smap": regression.TARGET,
                "rice_area_weight_km2": regression.AREA_WEIGHT,
            })
            metric_rows.extend(metric_records(
                frame,
                selected["prediction"].to_numpy(dtype=float),
                selected["target_climatology_train_only"].to_numpy(dtype=float),
                model_name,
                str(year) if isinstance(year, int) else year,
            ))

    metrics = pd.DataFrame(metric_rows)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    predictions = pd.DataFrame(prediction_records)
    calibration = pd.DataFrame(calibration_records)
    calibration_oof = pd.DataFrame(calibration_oof_records)
    if predictions.duplicated(["evaluation", "outer_fold", "sample_id", "model"]).any():
        raise RuntimeError("Experiment V2 prediction table contains duplicate rows")

    block_path = output_dir / "locked_spatial_blocks.csv"
    split_lock_path = output_dir / "locked_train_test_spatial_folds.csv"
    metrics_path = output_dir / "experiment_v2_comparison.csv"
    fold_metrics_path = output_dir / "experiment_v2_spatial_fold_metrics.csv"
    predictions_path = output_dir / "experiment_v2_predictions.csv"
    calibration_path = output_dir / "experiment_v2_train_only_bias_calibration.csv"
    calibration_oof_path = output_dir / "experiment_v2_bias_calibration_oof_predictions.csv"
    protocol_path = output_dir / "experiment_v2_protocol.json"

    spatial_metadata.to_csv(block_path, index=False, encoding="utf-8-sig")
    split_lock = samples[[
        "district_code", "district_name", "year", "month", "spatial_block",
    ]].copy()
    split_lock["sample_id"] = [
        f"{district}|{int(year)}|{month}"
        for district, year, month in zip(
            split_lock["district_code"],
            split_lock["year"],
            split_lock["month"],
            strict=True,
        )
    ]
    split_lock["split"] = np.where(
        split_lock["year"].isin(config.TRAIN_YEARS),
        "train_spatial_oof",
        "temporal_test",
    )
    split_lock["spatial_outer_fold"] = split_lock["spatial_block"].map(fold_by_block)
    split_lock["source_row_id"] = row_keys.loc[split_lock.index].to_numpy()
    split_lock.to_csv(split_lock_path, index=False, encoding="utf-8-sig")
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(fold_metrics_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    calibration.to_csv(calibration_path, index=False, encoding="utf-8-sig")
    calibration_oof.to_csv(calibration_oof_path, index=False, encoding="utf-8-sig")

    protocol = {
        "experiment": "Soil Moisture Estimation Experiment V2",
        "source_table": str(Path(input_path).resolve()),
        "source_table_sha256": sha256_file(input_path),
        "boundary_file": str(Path(boundary_path).resolve()),
        "boundary_file_sha256": sha256_file(boundary_path),
        "training_years": list(config.TRAIN_YEARS),
        "temporal_test_years": list(config.TEST_YEARS),
        "training_sample_count": int(len(training)),
        "temporal_test_sample_count": int(len(temporal_test)),
        "training_row_id_sha256": hashlib.sha256(
            "\n".join(sorted(row_keys.loc[training.index])).encode("utf-8")
        ).hexdigest(),
        "temporal_test_row_id_sha256": hashlib.sha256(
            "\n".join(sorted(row_keys.loc[temporal_test.index])).encode("utf-8")
        ).hexdigest(),
        "spatial_validation": (
            "Five-fold GroupKFold over the precomputed contiguous district blocks, "
            "using only 2015-2023. Spatial-block assignments are exported separately."
        ),
        "spatial_block_seed": SPATIAL_BLOCK_SEED,
        "spatial_block_count": SPATIAL_BLOCK_COUNT,
        "spatial_training_climatology": (
            "Training-fold month-only climatology, matching the prior spatial-block "
            "experiment and allowing prediction for districts absent from a fold's training data."
        ),
        "temporal_test_climatology": (
            "District-by-month climatology estimated from 2015-2023 only, matching the "
            "existing anomaly-regression temporal holdout protocol."
        ),
        "model_configuration": MODEL_CONFIG,
        "models": [
            DIRECT, ANOMALY, ANOMALY_BIAS, ANOMALY_COORDINATES,
            ANOMALY_COORDINATES_BIAS,
        ],
        "bias_correction": (
            "Pre-registered global correction: weighted mean prediction-minus-SMAP "
            "residual from training-only OOF predictions, subtracted from predictions. "
            "For spatial evaluation, calibration uses inner OOF over the remaining "
            "contiguous blocks within each outer fold. For temporal evaluation, "
            "calibration uses year-held-out OOF over 2015-2023. No 2024-2026 targets "
            "are used to fit or choose the correction."
        ),
        "metrics": (
            "RMSE, MAE, anomaly correlation relative to the split-specific training-only "
            "climatology, and mean error (prediction minus SMAP). Each metric is exported "
            "with both district-month-equal and rice-area-weighted aggregation."
        ),
        "primary_weighting": "rice_area_weighted",
        "data_limitation": (
            "Source soil-moisture samples are district-month aggregates without SMAP "
            "cell IDs; the spatial validation is contiguous-district block transfer, "
            "not cell-level spatial validation."
        ),
        "outputs": {
            "comparison_csv": str(metrics_path),
            "spatial_fold_metrics_csv": str(fold_metrics_path),
            "predictions_csv": str(predictions_path),
            "locked_split_csv": str(split_lock_path),
            "locked_spatial_blocks_csv": str(block_path),
            "train_only_bias_calibration_csv": str(calibration_path),
            "bias_calibration_oof_predictions_csv": str(calibration_oof_path),
        },
    }
    protocol_path.write_text(
        json.dumps(protocol, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print("Experiment V2 primary results (rice-area weighted):")
    print(metrics.loc[
        metrics["weighting"].eq("rice_area_weighted")
        & metrics["evaluation"].isin([
            "Spatial 5-fold OOF pooled (2015-2023)",
            "Temporal 2024-2026 pooled",
        ]),
        ["evaluation", "model", "RMSE", "MAE", "anomaly_correlation",
         "mean_error_pred_minus_SMAP"],
    ].to_string(index=False))
    print(f"\nComparison CSV: {metrics_path}")
    print(f"Protocol lock: {protocol_path}")
    return protocol


def fit_spatial_model(prepared, features):
    estimator = make_estimator(MODEL_CONFIG)
    fit_model(
        estimator,
        MODEL_CONFIG,
        prepared["anomaly_train_x"][features],
        prepared["anomaly_train_y"],
        prepared["train_weights"],
    )
    return estimator


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run locked spatial-temporal Experiment V2 for Direct and anomaly "
            "ExtraTrees, with train-only global bias correction."
        )
    )
    parser.add_argument("--input", type=Path, default=regression.INPUT)
    parser.add_argument("--boundaries", type=Path, default=BOUNDARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_experiments(
        input_path=args.input,
        boundary_path=args.boundaries,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
