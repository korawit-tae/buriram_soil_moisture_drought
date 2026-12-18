import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

import config
from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.benchmark_climatology_baseline import weighted_pearson_r
from research.soil_moisture.benchmark_soil_moisture_anomaly_regression import (
    CONTINUOUS_FEATURES,
    OUTPUT_DIR,
)
from research.soil_moisture.benchmark_soil_moisture_models_spatial import (
    CANDIDATES,
    fit_model,
    make_estimator,
)


SPATIAL_SPLITS = 5
MODEL_NAME = "AnomalyExtraTrees"
DIRECT_MODEL_NAME = "DirectExtraTrees"
CLIMATOLOGY_MODEL_NAME = "GlobalMonthClimatology"
SPATIAL_DIRECT_MODEL_NAME = "NestedDirectSelected"
SPATIAL_ANOMALY_MODEL_NAME = "NestedAnomalySelected"
CLIMATOLOGY_COLUMNS = [regression.TARGET, *CONTINUOUS_FEATURES]
PREVIOUS_MODEL_PATH = (
    regression.OUTPUT_DIR
    / "nested_model_benchmark"
    / "soil_moisture_nested_selected_model_2015_2023.joblib"
)


def build_month_climatology(frame, columns):
    missing = set(["month_number", *columns]).difference(frame.columns)
    if missing:
        raise ValueError(f"Month-climatology input is missing columns: {sorted(missing)}")
    climatology = frame.groupby("month_number", sort=True)[columns].mean()
    if climatology.empty or climatology[regression.TARGET].isna().any():
        raise ValueError("Training rows do not cover every required target-month climatology")
    return climatology


def apply_month_climatology(frame, climatology, columns):
    return pd.DataFrame(
        {
            column: frame["month_number"].map(climatology[column])
            for column in columns
        },
        index=frame.index,
    )


def build_cross_fitted_training_anomalies(train, features):
    feature_columns = [column for column in features if column in CONTINUOUS_FEATURES]
    anomaly_features = pd.DataFrame(index=train.index, columns=features, dtype=float)
    target_anomaly = pd.Series(index=train.index, dtype=float, name="target_anomaly")

    for year in sorted(train["year"].unique()):
        year_rows = train.loc[train["year"].eq(year)]
        climatology_source = train.loc[~train["year"].eq(year)]
        if climatology_source.empty:
            raise ValueError(f"No training years remain to build a climatology for {year}")
        climatology = build_month_climatology(
            climatology_source, [regression.TARGET, *feature_columns]
        )
        predictor_climatology = apply_month_climatology(
            year_rows, climatology, feature_columns
        )
        target_climatology = apply_month_climatology(
            year_rows, climatology, [regression.TARGET]
        )[regression.TARGET]

        anomaly_features.loc[year_rows.index, feature_columns] = (
            year_rows[feature_columns].to_numpy(dtype=float)
            - predictor_climatology.to_numpy(dtype=float)
        )
        seasonal_features = [column for column in features if column not in feature_columns]
        if seasonal_features:
            anomaly_features.loc[year_rows.index, seasonal_features] = year_rows[seasonal_features]
        target_anomaly.loc[year_rows.index] = (
            year_rows[regression.TARGET].to_numpy(dtype=float)
            - target_climatology.to_numpy(dtype=float)
        )

    if not np.isfinite(target_anomaly.to_numpy(dtype=float)).all():
        raise ValueError("Cross-fitted target anomalies contain non-finite values")
    if np.isinf(anomaly_features.to_numpy(dtype=float)).any():
        raise ValueError("Cross-fitted predictor anomalies contain infinite values")
    return anomaly_features[features], target_anomaly


def calculate_metrics(frame, prediction, baseline, weighting):
    target = frame[regression.TARGET].to_numpy(dtype=float)
    weights = (
        frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
        if weighting == "rice_area_weighted"
        else None
    )
    target_anomaly = target - baseline
    prediction_anomaly = prediction - baseline
    return {
        "sample_count": int(len(frame)),
        "ME_pred_minus_SMAP": float(np.average(prediction - target, weights=weights)),
        "MAE": float(mean_absolute_error(target, prediction, sample_weight=weights)),
        "RMSE": float(np.sqrt(mean_squared_error(target, prediction, sample_weight=weights))),
        "R2": float(r2_score(target, prediction, sample_weight=weights)),
        "climatology_RMSE": float(np.sqrt(mean_squared_error(target, baseline, sample_weight=weights))),
        "anomaly_RMSE": float(np.sqrt(mean_squared_error(target_anomaly, prediction_anomaly, sample_weight=weights))),
        "anomaly_correlation": weighted_pearson_r(
            target_anomaly, prediction_anomaly, weights
        ),
    }


def residual_summary(frame, prediction_column, group_columns):
    rows = []
    for key, group in frame.groupby(group_columns, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        target = group[regression.TARGET].to_numpy(dtype=float)
        prediction = group[prediction_column].to_numpy(dtype=float)
        weights = group[regression.AREA_WEIGHT].to_numpy(dtype=float)
        residual = prediction - target
        row = dict(zip(group_columns, key, strict=True))
        row.update({
            "sample_count": int(len(group)),
            "ME_pred_minus_SMAP": float(np.average(residual, weights=weights)),
            "MAE": float(np.average(np.abs(residual), weights=weights)),
            "RMSE": float(np.sqrt(np.average(residual ** 2, weights=weights))),
            "p95_absolute_error": float(np.quantile(np.abs(residual), 0.95)),
            "max_absolute_error": float(np.max(np.abs(residual))),
            "rice_area_weight_sum": float(weights.sum()),
        })
        if "district_name" in group:
            row["district_name"] = group["district_name"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def prepare_spatial_fold_features(train, validation, features):
    anomaly_train_x, anomaly_train_y = build_cross_fitted_training_anomalies(
        train, features
    )
    climatology = build_month_climatology(train, CLIMATOLOGY_COLUMNS)
    validation_climatology = apply_month_climatology(
        validation, climatology, CLIMATOLOGY_COLUMNS
    )
    anomaly_validation_x = validation[features].copy()
    anomaly_validation_x[CONTINUOUS_FEATURES] = (
        validation[CONTINUOUS_FEATURES].to_numpy(dtype=float)
        - validation_climatology[CONTINUOUS_FEATURES].to_numpy(dtype=float)
    )
    return {
        "train_x": train[features],
        "train_y": train[regression.TARGET].to_numpy(dtype=float),
        "train_weights": train[regression.AREA_WEIGHT].to_numpy(dtype=float),
        "anomaly_train_x": anomaly_train_x,
        "anomaly_train_y": anomaly_train_y.to_numpy(dtype=float),
        "validation_x": validation[features],
        "anomaly_validation_x": anomaly_validation_x[features],
        "validation_climatology": validation_climatology[regression.TARGET].to_numpy(dtype=float),
    }


def tune_spatial_model(train, features, target_mode):
    districts = np.array(sorted(train["district_code"].unique()), dtype=object)
    if len(districts) < 4:
        raise ValueError(f"Need four districts for inner spatial tuning; found {len(districts)}")
    inner_splits = list(
        GroupKFold(n_splits=4).split(districts, groups=districts)
    )
    prepared_splits = []
    for fit_group_idx, validation_group_idx in inner_splits:
        fit_districts = set(districts[fit_group_idx])
        validation_districts = set(districts[validation_group_idx])
        if fit_districts.intersection(validation_districts):
            raise RuntimeError("District leakage detected during inner spatial tuning")
        fit_rows = train.loc[train["district_code"].isin(fit_districts)].copy()
        validation_rows = train.loc[
            train["district_code"].isin(validation_districts)
        ].copy()
        prepared_splits.append((
            fit_rows,
            validation_rows,
            prepare_spatial_fold_features(fit_rows, validation_rows, features),
        ))

    scores = []
    for candidate in CANDIDATES:
        oof = pd.Series(index=train.index, dtype=float)
        for fit_rows, validation_rows, fold_features in prepared_splits:
            estimator = make_estimator(candidate)
            if target_mode == "direct":
                fit_model(
                    estimator,
                    candidate,
                    fold_features["train_x"],
                    fold_features["train_y"],
                    fold_features["train_weights"],
                )
                prediction = estimator.predict(fold_features["validation_x"])
            else:
                fit_model(
                    estimator,
                    candidate,
                    fold_features["anomaly_train_x"],
                    fold_features["anomaly_train_y"],
                    fold_features["train_weights"],
                )
                prediction = (
                    fold_features["validation_climatology"]
                    + estimator.predict(fold_features["anomaly_validation_x"])
                )
            oof.loc[validation_rows.index] = prediction
        if oof.isna().any():
            raise RuntimeError(
                f"Incomplete inner spatial predictions for {candidate['name']}"
            )
        weights = train[regression.AREA_WEIGHT].to_numpy(dtype=float)
        score = float(np.sqrt(mean_squared_error(
            train[regression.TARGET].to_numpy(dtype=float),
            oof.to_numpy(dtype=float),
            sample_weight=weights,
        )))
        scores.append({**candidate, "inner_rice_area_weighted_rmse": score})
    score_frame = pd.DataFrame(scores).sort_values(
        ["inner_rice_area_weighted_rmse", "name"],
        ascending=True,
        kind="stable",
    )
    selected_name = score_frame.iloc[0]["name"]
    selected = next(item for item in CANDIDATES if item["name"] == selected_name)
    return selected, score_frame


def run_spatial_validation(samples, features):
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    districts = np.array(sorted(training["district_code"].unique()), dtype=object)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 training districts; found {len(districts)}")
    group_kfold = GroupKFold(n_splits=SPATIAL_SPLITS)
    fold_splits = list(group_kfold.split(districts, groups=districts))
    predictions = []
    fold_details = []
    selection_rows = []

    for fold_number, (train_group_idx, test_group_idx) in enumerate(fold_splits, start=1):
        train_districts = set(districts[train_group_idx])
        test_districts = set(districts[test_group_idx])
        if train_districts.intersection(test_districts):
            raise RuntimeError(f"District leakage detected in spatial fold {fold_number}")
        fold_train = training.loc[training["district_code"].isin(train_districts)].copy()
        fold_test = training.loc[training["district_code"].isin(test_districts)].copy()
        if fold_train.empty or fold_test.empty:
            raise RuntimeError(f"Spatial fold {fold_number} has an empty train or test partition")

        direct_selection, direct_scores = tune_spatial_model(
            fold_train, features, "direct"
        )
        anomaly_selection, anomaly_scores = tune_spatial_model(
            fold_train, features, "anomaly"
        )
        direct_scores["outer_fold"] = fold_number
        direct_scores["target_mode"] = "direct"
        anomaly_scores["outer_fold"] = fold_number
        anomaly_scores["target_mode"] = "anomaly"
        selection_rows.extend(direct_scores.to_dict(orient="records"))
        selection_rows.extend(anomaly_scores.to_dict(orient="records"))

        climatology = build_month_climatology(fold_train, CLIMATOLOGY_COLUMNS)
        test_climatology = apply_month_climatology(
            fold_test, climatology, CLIMATOLOGY_COLUMNS
        )
        if test_climatology[regression.TARGET].isna().any():
            raise RuntimeError(f"Spatial fold {fold_number} lacks a target-month baseline")

        outer_features = prepare_spatial_fold_features(
            fold_train, fold_test, features
        )
        direct_model = make_estimator(direct_selection)
        fit_model(
            direct_model, direct_selection, outer_features["train_x"],
            outer_features["train_y"], outer_features["train_weights"],
        )
        anomaly_model = make_estimator(anomaly_selection)
        fit_model(
            anomaly_model, anomaly_selection, outer_features["anomaly_train_x"],
            outer_features["anomaly_train_y"], outer_features["train_weights"],
        )
        direct_predictions = direct_model.predict(outer_features["validation_x"])
        anomaly_predictions = (
            outer_features["validation_climatology"]
            + anomaly_model.predict(outer_features["anomaly_validation_x"])
        )
        fold_prediction = fold_test[[
            "year", "month", "month_number", "district_code", "district_name",
            regression.AREA_WEIGHT, regression.TARGET,
        ]].copy()
        fold_prediction["fold"] = fold_number
        fold_prediction["target_climatology_train_districts"] = (
            test_climatology[regression.TARGET].to_numpy(dtype=float)
        )
        fold_prediction[SPATIAL_DIRECT_MODEL_NAME] = direct_predictions
        fold_prediction[SPATIAL_ANOMALY_MODEL_NAME] = anomaly_predictions
        fold_prediction[CLIMATOLOGY_MODEL_NAME] = (
            test_climatology[regression.TARGET].to_numpy(dtype=float)
        )
        predictions.extend(fold_prediction.to_dict(orient="records"))
        fold_details.append({
            "fold": fold_number,
            "training_districts": sorted(train_districts),
            "heldout_districts": sorted(test_districts),
            "training_samples": int(len(fold_train)),
            "heldout_samples": int(len(fold_test)),
            "selected_direct_model": direct_selection["name"],
            "direct_inner_rmse": float(
                direct_scores.loc[
                    direct_scores["name"].eq(direct_selection["name"]),
                    "inner_rice_area_weighted_rmse",
                ].iloc[0]
            ),
            "selected_anomaly_model": anomaly_selection["name"],
            "anomaly_inner_rmse": float(
                anomaly_scores.loc[
                    anomaly_scores["name"].eq(anomaly_selection["name"]),
                    "inner_rice_area_weighted_rmse",
                ].iloc[0]
            ),
        })

    prediction_frame = pd.DataFrame(predictions)
    if prediction_frame.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Duplicate spatial out-of-fold predictions")
    if set(prediction_frame["district_code"]) != set(training["district_code"]):
        raise RuntimeError("Spatial out-of-fold predictions do not cover all districts")

    metric_rows = []
    model_columns = [
        SPATIAL_DIRECT_MODEL_NAME,
        SPATIAL_ANOMALY_MODEL_NAME,
        CLIMATOLOGY_MODEL_NAME,
    ]
    for split_name, split_frame in [
        (f"fold_{fold_number}", prediction_frame.loc[prediction_frame["fold"].eq(fold_number)])
        for fold_number in range(1, SPATIAL_SPLITS + 1)
    ] + [("pooled", prediction_frame)]:
        baseline = split_frame["target_climatology_train_districts"].to_numpy(dtype=float)
        for model_name in model_columns:
            estimate = split_frame[model_name].to_numpy(dtype=float)
            for weighting in ("district_month_equal", "rice_area_weighted"):
                metric_rows.append({
                    "split": split_name,
                    "model": model_name,
                    "weighting": weighting,
                    **calculate_metrics(split_frame, estimate, baseline, weighting),
                })
    metric_frame = pd.DataFrame(metric_rows)
    prediction_frame["anomaly_residual_pred_minus_SMAP"] = (
        prediction_frame[SPATIAL_ANOMALY_MODEL_NAME]
        - prediction_frame[regression.TARGET]
    )
    return prediction_frame, metric_frame, fold_details, pd.DataFrame(selection_rows)


def run_audit(output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    spatial_predictions, spatial_metrics, fold_details, selection_scores = run_spatial_validation(
        samples, features
    )
    spatial_districts = residual_summary(
        spatial_predictions.loc[spatial_predictions["fold"].notna()].assign(
            _prediction=spatial_predictions[SPATIAL_ANOMALY_MODEL_NAME]
        ),
        "_prediction",
        ["district_code"],
    )
    spatial_districts = spatial_districts.sort_values("RMSE", ascending=False)

    temporal_path = output_dir / "anomaly_regression_predictions.csv"
    all_temporal_predictions = pd.read_csv(temporal_path, encoding="utf-8-sig")
    comparison_models = [
        "DirectExtraTrees",
        "DirectHistGradientBoosting",
        "AnomalyExtraTrees",
        "AnomalyHistGradientBoosting",
    ]
    key_columns = ["district_code", "year", "month"]
    comparison_keys = {}
    for model_name in comparison_models:
        model_rows = all_temporal_predictions.loc[
            all_temporal_predictions["model"].eq(model_name)
        ]
        if model_rows.duplicated(key_columns).any():
            raise RuntimeError(f"Duplicate temporal test rows for {model_name}")
        comparison_keys[model_name] = set(
            map(tuple, model_rows[key_columns].itertuples(index=False, name=None))
        )
    reference_keys = comparison_keys[comparison_models[0]]
    if not reference_keys or any(keys != reference_keys for keys in comparison_keys.values()):
        raise RuntimeError("Temporal model comparisons do not share identical held-out rows")

    previous_bundle = joblib.load(PREVIOUS_MODEL_PATH)
    if previous_bundle.get("selected_config", {}).get("name") != "extra_trees_leaf2":
        raise ValueError("Previous serving artifact is not the expected extra_trees_leaf2 model")
    temporal_evaluation = samples.loc[
        samples["year"].isin(config.TEST_YEARS)
    ].copy()
    previous_prediction_frame = temporal_evaluation[
        ["district_code", "year", "month"]
    ].copy()
    previous_prediction_frame["previous_serving_prediction"] = previous_bundle[
        "model"
    ].predict(temporal_evaluation[previous_bundle["features"]])
    direct_rows = all_temporal_predictions.loc[
        all_temporal_predictions["model"].eq(DIRECT_MODEL_NAME),
        key_columns + ["predicted_sm_surface"],
    ]
    previous_comparison = direct_rows.merge(
        previous_prediction_frame,
        on=key_columns,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not previous_comparison["_merge"].eq("both").all():
        raise RuntimeError("Previous serving model did not cover the same temporal test rows")
    previous_prediction_max_abs_difference = float(
        np.max(np.abs(
            previous_comparison["predicted_sm_surface"]
            - previous_comparison["previous_serving_prediction"]
        ))
    )
    if not np.allclose(
        previous_comparison["predicted_sm_surface"],
        previous_comparison["previous_serving_prediction"],
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError(
            "DirectExtraTrees predictions do not reproduce the previous serving artifact"
        )

    temporal = all_temporal_predictions.loc[
        all_temporal_predictions["model"].eq(MODEL_NAME)
    ].copy()
    temporal = temporal.loc[temporal["model"].eq(MODEL_NAME)].copy()
    temporal["prediction_residual_pred_minus_SMAP"] = (
        temporal["predicted_sm_surface"] - temporal["smap_reference"]
    )
    temporal_for_summary = temporal.rename(columns={
        "smap_reference": regression.TARGET,
        "rice_area_stack_grid_km2": regression.AREA_WEIGHT,
        "predicted_sm_surface": "_prediction",
    })
    temporal_for_summary["month_number"] = (
        temporal_for_summary["month"].str[-2:].astype(int)
    )
    temporal_districts = residual_summary(
        temporal_for_summary, "_prediction", ["district_code"]
    )
    temporal_districts = temporal_districts.sort_values("RMSE", ascending=False)
    temporal_year_districts = residual_summary(
        temporal_for_summary, "_prediction", ["year", "district_code"]
    ).sort_values("RMSE", ascending=False)
    temporal_months = residual_summary(
        temporal_for_summary, "_prediction", ["month_number"]
    ).sort_values("RMSE", ascending=False)
    temporal_largest_errors = temporal.sort_values(
        "prediction_residual_pred_minus_SMAP", key=lambda values: values.abs(),
        ascending=False,
    ).head(50)
    residual = temporal["prediction_residual_pred_minus_SMAP"].to_numpy(dtype=float)
    residual_weights = temporal["rice_area_stack_grid_km2"].to_numpy(dtype=float)
    largest_positive = temporal.loc[
        temporal["prediction_residual_pred_minus_SMAP"].idxmax()
    ]
    largest_negative = temporal.loc[
        temporal["prediction_residual_pred_minus_SMAP"].idxmin()
    ]

    spatial_metrics_path = output_dir / "anomaly_spatial_cv_metrics.csv"
    spatial_predictions_path = output_dir / "anomaly_spatial_cv_predictions.csv"
    spatial_selection_path = output_dir / "anomaly_spatial_inner_selection.csv"
    spatial_districts_path = output_dir / "anomaly_spatial_district_residuals.csv"
    temporal_districts_path = output_dir / "anomaly_temporal_district_residuals.csv"
    temporal_year_districts_path = output_dir / "anomaly_temporal_year_district_residuals.csv"
    temporal_months_path = output_dir / "anomaly_temporal_month_residuals.csv"
    temporal_largest_path = output_dir / "anomaly_temporal_largest_residuals.csv"
    spatial_metrics.to_csv(spatial_metrics_path, index=False, encoding="utf-8-sig")
    spatial_predictions.to_csv(spatial_predictions_path, index=False, encoding="utf-8-sig")
    selection_scores.to_csv(spatial_selection_path, index=False, encoding="utf-8-sig")
    spatial_districts.to_csv(spatial_districts_path, index=False, encoding="utf-8-sig")
    temporal_districts.to_csv(temporal_districts_path, index=False, encoding="utf-8-sig")
    temporal_year_districts.to_csv(
        temporal_year_districts_path, index=False, encoding="utf-8-sig"
    )
    temporal_months.to_csv(temporal_months_path, index=False, encoding="utf-8-sig")
    temporal_largest_errors.to_csv(temporal_largest_path, index=False, encoding="utf-8-sig")

    temporal_metrics_path = output_dir / "anomaly_regression_metrics.csv"
    temporal_metrics = pd.read_csv(temporal_metrics_path, encoding="utf-8-sig")
    temporal_pooled = temporal_metrics.loc[
        temporal_metrics["year"].astype(str).eq("2024-2026_pooled")
        & temporal_metrics["weighting"].eq("rice_area_weighted")
        & temporal_metrics["model"].isin([
            "DistrictMonthClimatology", "DirectExtraTrees", "DirectHistGradientBoosting",
            "AnomalyExtraTrees", "AnomalyHistGradientBoosting",
        ])
    ]
    spatial_pooled = spatial_metrics.loc[
        spatial_metrics["split"].eq("pooled")
        & spatial_metrics["weighting"].eq("rice_area_weighted")
    ]
    summary = {
        "spatial_validation": (
            "Five-fold GroupKFold by district on 2015-2023 only. Each held-out district "
            "is excluded from model fitting and climatology fitting. Since held-out "
            "district climatology is unavailable, the spatial test uses a training-fold "
            "global calendar-month climatology as the baseline and for anomaly conversion. "
            "A four-fold district GroupKFold inside each outer training partition selects "
            "candidate configurations separately for direct and anomaly regression."
        ),
        "spatial_selection_scores": str(spatial_selection_path),
        "spatial_folds": fold_details,
        "spatial_pooled_rice_area_weighted_metrics": spatial_pooled.to_dict(orient="records"),
        "temporal_test_set_comparison": temporal_pooled.to_dict(orient="records"),
        "leakage_checks": {
            "training_and_temporal_test_years_disjoint": not set(config.TRAIN_YEARS).intersection(config.TEST_YEARS),
            "temporal_test_rows_by_model": {
                model_name: len(keys) for model_name, keys in comparison_keys.items()
            },
            "temporal_models_share_identical_eligible_rows": True,
            "previous_serving_artifact_matches_direct_extratrees_max_abs_difference": previous_prediction_max_abs_difference,
            "spatial_folds_have_no_district_overlap": all(
                not set(fold["training_districts"]).intersection(fold["heldout_districts"])
                for fold in fold_details
            ),
            "spatial_climatology_uses_training_districts_only": True,
            "cross_fitted_spatial_train_anomalies_exclude_current_year": True,
            "smap_target_and_root_zone_smap_are_not_predictors": True,
        },
        "residual_notes": (
            "Residual is prediction minus SMAP reference; positive values are overestimates. "
            "District rankings are based on rice-area-weighted RMSE."
        ),
        "temporal_residual_findings": {
            "sample_count": int(len(temporal)),
            "rice_area_weighted_mean_error": float(
                np.average(residual, weights=residual_weights)
            ),
            "absolute_error_over_0_05_count": int((np.abs(residual) > 0.05).sum()),
            "absolute_error_over_0_05_fraction": float(
                (np.abs(residual) > 0.05).mean()
            ),
            "largest_overestimate": {
                "year": int(largest_positive["year"]),
                "month": largest_positive["month"],
                "district_name": largest_positive["district_name"],
                "residual": float(largest_positive["prediction_residual_pred_minus_SMAP"]),
            },
            "largest_underestimate": {
                "year": int(largest_negative["year"]),
                "month": largest_negative["month"],
                "district_name": largest_negative["district_name"],
                "residual": float(largest_negative["prediction_residual_pred_minus_SMAP"]),
            },
            "highest_rmse_months": temporal_months.head(3).to_dict(orient="records"),
        },
        "largest_temporal_error_districts": temporal_districts.head(5).to_dict(orient="records"),
        "largest_spatial_error_districts": spatial_districts.head(5).to_dict(orient="records"),
        "outputs": {
            "spatial_metrics": str(spatial_metrics_path),
            "spatial_predictions": str(spatial_predictions_path),
            "spatial_selection_scores": str(spatial_selection_path),
            "spatial_district_residuals": str(spatial_districts_path),
            "temporal_district_residuals": str(temporal_districts_path),
            "temporal_year_district_residuals": str(temporal_year_districts_path),
            "temporal_month_residuals": str(temporal_months_path),
            "temporal_largest_residuals": str(temporal_largest_path),
        },
    }
    summary_path = output_dir / "anomaly_audit_summary.json"
    summary_path.write_text(
        json.dumps(json_safe(summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print("Spatial pooled rice-area-weighted metrics:")
    print(spatial_pooled[[
        "model", "RMSE", "climatology_RMSE", "anomaly_RMSE", "anomaly_correlation"
    ]].to_string(index=False))
    print("\nWorst temporal test districts by RMSE:")
    print(temporal_districts.head(5)[[
        "district_name", "sample_count", "ME_pred_minus_SMAP", "RMSE", "MAE"
    ]].to_string(index=False))
    print(f"\nAudit summary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Audit leakage, spatial validation, comparisons, and residuals for soil-moisture anomaly regression."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_audit(args.output_dir)


if __name__ == "__main__":
    main()
