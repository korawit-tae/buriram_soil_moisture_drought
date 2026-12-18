import argparse
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

import config
from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.audit_soil_moisture_anomaly import (
    prepare_spatial_fold_features,
)
from research.soil_moisture.benchmark_climatology_baseline import weighted_pearson_r
from research.soil_moisture.benchmark_soil_moisture_models_spatial import (
    CANDIDATES,
    fit_model,
    make_estimator,
)


ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_PATH = ROOT / "01_boundaries" / "buriram_district_boundaries.geojson"
OUTPUT_DIR = (
    regression.OUTPUT_DIR
    / "anomaly_regression"
    / "spatial_feature_experiments"
)
SPATIAL_BLOCK_COUNT = 5
SPATIAL_BLOCK_SEED = 42
PERMUTATION_REPEATS = 10
SPATIAL_FEATURES = ["spatial_easting_100km", "spatial_northing_100km"]
FEATURE_GROUPS = {
    "NDVI": ["ndvi_rice_weighted_mean"],
    "NDMI": ["ndmi_rice_weighted_mean"],
    "Rainfall windows": [
        "rainfall_30d_mm_rice_weighted_mean",
        "rainfall_60d_mm_rice_weighted_mean",
        "rainfall_90d_mm_rice_weighted_mean",
    ],
    "Sentinel-1": [
        "s1_vv_db_rice_weighted_mean",
        "s1_vh_db_rice_weighted_mean",
        "s1_vv_vh_linear_ratio_rice_weighted_mean",
    ],
    "Other vegetation indices": [
        "evi_rice_weighted_mean",
        "lswi_rice_weighted_mean",
    ],
    "Temperature": [
        "temperature_c_mean_rice_weighted_mean",
        "temperature_c_max_rice_weighted_mean",
        "soil_temperature_c_level1_rice_weighted_mean",
    ],
    "Evaporation": [
        "potential_evaporation_mm_rice_weighted_mean",
        "total_evaporation_mm_rice_weighted_mean",
    ],
    "Spatial coordinates": SPATIAL_FEATURES,
}


def build_spatial_blocks(boundary_path=BOUNDARY_PATH, n_blocks=SPATIAL_BLOCK_COUNT):
    boundaries = gpd.read_file(boundary_path)
    if "shapeName" not in boundaries or boundaries["shapeName"].duplicated().any():
        raise ValueError("District boundaries must have unique shapeName identifiers")
    projected = boundaries.to_crs("EPSG:32648")
    centroids = projected.geometry.centroid
    coordinates = np.column_stack(
        [centroids.x.to_numpy(dtype=float), centroids.y.to_numpy(dtype=float)]
    )
    cluster_ids = KMeans(
        n_clusters=n_blocks,
        random_state=SPATIAL_BLOCK_SEED,
        n_init=20,
    ).fit_predict(coordinates)
    assert_contiguous_groups(projected.geometry.tolist(), cluster_ids)

    block_centroids = {
        int(cluster): coordinates[cluster_ids == cluster].mean(axis=0)
        for cluster in np.unique(cluster_ids)
    }
    ordered_clusters = sorted(
        block_centroids,
        key=lambda cluster: (
            -block_centroids[cluster][1],
            block_centroids[cluster][0],
        ),
    )
    block_names = {
        cluster: f"block_{position}"
        for position, cluster in enumerate(ordered_clusters, start=1)
    }
    metadata = pd.DataFrame({
        "district_name": boundaries["shapeName"].astype(str),
        "spatial_block": [block_names[int(cluster)] for cluster in cluster_ids],
        "spatial_easting_100km": coordinates[:, 0] / 100_000,
        "spatial_northing_100km": coordinates[:, 1] / 100_000,
    })
    return metadata


def assert_contiguous_groups(geometries, groups):
    if len(geometries) != len(groups):
        raise ValueError("Each district geometry must have exactly one spatial group")
    adjacency = [set() for _ in geometries]
    for left in range(len(geometries)):
        for right in range(left + 1, len(geometries)):
            if geometries[left].touches(geometries[right]):
                adjacency[left].add(right)
                adjacency[right].add(left)
    labels = np.asarray(groups)
    for label in np.unique(labels):
        members = set(np.flatnonzero(labels == label).tolist())
        if not members:
            raise ValueError(f"Spatial block {label!r} is empty")
        visited = set()
        frontier = [next(iter(members))]
        while frontier:
            current = frontier.pop()
            if current in visited:
                continue
            visited.add(current)
            frontier.extend((adjacency[current] & members) - visited)
        if visited != members:
            raise ValueError(f"Spatial block {label!r} is not geographically contiguous")


def permute_within_calendar_month(frame, columns, month_numbers, random_state):
    rng = np.random.default_rng(random_state)
    permuted = frame.copy()
    month_values = np.asarray(month_numbers)
    for month in np.unique(month_values):
        positions = np.flatnonzero(month_values == month)
        source_positions = rng.permutation(positions)
        permuted.iloc[positions, permuted.columns.get_indexer(columns)] = (
            frame.iloc[source_positions][columns].to_numpy()
        )
    return permuted


def score_predictions(frame, prediction, baseline, model_name, split):
    target = frame[regression.TARGET].to_numpy(dtype=float)
    weights = frame[regression.AREA_WEIGHT].to_numpy(dtype=float)
    target_anomaly = target - baseline
    prediction_anomaly = prediction - baseline
    rows = []
    for weighting in ("district_month_equal", "rice_area_weighted"):
        selected_weights = None if weighting == "district_month_equal" else weights
        rows.append({
            "split": split,
            "model": model_name,
            "weighting": weighting,
            "sample_count": int(len(frame)),
            "ME_pred_minus_SMAP": float(
                np.average(prediction - target, weights=selected_weights)
            ),
            "MAE": float(
                mean_absolute_error(target, prediction, sample_weight=selected_weights)
            ),
            "RMSE": float(np.sqrt(mean_squared_error(
                target, prediction, sample_weight=selected_weights
            ))),
            "R2": float(r2_score(
                target, prediction, sample_weight=selected_weights
            )),
            "anomaly_correlation": weighted_pearson_r(
                target_anomaly, prediction_anomaly, selected_weights
            ),
        })
    return rows


def run_experiments(
    input_path=regression.INPUT,
    boundary_path=BOUNDARY_PATH,
    output_dir=OUTPUT_DIR,
    permutation_repeats=PERMUTATION_REPEATS,
):
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be at least one")
    output_dir.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples(input_path)
    spatial_metadata = build_spatial_blocks(boundary_path)
    if set(samples["district_name"]) != set(spatial_metadata["district_name"]):
        raise ValueError("District sample names do not match district boundary names")
    samples = samples.merge(
        spatial_metadata, on="district_name", how="left", validate="many_to_one"
    )
    if samples[["spatial_block", *SPATIAL_FEATURES]].isna().any(axis=None):
        raise ValueError("Some samples do not have spatial metadata")

    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    if set(training["year"].unique()) != set(config.TRAIN_YEARS):
        raise ValueError("Spatial experiment does not contain all configured training years")
    if training["spatial_block"].nunique() != SPATIAL_BLOCK_COUNT:
        raise ValueError("Spatial block construction did not produce the configured block count")
    candidate = next(
        item for item in CANDIDATES if item["name"] == "extra_trees_leaf2"
    )
    base_features = list(features)
    augmented_features = [*features, *SPATIAL_FEATURES]
    splitter = GroupKFold(n_splits=SPATIAL_BLOCK_COUNT)
    prediction_records = []
    metric_records = []
    permutation_records = []
    fold_records = []

    for fold_number, (train_positions, validation_positions) in enumerate(
        splitter.split(training, groups=training["spatial_block"]),
        start=1,
    ):
        fold_train = training.iloc[train_positions].copy()
        fold_validation = training.iloc[validation_positions].copy()
        train_districts = set(fold_train["district_name"])
        heldout_districts = set(fold_validation["district_name"])
        if train_districts.intersection(heldout_districts):
            raise RuntimeError(f"District leakage detected in spatial block fold {fold_number}")
        heldout_blocks = sorted(fold_validation["spatial_block"].unique())
        if len(heldout_blocks) != 1:
            raise RuntimeError(f"Expected one held-out block in fold {fold_number}")
        heldout_block = heldout_blocks[0]

        prepared = prepare_spatial_fold_features(
            fold_train, fold_validation, augmented_features
        )
        base_columns = base_features
        augmented_columns = augmented_features
        fold_models = {}

        direct_model = make_estimator(candidate)
        fit_model(
            direct_model,
            candidate,
            prepared["train_x"][base_columns],
            prepared["train_y"],
            prepared["train_weights"],
        )
        fold_models["DirectExtraTrees"] = direct_model.predict(
            prepared["validation_x"][base_columns]
        )

        anomaly_model = make_estimator(candidate)
        fit_model(
            anomaly_model,
            candidate,
            prepared["anomaly_train_x"][base_columns],
            prepared["anomaly_train_y"],
            prepared["train_weights"],
        )
        base_anomaly_prediction = (
            prepared["validation_climatology"]
            + anomaly_model.predict(prepared["anomaly_validation_x"][base_columns])
        )
        fold_models["AnomalyExtraTrees"] = base_anomaly_prediction

        spatial_anomaly_model = make_estimator(candidate)
        fit_model(
            spatial_anomaly_model,
            candidate,
            prepared["anomaly_train_x"][augmented_columns],
            prepared["anomaly_train_y"],
            prepared["train_weights"],
        )
        spatial_validation_x = prepared["anomaly_validation_x"][augmented_columns]
        spatial_prediction = (
            prepared["validation_climatology"]
            + spatial_anomaly_model.predict(spatial_validation_x)
        )
        fold_models["AnomalyExtraTrees+Centroid"] = spatial_prediction
        fold_baseline = prepared["validation_climatology"]

        validation_output = fold_validation[[
            "year", "month", "month_number", "district_code", "district_name",
            regression.AREA_WEIGHT, regression.TARGET, "spatial_block",
        ]].copy()
        validation_output["outer_fold"] = fold_number
        validation_output["target_climatology_train_only"] = fold_baseline
        for model_name, prediction in fold_models.items():
            validation_output[model_name] = prediction
            metric_records.extend(score_predictions(
                fold_validation, prediction, fold_baseline, model_name,
                f"fold_{fold_number}",
            ))
        prediction_records.extend(validation_output.to_dict(orient="records"))

        observed_anomaly = (
            fold_validation[regression.TARGET].to_numpy(dtype=float) - fold_baseline
        )
        sample_weights = fold_validation[regression.AREA_WEIGHT].to_numpy(dtype=float)
        baseline_rmse = float(np.sqrt(mean_squared_error(
            observed_anomaly,
            spatial_prediction - fold_baseline,
            sample_weight=sample_weights,
        )))
        baseline_correlation = weighted_pearson_r(
            observed_anomaly,
            spatial_prediction - fold_baseline,
            sample_weights,
        )
        month_numbers = fold_validation["month_number"].to_numpy(dtype=int)
        for group_number, (group_name, columns) in enumerate(FEATURE_GROUPS.items()):
            for repeat in range(permutation_repeats):
                permuted = permute_within_calendar_month(
                    spatial_validation_x,
                    columns,
                    month_numbers,
                    random_state=SPATIAL_BLOCK_SEED + fold_number * 1000 + group_number * 100 + repeat,
                )
                permuted_prediction = (
                    fold_baseline + spatial_anomaly_model.predict(permuted)
                )
                permuted_anomaly = permuted_prediction - fold_baseline
                permuted_rmse = float(np.sqrt(mean_squared_error(
                    observed_anomaly, permuted_anomaly, sample_weight=sample_weights
                )))
                permuted_correlation = weighted_pearson_r(
                    observed_anomaly, permuted_anomaly, sample_weights
                )
                permutation_records.append({
                    "outer_fold": fold_number,
                    "heldout_block": heldout_block,
                    "feature_group": group_name,
                    "repeat": repeat + 1,
                    "sample_count": int(len(fold_validation)),
                    "baseline_anomaly_rmse": baseline_rmse,
                    "permuted_anomaly_rmse": permuted_rmse,
                    "delta_anomaly_rmse": permuted_rmse - baseline_rmse,
                    "baseline_anomaly_correlation": baseline_correlation,
                    "permuted_anomaly_correlation": permuted_correlation,
                    "delta_anomaly_correlation": (
                        baseline_correlation - permuted_correlation
                    ),
                })

        fold_records.append({
            "outer_fold": fold_number,
            "heldout_block": heldout_block,
            "heldout_districts": sorted(heldout_districts),
            "training_district_count": int(len(train_districts)),
            "heldout_district_count": int(len(heldout_districts)),
            "training_sample_count": int(len(fold_train)),
            "heldout_sample_count": int(len(fold_validation)),
        })

    prediction_frame = pd.DataFrame(prediction_records)
    if prediction_frame.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Spatial block predictions contain duplicate district-month rows")
    if set(prediction_frame["district_name"]) != set(training["district_name"]):
        raise RuntimeError("Spatial block predictions do not cover every training district")
    pooled_baseline = prediction_frame["target_climatology_train_only"].to_numpy(dtype=float)
    for model_name in (
        "DirectExtraTrees",
        "AnomalyExtraTrees",
        "AnomalyExtraTrees+Centroid",
    ):
        metric_records.extend(score_predictions(
            prediction_frame,
            prediction_frame[model_name].to_numpy(dtype=float),
            pooled_baseline,
            model_name,
            "pooled",
        ))

    metrics_frame = pd.DataFrame(metric_records)
    permutation_frame = pd.DataFrame(permutation_records)
    importance_summary = (
        permutation_frame.groupby("feature_group", sort=False)
        .agg(
            mean_delta_anomaly_rmse=("delta_anomaly_rmse", "mean"),
            std_delta_anomaly_rmse=("delta_anomaly_rmse", "std"),
            mean_delta_anomaly_correlation=("delta_anomaly_correlation", "mean"),
            mean_permuted_anomaly_rmse=("permuted_anomaly_rmse", "mean"),
            folds=("outer_fold", "nunique"),
            permutation_runs=("repeat", "count"),
        )
        .reset_index()
        .sort_values("mean_delta_anomaly_rmse", ascending=False)
    )
    metadata_path = output_dir / "contiguous_district_blocks.csv"
    metrics_path = output_dir / "spatial_block_metrics.csv"
    predictions_path = output_dir / "spatial_block_oof_predictions.csv"
    permutation_path = output_dir / "spatial_block_permutation_importance.csv"
    importance_path = output_dir / "spatial_block_permutation_summary.csv"
    summary_path = output_dir / "spatial_feature_experiment_summary.json"
    spatial_metadata.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    permutation_frame.to_csv(permutation_path, index=False, encoding="utf-8-sig")
    importance_summary.to_csv(importance_path, index=False, encoding="utf-8-sig")

    pooled_metrics = metrics_frame.loc[
        metrics_frame["split"].eq("pooled")
        & metrics_frame["weighting"].eq("rice_area_weighted")
    ].to_dict(orient="records")
    summary = {
        "evaluation": (
            "Five-fold spatial-block GroupKFold using 2015-2023 only. District polygons "
            "were clustered by projected centroids into contiguous blocks; the source "
            "training data are district-month aggregates and contain no SMAP cell IDs, "
            "so this is not cell-level validation."
        ),
        "spatial_feature_definition": (
            "Projected EPSG:32648 district centroid easting/northing divided by 100,000, "
            "added only to the anomaly ExtraTrees configuration."
        ),
        "training_years": list(config.TRAIN_YEARS),
        "block_seed": SPATIAL_BLOCK_SEED,
        "block_count": SPATIAL_BLOCK_COUNT,
        "model_configuration": candidate,
        "folds": fold_records,
        "pooled_rice_area_weighted_metrics": pooled_metrics,
        "permutation_importance": {
            "method": (
                "Feature-family permutation on held-out spatial blocks, stratified by "
                "calendar month. Each family's columns share the same row permutation. "
                "Positive delta RMSE indicates predictive signal; correlated inputs can "
                "share or mask importance."
            ),
            "repeats_per_fold": permutation_repeats,
            "ranking": importance_summary.to_dict(orient="records"),
        },
        "outputs": {
            "district_blocks": str(metadata_path),
            "metrics": str(metrics_path),
            "predictions": str(predictions_path),
            "permutation_runs": str(permutation_path),
            "permutation_summary": str(importance_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Pooled rice-area-weighted contiguous-block metrics:")
    print(metrics_frame.loc[
        metrics_frame["split"].eq("pooled")
        & metrics_frame["weighting"].eq("rice_area_weighted"),
        ["model", "RMSE", "MAE", "ME_pred_minus_SMAP", "anomaly_correlation"],
    ].to_string(index=False))
    print("\nPermutation importance by feature group (positive delta RMSE = useful signal):")
    print(importance_summary.to_string(index=False))
    print(f"\nSummary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate anomaly regression on contiguous spatial blocks and measure grouped permutation importance."
    )
    parser.add_argument("--input", type=Path, default=regression.INPUT)
    parser.add_argument("--boundaries", type=Path, default=BOUNDARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--permutation-repeats", type=int, default=PERMUTATION_REPEATS)
    args = parser.parse_args()
    run_experiments(
        input_path=args.input,
        boundary_path=args.boundaries,
        output_dir=args.output_dir,
        permutation_repeats=args.permutation_repeats,
    )


if __name__ == "__main__":
    main()
