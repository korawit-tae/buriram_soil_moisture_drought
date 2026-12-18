import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import config
from research.soil_moisture import train_soil_moisture_regression as regression


OUTPUT_DIR = regression.OUTPUT_DIR / "spatial_cross_validation"
N_SPLITS = 5
TRAINING_YEARS = list(config.TRAIN_YEARS)
EVALUATION_YEARS = list(config.TEST_YEARS)


def new_model():
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=7,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


def append_metrics(rows, test, predictions, baseline_predictions, year, fold):
    y_true = test[regression.TARGET].to_numpy(dtype=float)
    weights = test[regression.AREA_WEIGHT].to_numpy(dtype=float)
    for model_name, y_pred in (
        ("HistGradientBoosting", predictions),
        ("TrainingMeanBaseline", baseline_predictions),
    ):
        for weighting in ("district_month_equal", "rice_area_weighted"):
            record = regression.compute_metrics(
                y_true,
                y_pred,
                weights,
                year,
                model_name,
                weighting,
            )
            record["fold"] = fold
            rows.append(record)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    training_pool = samples.loc[samples["year"].isin(TRAINING_YEARS)].copy()
    evaluation_pool = samples.loc[samples["year"].isin(EVALUATION_YEARS)].copy()
    districts = np.array(sorted(samples["district_code"].unique()), dtype=object)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 districts after excluding unallocated boundary, found {len(districts)}")
    if len(districts) < N_SPLITS:
        raise ValueError(f"Need at least {N_SPLITS} districts for GroupKFold")

    splitter = GroupKFold(n_splits=N_SPLITS)
    split_groups = list(splitter.split(districts, groups=districts))
    metric_rows = []
    prediction_rows = []
    tested_districts = []
    per_fold_districts = {}

    for fold_number, (train_group_idx, test_group_idx) in enumerate(split_groups, start=1):
        train_districts = districts[train_group_idx].tolist()
        test_districts = districts[test_group_idx].tolist()
        per_fold_districts[str(fold_number)] = test_districts
        tested_districts.extend(test_districts)

        train = training_pool.loc[training_pool["district_code"].isin(train_districts)].copy()
        if train.empty:
            raise RuntimeError(f"Fold {fold_number} has no training samples")
        if set(train["district_code"]).intersection(test_districts):
            raise RuntimeError(f"District leakage in fold {fold_number}")

        model = new_model()
        model.fit(
            train[features],
            train[regression.TARGET].to_numpy(dtype=float),
            sample_weight=train[regression.AREA_WEIGHT].to_numpy(dtype=float),
        )
        train_mean = float(np.average(
            train[regression.TARGET].to_numpy(dtype=float),
            weights=train[regression.AREA_WEIGHT].to_numpy(dtype=float),
        ))

        for year in EVALUATION_YEARS:
            test = evaluation_pool.loc[
                (evaluation_pool["year"] == year)
                & evaluation_pool["district_code"].isin(test_districts)
            ].copy()
            if test.empty:
                raise RuntimeError(f"Fold {fold_number} has no eligible test samples for {year}")
            predictions = model.predict(test[features])
            baseline_predictions = np.full(len(test), train_mean, dtype=float)
            append_metrics(metric_rows, test, predictions, baseline_predictions, year, fold_number)

            for position, (_, row) in enumerate(test.iterrows()):
                prediction_rows.append({
                    "fold": fold_number,
                    "month": row["month"],
                    "year": int(row["year"]),
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "mask_year": int(row["mask_year"]),
                    "mask_status": row["mask_status"],
                    "rice_area_stack_grid_km2": float(row[regression.AREA_WEIGHT]),
                    "smap_reference_sm_surface": float(row[regression.TARGET]),
                    "predicted_sm_surface": float(predictions[position]),
                    "prediction_error_pred_minus_smap": float(predictions[position] - row[regression.TARGET]),
                    "training_mean_baseline": train_mean,
                })

        print(
            f"Fold {fold_number}/{N_SPLITS}: train districts={len(train_districts)}, "
            f"held-out districts={len(test_districts)}, train samples={len(train)}",
            flush=True,
        )

    if sorted(tested_districts) != sorted(districts.tolist()):
        raise RuntimeError("The five spatial folds did not test each district exactly once")

    predictions_frame = pd.DataFrame(prediction_rows)
    for year in EVALUATION_YEARS:
        year_predictions = predictions_frame.loc[predictions_frame["year"] == year]
        if (year_predictions.groupby("district_code")["fold"].nunique() > 1).any():
            raise RuntimeError(f"A district was tested in multiple folds during {year}")
        pooled_test = year_predictions.rename(columns={
            "smap_reference_sm_surface": regression.TARGET,
            "rice_area_stack_grid_km2": regression.AREA_WEIGHT,
        })
        for fold in ["all"]:
            append_metrics(
                metric_rows,
                pooled_test,
                year_predictions["predicted_sm_surface"].to_numpy(dtype=float),
                year_predictions["training_mean_baseline"].to_numpy(dtype=float),
                year,
                fold,
            )

    metrics_path = OUTPUT_DIR / "spatial_cross_validation_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    predictions_path = OUTPUT_DIR / "spatial_cross_validation_predictions.csv"
    predictions_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    summary = {
        "split_type": "5-fold GroupKFold by district",
        "fold_count": N_SPLITS,
        "district_count": int(len(districts)),
        "districts_tested_exactly_once": True,
        "fold_heldout_district_codes": per_fold_districts,
        "training_years": TRAINING_YEARS,
        "evaluation_years": EVALUATION_YEARS,
        "evaluation_samples_by_year": {
            str(year): int((predictions_frame["year"] == year).sum())
            for year in EVALUATION_YEARS
        },
        "training_districts_per_fold": {
            str(fold): int(len(districts) - len(test_codes))
            for fold, test_codes in per_fold_districts.items()
        },
        "features": features,
        "target": regression.TARGET,
        "target_interpretation": "SMAP satellite reference, not field measurements",
        "aggregation": "All-fold metrics pool out-of-fold predictions; each district appears in test exactly once.",
        "limitations": [
            "This single five-fold partition jointly tests new districts and later years.",
            "The same 2024 fixed rice mask is used for 2025-2026.",
            "2026 contains incomplete-year data; coverage filters exclude incomplete months.",
            "SMAP is a coarse satellite-model reference, not independent field validation.",
        ],
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(predictions_path),
        },
    }
    summary_path = OUTPUT_DIR / "spatial_cross_validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("All-fold results are calculated from out-of-fold predictions; each district is held out once.")
    for row in metric_rows:
        if row["fold"] == "all":
            print(
                f"{row['split_year']} {row['model']} {row['metric_weighting']}: "
                f"n={row['n_district_months']}, ME={row['ME_pred_minus_SMAP']:.5f}, "
                f"MAE={row['MAE']:.5f}, RMSE={row['RMSE']:.5f}, R2={row['R2']:.4f}"
            )
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
