import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

import config
from research.soil_moisture import train_soil_moisture_regression as regression


OUTPUT_DIR = regression.OUTPUT_DIR / "spatial_holdout"
RANDOM_SEED = 20261216
HELDOUT_DISTRICT_COUNT = 5
TRAINING_YEARS = list(config.TRAIN_YEARS)
EVALUATION_YEARS = list(config.TEST_YEARS)


def choose_heldout_districts(district_codes):
    ordered_codes = np.array(sorted(district_codes), dtype=object)
    if len(ordered_codes) <= HELDOUT_DISTRICT_COUNT:
        raise ValueError(f"Need more than {HELDOUT_DISTRICT_COUNT} districts, found {len(ordered_codes)}")
    rng = np.random.default_rng(RANDOM_SEED)
    return sorted(rng.choice(ordered_codes, size=HELDOUT_DISTRICT_COUNT, replace=False).tolist())


def metric_rows_for_split(test, predictions, baseline_predictions, year):
    y_true = test[regression.TARGET].to_numpy(dtype=float)
    weights = test[regression.AREA_WEIGHT].to_numpy(dtype=float)
    rows = []
    for model_name, y_pred in (
        ("HistGradientBoosting", predictions),
        ("TrainingMeanBaseline", baseline_predictions),
    ):
        for weighting in ("district_month_equal", "rice_area_weighted"):
            rows.append(regression.compute_metrics(
                y_true,
                y_pred,
                weights,
                year,
                model_name,
                weighting,
            ))
    return rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    district_codes = samples["district_code"].unique().tolist()
    heldout_codes = choose_heldout_districts(district_codes)

    train = samples.loc[
        samples["year"].isin(TRAINING_YEARS)
        & ~samples["district_code"].isin(heldout_codes)
    ].copy()
    evaluation = samples.loc[
        samples["year"].isin(EVALUATION_YEARS)
        & samples["district_code"].isin(heldout_codes)
    ].copy()
    if train.empty or evaluation.empty:
        raise RuntimeError("Spatial split produced an empty training or evaluation set")
    if set(train["district_code"]).intersection(evaluation["district_code"]):
        raise RuntimeError("Spatial leakage: a held-out district is present in training")
    if set(train["year"]).intersection(evaluation["year"]):
        raise RuntimeError("Temporal leakage: an evaluation year is present in training")
    if set(evaluation["district_code"]) != set(heldout_codes):
        raise RuntimeError("At least one selected district has no eligible held-out samples")

    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=7,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(
        train[features],
        train[regression.TARGET].to_numpy(dtype=float),
        sample_weight=train[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(
        np.zeros((len(train), 1)),
        train[regression.TARGET].to_numpy(dtype=float),
        sample_weight=train[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )

    metrics = []
    predictions_out = []
    for year in EVALUATION_YEARS:
        test = evaluation.loc[evaluation["year"] == year].copy()
        if test.empty:
            raise RuntimeError(f"No eligible spatial-holdout samples for {year}")
        x_test = test[features]
        predicted = model.predict(x_test)
        baseline_predicted = baseline.predict(np.zeros((len(test), 1)))
        metrics.extend(metric_rows_for_split(test, predicted, baseline_predicted, year))
        for position, (_, row) in enumerate(test.iterrows()):
            predictions_out.append({
                "month": row["month"],
                "year": int(row["year"]),
                "district_code": row["district_code"],
                "district_name": row["district_name"],
                "mask_year": int(row["mask_year"]),
                "mask_status": row["mask_status"],
                "rice_area_stack_grid_km2": float(row[regression.AREA_WEIGHT]),
                "smap_reference_sm_surface": float(row[regression.TARGET]),
                "predicted_sm_surface": float(predicted[position]),
                "prediction_error_pred_minus_smap": float(predicted[position] - row[regression.TARGET]),
                "training_mean_baseline": float(baseline_predicted[position]),
                "ndvi_missing": bool(row["ndvi_rice_weighted_mean"] != row["ndvi_rice_weighted_mean"]),
                "evaluation_note": (
                    "partial_2026; coverage checks applied"
                    if year == 2026
                    else "spatial_holdout; 2024 fixed rice mask"
                    if year == 2025
                    else "spatial_holdout"
                ),
            })

    metrics_path = OUTPUT_DIR / "spatial_holdout_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    predictions_path = OUTPUT_DIR / "spatial_holdout_predictions.csv"
    with predictions_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(predictions_out[0]))
        writer.writeheader()
        writer.writerows(predictions_out)

    model_path = OUTPUT_DIR / "spatial_holdout_model.joblib"
    joblib.dump({
        "model": model,
        "features": features,
        "target": regression.TARGET,
        "training_years": TRAINING_YEARS,
        "training_district_codes": sorted(train["district_code"].unique().tolist()),
        "heldout_district_codes": heldout_codes,
        "random_seed": RANDOM_SEED,
        "description": "Spatial holdout SMAP surface-soil-moisture regression; SMAP is a satellite reference, not field validation.",
    }, model_path)

    summary = {
        "split_type": "single fixed spatial holdout",
        "random_seed": RANDOM_SEED,
        "heldout_district_count": len(heldout_codes),
        "heldout_districts": [
            {
                "district_code": code,
                "district_name": str(samples.loc[samples["district_code"] == code, "district_name"].iloc[0]),
            }
            for code in heldout_codes
        ],
        "training_years": TRAINING_YEARS,
        "evaluation_years": EVALUATION_YEARS,
        "training_samples": int(len(train)),
        "training_district_count": int(train["district_code"].nunique()),
        "evaluation_samples_by_year": {
            str(year): int((evaluation["year"] == year).sum()) for year in EVALUATION_YEARS
        },
        "features": features,
        "target": regression.TARGET,
        "target_interpretation": "SMAP satellite reference, not field measurements",
        "district_overlap_train_test": sorted(set(train["district_code"]).intersection(evaluation["district_code"])),
        "year_overlap_train_test": sorted(set(train["year"]).intersection(evaluation["year"])),
        "limitations": [
            "Single randomly selected five-district holdout; results depend on the selected districts.",
            "Temporal evaluation years are separate from training years, so this tests transfer to new districts and later years together.",
            "The same 2024 fixed rice mask is used for held-out districts in 2025-2026.",
            "2026 contains incomplete-year data; coverage filters exclude incomplete months.",
            "SMAP is a coarse satellite-model reference, not independent field validation.",
        ],
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(predictions_path),
            "model": str(model_path),
        },
    }
    summary_path = OUTPUT_DIR / "spatial_holdout_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Held-out districts ({len(heldout_codes)}):")
    for district in summary["heldout_districts"]:
        print(f"  {district['district_name']} ({district['district_code']})")
    print(f"Training: {len(train)} samples from {train['district_code'].nunique()} other districts, {TRAINING_YEARS}")
    print("Held-out samples by year:", summary["evaluation_samples_by_year"])
    print("Train/test district overlap:", summary["district_overlap_train_test"])
    print("Train/test year overlap:", summary["year_overlap_train_test"])
    for row in metrics:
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
