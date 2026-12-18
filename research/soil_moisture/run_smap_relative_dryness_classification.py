import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

import config
from research.soil_moisture import train_soil_moisture_regression as regression


OUTPUT_DIR = regression.OUTPUT_DIR / "relative_dryness_classification"
N_SPLITS = 5
TRAINING_YEARS = list(config.TRAIN_YEARS)
EVALUATION_YEARS = list(config.TEST_YEARS)
CLASSES = [0, 1, 2]
CLASS_NAMES = {
    0: "normal_or_wetter",
    1: "moderately_dry_relative",
    2: "very_dry_relative",
}
LOWER_QUANTILE = 0.20
UPPER_QUANTILE = 0.40


def new_model():
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=7,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


def derive_monthly_thresholds(train):
    thresholds = {}
    for month_number in range(1, 13):
        values = train.loc[train["month_number"] == month_number, regression.TARGET].to_numpy(dtype=float)
        if values.size < 20:
            raise ValueError(f"Not enough training targets for calendar month {month_number}: {values.size}")
        lower, upper = np.quantile(values, [LOWER_QUANTILE, UPPER_QUANTILE])
        if not lower < upper:
            raise ValueError(f"Degenerate class thresholds for month {month_number}: {lower}, {upper}")
        thresholds[month_number] = (float(lower), float(upper), int(values.size))
    return thresholds


def assign_relative_dryness(values, month_numbers, thresholds):
    labels = np.empty(len(values), dtype=np.int8)
    for month_number in range(1, 13):
        selected = np.asarray(month_numbers) == month_number
        lower, upper, _ = thresholds[month_number]
        month_values = np.asarray(values)[selected]
        labels[selected] = np.where(month_values < lower, 2, np.where(month_values < upper, 1, 0))
    return labels


def metric_records(y_true, y_pred, weights, year, fold, model_name):
    records = []
    for weighting in ("district_month_equal", "rice_area_weighted"):
        sample_weights = None if weighting == "district_month_equal" else weights
        accuracy = accuracy_score(y_true, y_pred, sample_weight=sample_weights)
        precision, recall, f1, supports = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            average=None,
            sample_weight=sample_weights,
            zero_division=0,
        )
        macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            sample_weight=sample_weights,
            zero_division=0,
        )
        weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            average="weighted",
            sample_weight=sample_weights,
            zero_division=0,
        )
        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASSES,
            sample_weight=sample_weights,
        )
        record = {
            "split_year": year,
            "fold": fold,
            "model": model_name,
            "metric_weighting": weighting,
            "n_district_months": int(len(y_true)),
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_precision),
            "weighted_recall": float(weighted_recall),
            "weighted_f1": float(weighted_f1),
        }
        for class_index, class_id in enumerate(CLASSES):
            prefix = f"class_{class_id}_{CLASS_NAMES[class_id]}"
            record[f"{prefix}_precision"] = float(precision[class_index])
            record[f"{prefix}_recall"] = float(recall[class_index])
            record[f"{prefix}_f1"] = float(f1[class_index])
            record[f"{prefix}_support"] = float(supports[class_index])
        for true_index, true_class in enumerate(CLASSES):
            for pred_index, pred_class in enumerate(CLASSES):
                record[f"cm_true_{true_class}_pred_{pred_class}"] = float(matrix[true_index, pred_index])
        records.append(record)
    return records


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    samples = samples.copy()
    samples["month_number"] = samples["month"].str[-2:].astype(int)
    training_pool = samples.loc[samples["year"].isin(TRAINING_YEARS)].copy()
    evaluation_pool = samples.loc[samples["year"].isin(EVALUATION_YEARS)].copy()
    districts = np.array(sorted(samples["district_code"].unique()), dtype=object)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 districts, found {len(districts)}")

    split_groups = list(GroupKFold(n_splits=N_SPLITS).split(districts, groups=districts))
    metric_rows = []
    prediction_rows = []
    fold_details = {}
    tested_districts = []

    for fold_number, (train_group_idx, test_group_idx) in enumerate(split_groups, start=1):
        train_districts = districts[train_group_idx].tolist()
        test_districts = districts[test_group_idx].tolist()
        tested_districts.extend(test_districts)
        train = training_pool.loc[training_pool["district_code"].isin(train_districts)].copy()
        if set(train["district_code"]).intersection(test_districts):
            raise RuntimeError(f"District leakage in fold {fold_number}")
        if train.empty:
            raise RuntimeError(f"Empty training split in fold {fold_number}")

        thresholds = derive_monthly_thresholds(train)
        train["relative_dryness_class"] = assign_relative_dryness(
            train[regression.TARGET].to_numpy(dtype=float),
            train["month_number"].to_numpy(),
            thresholds,
        )
        if set(np.unique(train["relative_dryness_class"])) != set(CLASSES):
            raise RuntimeError(f"Fold {fold_number} does not contain every training class")

        model = new_model()
        training_labels = train["relative_dryness_class"].to_numpy(dtype=int)
        training_weights = train[regression.AREA_WEIGHT].to_numpy(dtype=float)
        model.fit(
            train[features],
            training_labels,
            sample_weight=training_weights,
        )
        weighted_class_counts = np.bincount(training_labels, weights=training_weights, minlength=len(CLASSES))
        majority_class = int(np.argmax(weighted_class_counts))
        fold_details[str(fold_number)] = {
            "heldout_district_codes": test_districts,
            "training_district_count": len(train_districts),
            "training_samples": int(len(train)),
            "monthly_smap_thresholds": {
                str(month): {
                    "lower_p20": thresholds[month][0],
                    "upper_p40": thresholds[month][1],
                    "training_target_count": thresholds[month][2],
                }
                for month in range(1, 13)
            },
        }

        for year in EVALUATION_YEARS:
            test = evaluation_pool.loc[
                (evaluation_pool["year"] == year)
                & evaluation_pool["district_code"].isin(test_districts)
            ].copy()
            if test.empty:
                raise RuntimeError(f"No eligible samples for fold {fold_number}, year {year}")
            y_true = assign_relative_dryness(
                test[regression.TARGET].to_numpy(dtype=float),
                test["month_number"].to_numpy(),
                thresholds,
            ).astype(int)
            y_pred = model.predict(test[features]).astype(int)
            y_baseline = np.full(len(test), majority_class, dtype=int)
            weights = test[regression.AREA_WEIGHT].to_numpy(dtype=float)
            metric_rows.extend(metric_records(y_true, y_pred, weights, year, fold_number, "HistGradientBoosting"))
            metric_rows.extend(metric_records(y_true, y_baseline, weights, year, fold_number, "TrainingMajorityBaseline"))

            for position, (_, row) in enumerate(test.iterrows()):
                lower, upper, _ = thresholds[int(row["month_number"])]
                prediction_rows.append({
                    "fold": fold_number,
                    "month": row["month"],
                    "year": int(row["year"]),
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "mask_year": int(row["mask_year"]),
                    "mask_status": row["mask_status"],
                    "smap_reference_sm_surface": float(row[regression.TARGET]),
                    "training_month_p20_threshold": lower,
                    "training_month_p40_threshold": upper,
                    "reference_relative_dryness_class": int(y_true[position]),
                    "reference_relative_dryness_name": CLASS_NAMES[int(y_true[position])],
                    "predicted_relative_dryness_class": int(y_pred[position]),
                    "predicted_relative_dryness_name": CLASS_NAMES[int(y_pred[position])],
                    "majority_baseline_class": majority_class,
                    "majority_baseline_name": CLASS_NAMES[majority_class],
                    "prediction_correct": bool(y_pred[position] == y_true[position]),
                    "rice_area_stack_grid_km2": float(row[regression.AREA_WEIGHT]),
                    "evaluation_note": (
                        "partial_2026; coverage checks applied"
                        if year == 2026
                        else "fixed_reference_2024_mask"
                        if year == 2025
                        else "annual_rice_mask"
                    ),
                })

        print(f"Fold {fold_number}/{N_SPLITS} complete; held-out districts={len(test_districts)}", flush=True)

    if sorted(tested_districts) != sorted(districts.tolist()):
        raise RuntimeError("Not every district was held out exactly once")

    prediction_frame = pd.DataFrame(prediction_rows)
    for year in EVALUATION_YEARS:
        year_rows = prediction_frame.loc[prediction_frame["year"] == year]
        if (year_rows.groupby("district_code")["fold"].nunique() > 1).any():
            raise RuntimeError(f"A district was tested in multiple folds during {year}")
        y_true = year_rows["reference_relative_dryness_class"].to_numpy(dtype=int)
        weights = year_rows["rice_area_stack_grid_km2"].to_numpy(dtype=float)
        metric_rows.extend(metric_records(
            y_true,
            year_rows["predicted_relative_dryness_class"].to_numpy(dtype=int),
            weights,
            year,
            "all",
            "HistGradientBoosting",
        ))
        metric_rows.extend(metric_records(
            y_true,
            year_rows["majority_baseline_class"].to_numpy(dtype=int),
            weights,
            year,
            "all",
            "TrainingMajorityBaseline",
        ))

    metrics_path = OUTPUT_DIR / "relative_dryness_classification_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    predictions_path = OUTPUT_DIR / "relative_dryness_classification_predictions.csv"
    prediction_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    summary = {
        "split_type": (
            f"5-fold GroupKFold by district; train years {min(TRAINING_YEARS)}-{max(TRAINING_YEARS)}, "
            f"evaluate years {min(EVALUATION_YEARS)}-{max(EVALUATION_YEARS)}"
        ),
        "fold_count": N_SPLITS,
        "district_count": int(len(districts)),
        "districts_tested_exactly_once": True,
        "training_years": TRAINING_YEARS,
        "evaluation_years": EVALUATION_YEARS,
        "evaluation_samples_by_year": {
            str(year): int((prediction_frame["year"] == year).sum()) for year in EVALUATION_YEARS
        },
        "target": "relative dryness class derived from monthly SMAP surface soil moisture",
        "target_interpretation": "Exploratory SMAP-relative dryness proxy; not observed drought impact or an official drought alert class.",
        "class_definitions": {
            "0": f"normal_or_wetter: SMAP surface soil moisture at or above training month P{int(UPPER_QUANTILE * 100)}",
            "1": f"moderately_dry_relative: between training month P{int(LOWER_QUANTILE * 100)} and P{int(UPPER_QUANTILE * 100)}",
            "2": f"very_dry_relative: below training month P{int(LOWER_QUANTILE * 100)}",
            "thresholds": "Estimated separately by calendar month using training districts and years only in each fold.",
        },
        "features": features,
        "target_leakage_controls": [
            "SMAP target and root-zone SMAP are excluded from predictors.",
            "Classification thresholds are computed from training data only within each fold.",
        ],
        "fold_details": fold_details,
        "limitations": [
            "Classes describe relative low SMAP soil moisture, not verified drought severity or impacts.",
            "No independent field, crop-damage, or official drought labels are available for this evaluation.",
            "Spatial folds also use later evaluation years; spatial and temporal generalization are jointly assessed.",
            "2025-2026 use the 2024 fixed rice mask; 2026 is incomplete.",
            "Same-month satellite and weather predictors support an experimental nowcast, not advance drought forecasting.",
        ],
        "outputs": {
            "metrics": str(metrics_path),
            "predictions": str(predictions_path),
        },
    }
    summary_path = OUTPUT_DIR / "relative_dryness_classification_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Pooled out-of-fold metrics (rice-area weighted):")
    pooled = pd.DataFrame(metric_rows)
    for year in EVALUATION_YEARS:
        for model_name in ("HistGradientBoosting", "TrainingMajorityBaseline"):
            row = pooled.loc[
                (pooled["split_year"] == year)
                & (pooled["fold"] == "all")
                & (pooled["metric_weighting"] == "rice_area_weighted")
                & (pooled["model"] == model_name)
            ].iloc[0]
            print(
                f"{year} {model_name}: n={int(row['n_district_months'])}, "
                f"accuracy={row['accuracy']:.3f}, macro F1={row['macro_f1']:.3f}, "
                f"weighted F1={row['weighted_f1']:.3f}"
            )
            print("  Confusion matrix (true rows, predicted columns; classes 0,1,2):")
            for class_id in CLASSES:
                print(" ", [row[f"cm_true_{class_id}_pred_{pred_class}"] for pred_class in CLASSES])
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
