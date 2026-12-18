import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config


ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "bdi-backend"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from scripts.train_risk_model import RISK_CLASSES, make_model  # noqa: E402
from research.drought.spi3_classification import (  # noqa: E402
    OUTPUT_DIR as SPI_OUTPUT_DIR,
    PREDICTOR_PATH,
    load_model_samples,
)


LABEL_PATH = SPI_OUTPUT_DIR / "spi3_district_month_labels.csv"
OUTPUT_DIR = SPI_OUTPUT_DIR / "random_forest_temporal_holdout"
CLASS_IDS = [0, 1, 2]


def class_metric_rows(y_true, y_pred, sample_weights=None):
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        sample_weight=sample_weights,
    )
    true_support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    recall = np.divide(
        true_positive,
        true_support,
        out=np.full(len(CLASS_IDS), np.nan, dtype=float),
        where=true_support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(len(CLASS_IDS), dtype=float),
        where=predicted_support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(CLASS_IDS), dtype=float),
        where=(precision + recall) > 0,
    )
    return matrix, recall, precision, f1


def evaluate_splits(samples, predictions, weights):
    summary_rows = []
    recall_rows = []
    for split_name, indices in [
        *((str(year), samples["year"].eq(year).to_numpy()) for year in config.TEST_YEARS),
        ("2024-2026_pooled", np.ones(len(samples), dtype=bool)),
    ]:
        if not indices.any():
            continue
        y_true = samples.loc[indices, "risk_class"].to_numpy(dtype=int)
        area_weights = weights[indices]
        for estimator_name, prediction_column in (
            ("RandomForest", "predicted_class"),
            ("TrainingMajorityBaseline", "majority_baseline_class"),
        ):
            y_pred = predictions.loc[indices, prediction_column].to_numpy(dtype=int)
            for weighting in ("district_month_equal", "rice_area_weighted"):
                selected_weights = None if weighting == "district_month_equal" else area_weights
                matrix, recalls, precisions, f1s = class_metric_rows(
                    y_true, y_pred, selected_weights
                )
                support = matrix.sum(axis=1)
                total = support.sum()
                summary_rows.append({
                    "split": split_name,
                    "estimator": estimator_name,
                    "weighting": weighting,
                    "sample_count": int(len(y_true)),
                    "accuracy": float(accuracy_score(
                        y_true, y_pred, sample_weight=selected_weights
                    )),
                    "macro_recall": float(np.nanmean(recalls)),
                    "balanced_accuracy": float(np.nanmean(recalls)),
                    "macro_f1": float(np.mean(f1s)),
                    "class_support": {
                        str(class_id): float(support[position])
                        for position, class_id in enumerate(CLASS_IDS)
                    },
                })
                for position, class_id in enumerate(CLASS_IDS):
                    count_support = int(np.count_nonzero(y_true == class_id))
                    area_support = float(area_weights[y_true == class_id].sum())
                    recall_rows.append({
                        "split": split_name,
                        "estimator": estimator_name,
                        "weighting": weighting,
                        "class_id": class_id,
                        "class_name": RISK_CLASSES[class_id][0],
                        "support_count": count_support,
                        "support_rice_area_weight": area_support,
                        "confusion_matrix_support": float(support[position]),
                        "recall": (
                            None if not np.isfinite(recalls[position])
                            else float(recalls[position])
                        ),
                        "precision": float(precisions[position]),
                        "f1": float(f1s[position]),
                    })
    return pd.DataFrame(summary_rows), pd.DataFrame(recall_rows)


def run_evaluation(
    labels_path=LABEL_PATH,
    predictors_path=PREDICTOR_PATH,
    output_dir=OUTPUT_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(labels_path, dtype={"district_code": str})
    labels["month"] = pd.to_datetime(labels["month"], errors="raise")
    samples, features = load_model_samples(labels, predictors_path)
    samples = samples.loc[
        samples["year"].isin(config.TRAIN_YEARS + config.TEST_YEARS)
    ].copy()
    samples["risk_class"] = samples["spi3_class"].astype(int).clip(upper=2)
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    evaluation = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if set(training["year"].unique()) != set(config.TRAIN_YEARS):
        raise ValueError("Random Forest training data do not cover all configured years")
    if set(evaluation["year"].unique()) != set(config.TEST_YEARS):
        raise ValueError("Temporal holdout does not cover all configured test years")
    if set(training["year"]).intersection(evaluation["year"]):
        raise RuntimeError("Temporal train/test year leakage detected")
    if set(training["risk_class"].unique()) != set(CLASS_IDS):
        raise ValueError("Training data do not contain all three risk classes")

    model = make_model("random_forest")
    model.fit(training[features], training["risk_class"].to_numpy(dtype=int))
    y_pred = model.predict(evaluation[features]).astype(int)
    probabilities = model.predict_proba(evaluation[features])
    model_classes = model.named_steps["classifier"].classes_
    majority_class = int(
        training["risk_class"].value_counts().sort_values(
            ascending=False, kind="stable"
        ).index[0]
    )
    prediction_frame = evaluation[[
        "month", "year", "district_code", "district_name",
        "rice_area_stack_grid_km2", "spi3", "risk_class",
    ]].copy()
    prediction_frame = prediction_frame.rename(columns={
        "spi3": "spi3_reference",
        "risk_class": "reference_class",
    })
    prediction_frame["predicted_class"] = y_pred
    prediction_frame["majority_baseline_class"] = majority_class
    prediction_frame["prediction_correct"] = y_pred == prediction_frame["reference_class"]
    for class_id in CLASS_IDS:
        probability_column = f"probability_class_{class_id}"
        prediction_frame[probability_column] = 0.0
        if class_id in model_classes:
            class_position = int(np.flatnonzero(model_classes == class_id)[0])
            prediction_frame[probability_column] = probabilities[:, class_position]
    prediction_frame["evaluation_note"] = np.where(
        prediction_frame["year"].eq(2026),
        "partial_year_through_october",
        "temporal_holdout",
    )

    summary_metrics, class_recalls = evaluate_splits(
        evaluation.reset_index(drop=True),
        prediction_frame.reset_index(drop=True),
        evaluation["rice_area_stack_grid_km2"].to_numpy(dtype=float),
    )
    predictions_path = output_dir / "random_forest_temporal_predictions.csv"
    summary_metrics_path = output_dir / "random_forest_temporal_metrics.csv"
    recall_path = output_dir / "random_forest_temporal_class_recall.csv"
    summary_path = output_dir / "random_forest_temporal_summary.json"
    prediction_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    summary_metrics.to_csv(summary_metrics_path, index=False, encoding="utf-8-sig")
    class_recalls.to_csv(recall_path, index=False, encoding="utf-8-sig")

    primary = class_recalls.loc[
        class_recalls["estimator"].eq("RandomForest")
        & class_recalls["weighting"].eq("district_month_equal")
    ]
    rice_area_weighted = class_recalls.loc[
        class_recalls["estimator"].eq("RandomForest")
        & class_recalls["weighting"].eq("rice_area_weighted")
    ]
    summary = {
        "model": "RandomForestClassifier",
        "model_configuration": {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "class_weight": "balanced_subsample",
            "max_features": "sqrt",
            "random_state": 42,
        },
        "target": "Three-level class from district-month CHIRPS-derived SPI-3; classes 2 and 3 merged as severe/extreme.",
        "training_years": list(config.TRAIN_YEARS),
        "evaluation_years": list(config.TEST_YEARS),
        "training_samples": int(len(training)),
        "evaluation_samples_by_year": {
            str(year): int(evaluation["year"].eq(year).sum())
            for year in config.TEST_YEARS
        },
        "temporal_leakage_checks": {
            "training_and_evaluation_years_disjoint": True,
            "imputation_fitted_on_training_only": True,
            "class_mapping_fitted_on_training_and_fixed_by_spi_definition": True,
            "rainfall_predictors_excluded_because_rainfall_generates_spi_labels": True,
            "evaluation_used_for_model_fitting_or_selection": False,
        },
        "class_recall_by_year": {
            str(year): {
                row["class_name"]: (
                    None if pd.isna(row["recall"]) else float(row["recall"])
                )
                for _, row in primary.loc[primary["split"].eq(str(year))].iterrows()
            }
            for year in config.TEST_YEARS
        },
        "rice_area_weighted_class_recall_by_year": {
            str(year): {
                row["class_name"]: (
                    None if pd.isna(row["recall"]) else float(row["recall"])
                )
                for _, row in rice_area_weighted.loc[
                    rice_area_weighted["split"].eq(str(year))
                ].iterrows()
            }
            for year in config.TEST_YEARS
        },
        "class_support_by_year": {
            str(year): {
                row["class_name"]: {
                    "district_month_count": int(row["support_count"]),
                    "rice_area_weight": float(row["support_rice_area_weight"]),
                }
                for _, row in primary.loc[primary["split"].eq(str(year))].iterrows()
            }
            for year in config.TEST_YEARS
        },
        "limitations": [
            "Agreement is measured against CHIRPS-derived SPI-3 labels, not independent drought-impact observations.",
            "The 2026 holdout is partial through October.",
            "Class 2 may have no support in a year; recall is undefined, not zero.",
            "Class probabilities are uncalibrated and are not operational drought warnings.",
        ],
        "outputs": {
            "predictions": str(predictions_path),
            "summary_metrics": str(summary_metrics_path),
            "class_recall": str(recall_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Random Forest temporal holdout, class recall (district-month equal):")
    print(class_recalls.loc[
        class_recalls["split"].isin([str(year) for year in config.TEST_YEARS])
        & class_recalls["estimator"].eq("RandomForest")
        & class_recalls["weighting"].eq("district_month_equal"),
        ["split", "class_name", "support_count", "recall"],
    ].to_string(index=False))
    print(f"\nSummary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the three-class Random Forest on 2024-2026 temporal holdout."
    )
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--predictors", type=Path, default=PREDICTOR_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_evaluation(args.labels, args.predictors, args.output_dir)


if __name__ == "__main__":
    main()
