import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight


ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "bdi-backend"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BACKEND_DIR))

import config  # noqa: E402
from research.drought.spi3_classification import (  # noqa: E402
    OUTPUT_DIR as SPI_OUTPUT_DIR,
    PREDICTOR_PATH,
    load_model_samples,
)
from scripts.train_risk_model import RISK_CLASSES, make_model  # noqa: E402


LABEL_PATH = SPI_OUTPUT_DIR / "spi3_district_month_labels.csv"
OUTPUT_DIR = SPI_OUTPUT_DIR / "moderate_high_recall_temporal_experiment_lagged"
CLASS_IDS = [0, 1, 2]
CLASS_NAMES = {class_id: RISK_CLASSES[class_id][0] for class_id in CLASS_IDS}
PRECISION_FLOORS = {1: 0.40, 2: 0.25}
FORWARD_VALIDATION_YEARS = list(range(config.TRAIN_YEARS[0] + 1, config.TRAIN_YEARS[-1] + 1))
THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 37), 3)
MODEL_VARIANTS = [
    "random_forest_balanced_subsample",
    "random_forest_cost_1_2_4",
    "hist_gradient_boosting_unweighted",
    "hist_gradient_boosting_balanced",
    "hist_gradient_boosting_cost_1_2_4",
]
LAG_MONTHS = [1, 3]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fit_variant(name, features, labels):
    if name.startswith("random_forest"):
        estimator = make_model("random_forest")
        if name == "random_forest_cost_1_2_4":
            estimator.set_params(classifier__class_weight={0: 1.0, 1: 2.0, 2: 4.0})
        estimator.fit(features, labels)
        return estimator

    estimator = make_model("hist_gradient_boosting")
    if name == "hist_gradient_boosting_balanced":
        weights = compute_sample_weight("balanced", labels)
        estimator.fit(features, labels, classifier__sample_weight=weights)
    elif name == "hist_gradient_boosting_cost_1_2_4":
        class_weights = {0: 1.0, 1: 2.0, 2: 4.0}
        weights = np.asarray([class_weights[int(label)] for label in labels])
        estimator.fit(features, labels, classifier__sample_weight=weights)
    else:
        estimator.fit(features, labels)
    return estimator


def add_lagged_predictors(samples, features):
    base_features = [
        column for column in features if column not in {"month_sin", "month_cos"}
    ]
    ordered = samples.sort_values(
        ["district_code", "month"], kind="stable"
    ).copy()
    ordered["_month_index"] = (
        ordered["year"].astype(int) * 12 + ordered["month"].dt.month.astype(int)
    )
    source = ordered.set_index(["district_code", "_month_index"])[base_features]
    if source.index.duplicated().any():
        raise ValueError("Lagged predictors require unique district-month rows")
    lag_features = []
    for lag in LAG_MONTHS:
        requested_index = pd.MultiIndex.from_arrays([
            ordered["district_code"],
            ordered["_month_index"] - lag,
        ])
        lagged_values = source.reindex(requested_index)
        lagged_values.index = ordered.index
        lag_columns = [f"{column}_lag{lag}m" for column in base_features]
        lagged_values.columns = lag_columns
        ordered[lag_columns] = lagged_values
        lag_features.extend(lag_columns)
    ordered = ordered.drop(columns=["_month_index"])
    return ordered, [*features, *lag_features]


def aligned_probabilities(estimator, features):
    raw = estimator.predict_proba(features)
    classes = estimator.named_steps["classifier"].classes_
    aligned = np.zeros((len(features), len(CLASS_IDS)), dtype=float)
    for position, class_id in enumerate(classes):
        aligned[:, int(class_id)] = raw[:, position]
    return aligned


def threshold_predictions(probabilities, moderate_threshold, high_threshold):
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASS_IDS):
        raise ValueError("Expected one probability column per fixed drought class")
    prediction = np.zeros(len(probabilities), dtype=int)
    prediction[probabilities[:, 1] >= moderate_threshold] = 1
    prediction[probabilities[:, 2] >= high_threshold] = 2
    return prediction


def class_metrics(y_true, y_pred, sample_weights=None):
    matrix = confusion_matrix(
        y_true, y_pred, labels=CLASS_IDS, sample_weight=sample_weights
    )
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(len(CLASS_IDS), dtype=float),
        where=predicted_support > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.full(len(CLASS_IDS), np.nan, dtype=float),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(CLASS_IDS), dtype=float),
        where=(precision + recall) > 0,
    )
    return matrix, support, predicted_support, precision, recall, f1


def sweep_thresholds(model_name, probabilities, truth, precision_floors):
    records = []
    for moderate_threshold in THRESHOLD_GRID:
        for high_threshold in THRESHOLD_GRID:
            predicted = threshold_predictions(
                probabilities, moderate_threshold, high_threshold
            )
            _, support, predicted_support, precision, recall, _ = class_metrics(
                truth, predicted
            )
            records.append({
                "model": model_name,
                "moderate_threshold": float(moderate_threshold),
                "high_threshold": float(high_threshold),
                "moderate_precision": float(precision[1]),
                "moderate_recall": float(recall[1]),
                "high_precision": float(precision[2]),
                "high_recall": float(recall[2]),
                "macro_recall_moderate_high": float(np.nanmean(recall[1:])),
                "macro_precision_moderate_high": float(np.mean(precision[1:])),
                "moderate_true_support": float(support[1]),
                "high_true_support": float(support[2]),
                "moderate_predicted_support": float(predicted_support[1]),
                "high_predicted_support": float(predicted_support[2]),
                "alert_rate_moderate_or_high": float(np.mean(predicted > 0)),
                "meets_precision_floors": bool(
                    precision[1] >= precision_floors[1]
                    and precision[2] >= precision_floors[2]
                ),
                "selection_weighting": "district_month_equal",
            })
    return records


def metric_rows(frame, predictions, split_name):
    truth = frame["risk_class"].to_numpy(dtype=int)
    weights = frame["rice_area_stack_grid_km2"].to_numpy(dtype=float)
    rows = []
    for method, predicted in predictions.items():
        for weighting in ("district_month_equal", "rice_area_weighted"):
            selected_weights = None if weighting == "district_month_equal" else weights
            matrix, support, predicted_support, precision, recall, f1 = class_metrics(
                truth, predicted, selected_weights
            )
            available_recall = recall[np.isfinite(recall)]
            rows.append({
                "split": split_name,
                "method": method,
                "weighting": weighting,
                "sample_count": int(len(frame)),
                "accuracy": float(np.trace(matrix) / matrix.sum()),
                "macro_recall_supported_classes": float(np.mean(available_recall)),
                "macro_f1_all_classes": float(np.mean(f1)),
                "moderate_precision": float(precision[1]),
                "moderate_recall": None if not np.isfinite(recall[1]) else float(recall[1]),
                "moderate_support": float(support[1]),
                "moderate_predicted_support": float(predicted_support[1]),
                "high_precision": float(precision[2]),
                "high_recall": None if not np.isfinite(recall[2]) else float(recall[2]),
                "high_support": float(support[2]),
                "high_predicted_support": float(predicted_support[2]),
                "moderate_high_alert_rate": float(np.mean(predicted > 0)),
                "confusion_matrix": json.dumps(matrix.tolist()),
            })
    return rows


def rolling_oof_predictions(training, features):
    records = []
    for heldout_year in FORWARD_VALIDATION_YEARS:
        fold_train = training.loc[training["year"].lt(heldout_year)].copy()
        fold_validation = training.loc[training["year"].eq(heldout_year)].copy()
        if fold_train.empty or fold_validation.empty:
            raise RuntimeError(f"Missing rolling temporal fold for {heldout_year}")
        if set(fold_train["year"]).intersection(fold_validation["year"]):
            raise RuntimeError(f"Temporal leakage in rolling fold {heldout_year}")
        labels = fold_train["risk_class"].to_numpy(dtype=int)
        if set(np.unique(labels)) != set(CLASS_IDS):
            raise ValueError(f"Rolling fold {heldout_year} training does not cover all classes")
        for model_name in MODEL_VARIANTS:
            estimator = fit_variant(model_name, fold_train[features], labels)
            probabilities = aligned_probabilities(
                estimator, fold_validation[features]
            )
            for position, (_, row) in enumerate(fold_validation.iterrows()):
                record = {
                    "validation_year": heldout_year,
                    "year": int(row["year"]),
                    "month": row["month"].strftime("%Y-%m"),
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "risk_class": int(row["risk_class"]),
                    "rice_area_stack_grid_km2": float(row["rice_area_stack_grid_km2"]),
                    "model": model_name,
                }
                record.update({
                    f"probability_class_{class_id}": float(probabilities[position, class_id])
                    for class_id in CLASS_IDS
                })
                records.append(record)
    oof = pd.DataFrame(records)
    if oof.duplicated(["model", "district_code", "year", "month"]).any():
        raise RuntimeError("Rolling OOF predictions contain duplicate rows")
    if set(oof["validation_year"].unique()) != set(FORWARD_VALIDATION_YEARS):
        raise RuntimeError("Rolling OOF predictions do not cover every configured validation year")
    return oof


def run_experiment(
    labels_path=LABEL_PATH,
    predictors_path=PREDICTOR_PATH,
    output_dir=OUTPUT_DIR,
    minimum_moderate_precision=PRECISION_FLOORS[1],
    minimum_high_precision=PRECISION_FLOORS[2],
):
    if not 0 <= minimum_moderate_precision <= 1:
        raise ValueError("Moderate precision floor must be between zero and one")
    if not 0 <= minimum_high_precision <= 1:
        raise ValueError("High precision floor must be between zero and one")
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(labels_path, dtype={"district_code": str})
    labels["month"] = pd.to_datetime(labels["month"], errors="raise")
    samples, base_features = load_model_samples(labels, predictors_path)
    samples, features = add_lagged_predictors(samples, base_features)
    samples = samples.loc[
        samples["year"].isin(config.TRAIN_YEARS + config.TEST_YEARS)
    ].copy()
    samples["risk_class"] = samples["spi3_class"].astype(int).clip(upper=2)
    training = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    holdout = samples.loc[samples["year"].isin(config.TEST_YEARS)].copy()
    if set(training["year"].unique()) != set(config.TRAIN_YEARS):
        raise ValueError("Training data do not contain all configured 2015-2023 years")
    if set(holdout["year"].unique()) != set(config.TEST_YEARS):
        raise ValueError("Temporal holdout does not contain all configured 2024-2026 years")
    if set(training["year"]).intersection(holdout["year"]):
        raise RuntimeError("Training and temporal holdout years overlap")
    if set(training["risk_class"].unique()) != set(CLASS_IDS):
        raise ValueError("Training data do not contain all three risk classes")

    oof = rolling_oof_predictions(training, features)
    precision_floors = {
        1: minimum_moderate_precision,
        2: minimum_high_precision,
    }
    oof_path = output_dir / "rolling_temporal_oof_probabilities.csv"
    sweep_path = output_dir / "training_only_threshold_sweep.csv"
    oof.to_csv(oof_path, index=False, encoding="utf-8-sig")

    sweep_records = []
    selected_records = []
    for model_name, model_oof in oof.groupby("model", sort=False):
        truth = model_oof["risk_class"].to_numpy(dtype=int)
        probabilities = model_oof[
            [f"probability_class_{class_id}" for class_id in CLASS_IDS]
        ].to_numpy(dtype=float)
        records = sweep_thresholds(
            model_name, probabilities, truth, precision_floors
        )
        sweep_records.extend(records)
        feasible = pd.DataFrame(records).loc[
            lambda frame: frame["meets_precision_floors"]
        ]
        if not feasible.empty:
            best = feasible.sort_values(
                [
                    "macro_recall_moderate_high",
                    "macro_precision_moderate_high",
                    "alert_rate_moderate_or_high",
                    "moderate_threshold",
                    "high_threshold",
                ],
                ascending=[False, False, True, False, False],
                kind="stable",
            ).iloc[0]
            selected_records.append(best.to_dict())

    sweep = pd.DataFrame(sweep_records)
    sweep.to_csv(sweep_path, index=False, encoding="utf-8-sig")
    floors_text = (
        f"Moderate precision >= {minimum_moderate_precision:.2f}; "
        f"High precision >= {minimum_high_precision:.2f}."
    )
    summary_path = output_dir / "moderate_high_recall_temporal_summary.json"
    if not selected_records:
        summary = {
            "status": "precision_floors_not_met_on_training_oof",
            "selection_policy": floors_text,
            "forward_validation_years": FORWARD_VALIDATION_YEARS,
            "temporal_holdout_evaluated": False,
            "training_only_outputs": {
                "rolling_oof_probabilities": str(oof_path),
                "threshold_sweep": str(sweep_path),
            },
            "next_step": (
                "Do not relax thresholds using temporal holdout labels. Review the "
                "training-only threshold sweep and set revised precision floors first."
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("No model met the pre-registered precision floors on training-only OOF.")
        print(f"Threshold sweep: {sweep_path}")
        return summary

    selected = pd.DataFrame(selected_records).sort_values(
        [
            "macro_recall_moderate_high",
            "macro_precision_moderate_high",
            "alert_rate_moderate_or_high",
        ],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    selected_model = str(selected["model"])
    moderate_threshold = float(selected["moderate_threshold"])
    high_threshold = float(selected["high_threshold"])
    oof_selected = oof.loc[oof["model"].eq(selected_model)]
    oof_probabilities = oof_selected[
        [f"probability_class_{class_id}" for class_id in CLASS_IDS]
    ].to_numpy(dtype=float)
    oof_truth = oof_selected["risk_class"].to_numpy(dtype=int)
    oof_threshold_prediction = threshold_predictions(
        oof_probabilities, moderate_threshold, high_threshold
    )

    final_model = fit_variant(
        selected_model,
        training[features],
        training["risk_class"].to_numpy(dtype=int),
    )
    test_probabilities = aligned_probabilities(final_model, holdout[features])
    threshold_prediction = threshold_predictions(
        test_probabilities, moderate_threshold, high_threshold
    )
    argmax_prediction = np.argmax(test_probabilities, axis=1)
    majority_class = int(
        training["risk_class"].value_counts().sort_values(
            ascending=False, kind="stable"
        ).index[0]
    )
    predictions = holdout[[
        "month", "year", "district_code", "district_name",
        "rice_area_stack_grid_km2", "spi3", "risk_class",
    ]].copy()
    predictions = predictions.rename(columns={
        "spi3": "spi3_reference",
        "risk_class": "reference_class",
    })
    predictions["selected_model"] = selected_model
    predictions["argmax_prediction"] = argmax_prediction
    predictions["threshold_prediction"] = threshold_prediction
    predictions["majority_baseline_prediction"] = majority_class
    predictions["moderate_threshold"] = moderate_threshold
    predictions["high_threshold"] = high_threshold
    for class_id in CLASS_IDS:
        predictions[f"probability_class_{class_id}"] = test_probabilities[:, class_id]
    predictions["evaluation_note"] = np.where(
        predictions["year"].eq(2026),
        "partial_year_through_october",
        "temporal_holdout",
    )
    model_path = output_dir / "selected_experimental_drought_classifier.joblib"
    joblib.dump({
        "model": final_model,
        "feature_names": list(features),
        "risk_classes": RISK_CLASSES,
        "model_name": selected_model,
        "moderate_probability_threshold": moderate_threshold,
        "high_probability_threshold": high_threshold,
        "probabilities_calibrated": False,
        "selection_policy": floors_text,
        "training_years": list(config.TRAIN_YEARS),
    }, model_path, compress=3)

    metric_records = []
    class_records = []
    confusion_records = []
    split_frames = [
        *((str(year), holdout.loc[holdout["year"].eq(year)]) for year in config.TEST_YEARS),
        ("2024-2026_pooled", holdout),
    ]
    methods = {
        "selected_model_argmax": argmax_prediction,
        "selected_model_thresholded": threshold_prediction,
        "training_majority_baseline": np.full(len(holdout), majority_class, dtype=int),
    }
    for split_name, split_frame in split_frames:
        if split_frame.empty:
            continue
        positions = holdout.index.get_indexer(split_frame.index)
        split_methods = {
            name: values[positions] for name, values in methods.items()
        }
        metric_records.extend(metric_rows(split_frame, split_methods, split_name))
        truth = split_frame["risk_class"].to_numpy(dtype=int)
        weights = split_frame["rice_area_stack_grid_km2"].to_numpy(dtype=float)
        for method_name, predicted in split_methods.items():
            for weighting in ("district_month_equal", "rice_area_weighted"):
                selected_weights = None if weighting == "district_month_equal" else weights
                matrix, support, predicted_support, precision, recall, f1 = class_metrics(
                    truth, predicted, selected_weights
                )
                for class_position, class_id in enumerate(CLASS_IDS):
                    class_records.append({
                        "split": split_name,
                        "method": method_name,
                        "weighting": weighting,
                        "class_id": class_id,
                        "class_name": CLASS_NAMES[class_id],
                        "support_count": int(np.count_nonzero(truth == class_id)),
                        "support_rice_area_weight": float(
                            weights[truth == class_id].sum()
                        ),
                        "weighted_support": float(support[class_position]),
                        "predicted_support": float(predicted_support[class_position]),
                        "precision": float(precision[class_position]),
                        "recall": (
                            None if not np.isfinite(recall[class_position])
                            else float(recall[class_position])
                        ),
                        "f1": float(f1[class_position]),
                    })
                    for predicted_class in CLASS_IDS:
                        confusion_records.append({
                            "split": split_name,
                            "method": method_name,
                            "weighting": weighting,
                            "true_class": class_id,
                            "predicted_class": predicted_class,
                            "count": float(matrix[class_position, predicted_class]),
                        })

    prediction_path = output_dir / "temporal_holdout_predictions.csv"
    metric_path = output_dir / "temporal_holdout_metrics.csv"
    class_metric_path = output_dir / "temporal_holdout_class_metrics.csv"
    confusion_path = output_dir / "temporal_holdout_confusion_matrix.csv"
    selected_path = output_dir / "selected_training_oof_thresholds.csv"
    predictions.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_records).to_csv(metric_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(class_records).to_csv(
        class_metric_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(confusion_records).to_csv(
        confusion_path, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([selected.to_dict()]).to_csv(
        selected_path, index=False, encoding="utf-8-sig"
    )

    selected_summary = {
        "status": "temporal_holdout_evaluated",
        "selection_policy": floors_text,
        "selected_model": selected_model,
        "selected_thresholds": {
            "moderate_probability": moderate_threshold,
            "high_probability": high_threshold,
        },
        "training_oof_selection_metrics": {
            "moderate_precision": float(selected["moderate_precision"]),
            "moderate_recall": float(selected["moderate_recall"]),
            "high_precision": float(selected["high_precision"]),
            "high_recall": float(selected["high_recall"]),
            "macro_recall_moderate_high": float(
                selected["macro_recall_moderate_high"]
            ),
            "validation_years": FORWARD_VALIDATION_YEARS,
            "oof_sample_count": int(len(oof_selected)),
        },
    }
    summary = {
        **selected_summary,
        "target": "Moderate/high meteorological drought class from district-month CHIRPS-derived SPI-3; severe/extreme merged into high.",
        "lagged_predictors": {
            "lags_in_months": LAG_MONTHS,
            "features": "Past satellite and environmental predictors only; no SPI labels, CHIRPS rainfall, or future observations.",
            "gap_handling": "Lag features are missing unless the source rows are exactly 1 or 3 calendar months apart; imputation is fit inside each training fold.",
        },
        "training_years": list(config.TRAIN_YEARS),
        "temporal_holdout_years": list(config.TEST_YEARS),
        "training_sample_count": int(len(training)),
        "holdout_sample_count": int(len(holdout)),
        "holdout_support_by_year": {
            str(year): {
                CLASS_NAMES[class_id]: int(
                    holdout.loc[holdout["year"].eq(year), "risk_class"].eq(class_id).sum()
                )
                for class_id in CLASS_IDS
            }
            for year in config.TEST_YEARS
        },
        "leakage_controls": [
            "Thresholds and model variant were selected only from expanding-window OOF predictions inside 2015-2023.",
            "Each rolling validation year was predicted using earlier training years only.",
            "2024-2026 targets were not used for model selection, threshold fitting, or class-weight selection.",
            "Rainfall predictors were excluded because CHIRPS rainfall generates the SPI-3 labels.",
        ],
        "limitations": [
            "Classes are CHIRPS-derived meteorological drought reference labels, not independent drought-impact observations.",
            "High-class training support is sparse and highly uneven by year.",
            "2026 is partial through October; 2024 and 2025 contain no high-class holdout samples, so high recall is undefined in those years.",
            "Class probabilities are not calibrated for operational use.",
        ],
        "input_sha256": {
            "labels": file_sha256(labels_path),
            "predictors": file_sha256(predictors_path),
        },
        "outputs": {
            "rolling_temporal_oof_probabilities": str(oof_path),
            "training_only_threshold_sweep": str(sweep_path),
            "selected_training_oof_thresholds": str(selected_path),
            "selected_experimental_model": str(model_path),
            "temporal_holdout_predictions": str(prediction_path),
            "temporal_holdout_metrics": str(metric_path),
            "temporal_holdout_class_metrics": str(class_metric_path),
            "temporal_holdout_confusion_matrix": str(confusion_path),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print("Selected model and thresholds using training-only OOF:")
    print(json.dumps(selected_summary, indent=2))
    print("\nTemporal holdout Moderate/High recall:")
    print(pd.DataFrame(class_records).loc[
        lambda frame: frame["method"].eq("selected_model_thresholded")
        & frame["weighting"].eq("district_month_equal")
        & frame["split"].isin([str(year) for year in config.TEST_YEARS])
        & frame["class_id"].isin([1, 2]),
        ["split", "class_name", "support_count", "precision", "recall", "f1"],
    ].to_string(index=False))
    print(f"\nSummary: {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Select recall-focused drought thresholds using 2015-2023 rolling OOF "
            "and evaluate once on the 2024-2026 temporal holdout."
        )
    )
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--predictors", type=Path, default=PREDICTOR_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--minimum-moderate-precision",
        type=float,
        default=PRECISION_FLOORS[1],
    )
    parser.add_argument(
        "--minimum-high-precision",
        type=float,
        default=PRECISION_FLOORS[2],
    )
    args = parser.parse_args()
    run_experiment(
        labels_path=args.labels,
        predictors_path=args.predictors,
        output_dir=args.output_dir,
        minimum_moderate_precision=args.minimum_moderate_precision,
        minimum_high_precision=args.minimum_high_precision,
    )


if __name__ == "__main__":
    main()
