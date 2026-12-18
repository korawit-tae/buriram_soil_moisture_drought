import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from research.drought.spi3_classification import (
    BASELINE_START,
    PREDICTOR_PATH,
    OUTPUT_DIR,
    TEST_YEARS,
    TRAIN_YEARS,
    build_spi_labels,
    load_model_samples,
)


LABEL_PATH = OUTPUT_DIR / "spi3_district_month_labels.csv"
BINARY_OUTPUT_DIR = OUTPUT_DIR / "binary_drought_experiment"
MODEL_CONFIGS = [
    {"name": "balanced_rice_area_leaf3", "max_leaf_nodes": 3, "weighting": "balanced_rice_area"},
    {"name": "balanced_rice_area_leaf7", "max_leaf_nodes": 7, "weighting": "balanced_rice_area"},
    {"name": "balanced_equal_leaf7", "max_leaf_nodes": 7, "weighting": "balanced_equal"},
    {"name": "rice_area_only_leaf7", "max_leaf_nodes": 7, "weighting": "rice_area_only"},
]
THRESHOLDS = np.arange(0.10, 0.901, 0.025)


def make_model(config):
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=config["max_leaf_nodes"],
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )


def sample_weights(frame, target, weighting):
    rice_area = frame["rice_area_stack_grid_km2"].to_numpy(dtype=float)
    if weighting == "rice_area_only":
        return rice_area
    balanced = compute_sample_weight("balanced", target)
    if weighting == "balanced_equal":
        return balanced
    if weighting == "balanced_rice_area":
        return balanced * rice_area
    raise ValueError(f"Unknown sample-weighting method: {weighting}")


def inner_oof_probabilities(train, features, config, n_splits=4):
    districts = np.array(sorted(train["district_code"].unique()), dtype=object)
    if len(districts) < n_splits:
        raise ValueError(f"Need {n_splits} training districts for inner CV; found {len(districts)}")
    splitter = GroupKFold(n_splits=n_splits)
    oof = np.full(len(train), np.nan, dtype=float)
    for inner_train_idx, inner_valid_idx in splitter.split(districts, groups=districts):
        inner_train_districts = set(districts[inner_train_idx])
        inner_valid_districts = set(districts[inner_valid_idx])
        if inner_train_districts.intersection(inner_valid_districts):
            raise RuntimeError("District leakage in inner grouped CV")
        fit_rows = train[train["district_code"].isin(inner_train_districts)]
        valid_rows = train[train["district_code"].isin(inner_valid_districts)]
        fit_positions = train.index.get_indexer(valid_rows.index)
        y_fit = fit_rows["is_drought"].to_numpy(dtype=int)
        if np.unique(y_fit).size < 2:
            raise RuntimeError("Inner training fold has only one drought class")
        model = make_model(config)
        model.fit(fit_rows[features], y_fit, sample_weight=sample_weights(fit_rows, y_fit, config["weighting"]))
        positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
        oof[fit_positions] = model.predict_proba(valid_rows[features])[:, positive_index]
    if not np.isfinite(oof).all():
        raise RuntimeError("Inner out-of-fold probabilities are incomplete")
    return oof


def select_config_and_threshold(train, features):
    rows = []
    for config in MODEL_CONFIGS:
        probabilities = inner_oof_probabilities(train, features, config)
        truth = train["is_drought"].to_numpy(dtype=int)
        for threshold in THRESHOLDS:
            predicted = (probabilities >= threshold).astype(int)
            rows.append({
                **config,
                "threshold": float(threshold),
                "inner_f1": float(f1_score(truth, predicted, zero_division=0)),
                "inner_balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
                "inner_precision": float(precision_score(truth, predicted, zero_division=0)),
                "inner_recall": float(recall_score(truth, predicted, zero_division=0)),
            })
    candidates = pd.DataFrame(rows)
    selected = candidates.sort_values(
        ["inner_f1", "inner_balanced_accuracy", "inner_precision", "threshold"],
        ascending=[False, False, False, False],
        kind="stable",
    ).iloc[0].to_dict()
    return selected, candidates


def calculate_metrics(y_true, y_pred, probabilities):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        roc_auc = float(roc_auc_score(y_true, probabilities))
    except ValueError:
        roc_auc = None
    try:
        average_precision = float(average_precision_score(y_true, probabilities))
    except ValueError:
        average_precision = None
    return {
        "sample_count": int(len(y_true)),
        "true_drought_count": int(np.count_nonzero(y_true)),
        "predicted_drought_count": int(np.count_nonzero(y_pred)),
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "drought_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "drought_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "drought_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
    }


def run_experiment():
    if not LABEL_PATH.is_file():
        raise FileNotFoundError(f"Run the SPI label pipeline first; missing {LABEL_PATH}")
    labels = pd.read_csv(LABEL_PATH, dtype={"district_code": str})
    labels["month"] = pd.to_datetime(labels["month"], errors="raise")
    samples, features = load_model_samples(labels, PREDICTOR_PATH)
    samples["is_drought"] = samples["spi3_class"].astype(int).ge(1).astype(int)

    districts = np.array(sorted(samples["district_code"].unique()), dtype=object)
    outer_splitter = GroupKFold(n_splits=5)
    out_of_fold = []
    fold_selection = []
    tuning_records = []

    for fold, (train_idx, test_idx) in enumerate(outer_splitter.split(districts, groups=districts), start=1):
        training_districts = set(districts[train_idx])
        test_districts = set(districts[test_idx])
        outer_train = samples[
            samples["district_code"].isin(training_districts)
            & samples["year"].isin(TRAIN_YEARS)
        ].copy()
        outer_test = samples[
            samples["district_code"].isin(test_districts)
            & samples["year"].isin(TEST_YEARS)
        ].copy()
        if training_districts.intersection(test_districts):
            raise RuntimeError(f"District leakage in outer fold {fold}")
        if outer_train["is_drought"].nunique() != 2:
            raise RuntimeError(f"Outer training fold {fold} has only one drought class")

        selected, candidates = select_config_and_threshold(outer_train, features)
        candidates["outer_fold"] = fold
        tuning_records.extend(candidates.to_dict(orient="records"))
        config = next(item for item in MODEL_CONFIGS if item["name"] == selected["name"])
        train_y = outer_train["is_drought"].to_numpy(dtype=int)
        model = make_model(config)
        model.fit(
            outer_train[features], train_y,
            sample_weight=sample_weights(outer_train, train_y, config["weighting"]),
        )
        positive_index = int(np.flatnonzero(model.classes_ == 1)[0])

        fold_selection.append({
            "fold": fold,
            "train_district_count": len(training_districts),
            "test_district_count": len(test_districts),
            "training_rows": int(len(outer_train)),
            "training_drought_rows": int(outer_train["is_drought"].sum()),
            "selected_config": selected["name"],
            "selected_threshold": selected["threshold"],
            "inner_f1": selected["inner_f1"],
            "inner_balanced_accuracy": selected["inner_balanced_accuracy"],
        })

        for year in TEST_YEARS:
            test = outer_test[outer_test["year"].eq(year)].copy()
            if test.empty:
                continue
            truth = test["is_drought"].to_numpy(dtype=int)
            probabilities = model.predict_proba(test[features])[:, positive_index]
            predicted = (probabilities >= float(selected["threshold"])).astype(int)
            baseline = np.zeros(len(test), dtype=int)
            for i, (_, row) in enumerate(test.iterrows()):
                out_of_fold.append({
                    "fold": fold,
                    "month": row["month"].strftime("%Y-%m"),
                    "year": int(year),
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "predicted_drought_probability_score": float(probabilities[i]),
                    "selected_threshold": float(selected["threshold"]),
                    "predicted_drought_binary": int(predicted[i]),
                    "reference_drought_binary": int(truth[i]),
                    "majority_baseline_prediction": int(baseline[i]),
                    "prediction_correct": bool(predicted[i] == truth[i]),
                    "baseline_correct": bool(baseline[i] == truth[i]),
                    "reference_class": int(row["spi3_class"]),
                    "rice_area_stack_grid_km2": float(row["rice_area_stack_grid_km2"]),
                    "selected_config": selected["name"],
                    "evaluation_note": "partial_2026_chirps_through_october" if year == 2026 else "later_year_spatial_holdout",
                })
        print(
            f"Outer fold {fold}/5: selected {selected['name']} at threshold {selected['threshold']:.3f}; "
            f"inner F1={selected['inner_f1']:.3f}", flush=True
        )

    prediction_frame = pd.DataFrame(out_of_fold)
    if prediction_frame.duplicated(["district_code", "month"]).any():
        raise RuntimeError("Duplicate binary out-of-fold predictions")
    if prediction_frame["district_code"].nunique() != len(districts):
        raise RuntimeError("At least one district is missing binary out-of-fold predictions")

    metric_rows = []
    for year, group in prediction_frame.groupby("year", sort=True):
        truth = group["reference_drought_binary"].to_numpy(dtype=int)
        model_prediction = group["predicted_drought_binary"].to_numpy(dtype=int)
        baseline_prediction = group["majority_baseline_prediction"].to_numpy(dtype=int)
        probabilities = group["predicted_drought_probability_score"].to_numpy(dtype=float)
        for name, predicted in [("nested_group_tuned_binary_model", model_prediction), ("majority_baseline", baseline_prediction)]:
            row = {"year": int(year), "model": name, **calculate_metrics(truth, predicted, probabilities)}
            if name == "majority_baseline":
                row["roc_auc"] = None
                row["average_precision"] = None
            metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)

    BINARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_path = BINARY_OUTPUT_DIR / "spi3_binary_drought_out_of_fold_predictions.csv"
    metrics_path = BINARY_OUTPUT_DIR / "spi3_binary_drought_metrics.csv"
    selection_path = BINARY_OUTPUT_DIR / "spi3_binary_drought_fold_selection.csv"
    tuning_path = BINARY_OUTPUT_DIR / "spi3_binary_drought_inner_tuning.csv"
    summary_path = BINARY_OUTPUT_DIR / "spi3_binary_drought_experiment_summary.json"
    prediction_frame.to_csv(prediction_path, index=False, encoding="utf-8-sig")
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_selection).to_csv(selection_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(tuning_records).to_csv(tuning_path, index=False, encoding="utf-8-sig")

    results = {
        "target": "Binary meteorological drought, reference SPI-3 <= -1 versus SPI-3 > -1",
        "training_years": TRAIN_YEARS,
        "evaluation_years": TEST_YEARS,
        "positive_definition": "reference SPI-3 class >= 1 (SPI-3 <= -1)",
        "nested_validation": (
            f"5 outer district GroupKFold splits; each outer training set tunes HGB configuration and "
            f"probability threshold using 4-fold grouped out-of-fold predictions on {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)} "
            f"only; outer testing is held-out districts in {min(TEST_YEARS)}-{max(TEST_YEARS)}."
        ),
        "selection_objective": "Inner-fold binary F1; ties use balanced accuracy, precision, then higher threshold.",
        "candidate_configs": MODEL_CONFIGS,
        "threshold_grid": [float(value) for value in THRESHOLDS],
        "results": metrics.to_dict(orient="records"),
        "limitations": [
            "Binary aggregation evaluates any meteorological drought (SPI-3 <= -1), not severe/extreme severity separately.",
            "Reference labels are derived from CHIRPS and are not independently validated agricultural impacts or field drought observations.",
            "Predictors summarize the same target month; this is not advance forecasting.",
            "Scores for correlated district-months are descriptive; no confidence intervals were estimated.",
        ],
        "outputs": {
            "predictions": str(prediction_path),
            "metrics": str(metrics_path),
            "fold_selection": str(selection_path),
            "inner_tuning": str(tuning_path),
        },
    }
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote predictions: {prediction_path}")
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote summary: {summary_path}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    run_experiment()
