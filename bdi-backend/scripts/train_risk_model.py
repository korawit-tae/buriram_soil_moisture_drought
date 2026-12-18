import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

import config  # noqa: E402
from app.config import MODEL_PATH  # noqa: E402
from research.drought.spi3_classification import (  # noqa: E402
    BASE_FEATURES,
    OUTPUT_DIR,
    PREDICTOR_PATH,
    load_model_samples,
)

LABEL_PATH = OUTPUT_DIR / "spi3_district_month_labels.csv"
RISK_CLASSES = {
    0: ("low", "No meteorological drought (SPI-3 > -1)."),
    1: ("moderate", "Moderate meteorological drought (-1.5 < SPI-3 <= -1)."),
    2: ("high", "Severe or extreme meteorological drought (SPI-3 <= -1.5)."),
}


def make_model(model_name: str) -> Pipeline:
    if model_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=7,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model candidate: {model_name}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", classifier),
    ])


def _spatial_cv_scores(train: pd.DataFrame, features: list[str], model_name: str) -> dict:
    districts = np.array(sorted(train["district_code"].unique()), dtype=object)
    if len(districts) < 5:
        raise ValueError("At least five districts are required for spatial cross-validation")
    splitter = GroupKFold(n_splits=5)
    truth = train["risk_class"].to_numpy(dtype=int)
    predictions = np.full(len(train), -1, dtype=int)
    for train_indices, validation_indices in splitter.split(districts, groups=districts):
        fit_districts = set(districts[train_indices])
        validation_districts = set(districts[validation_indices])
        if fit_districts.intersection(validation_districts):
            raise RuntimeError("District leakage in grouped validation")
        fit_rows = train[train["district_code"].isin(fit_districts)]
        validation_rows = train[train["district_code"].isin(validation_districts)]
        model = make_model(model_name)
        model.fit(fit_rows[features], fit_rows["risk_class"])
        positions = train.index.get_indexer(validation_rows.index)
        predictions[positions] = model.predict(validation_rows[features])
    if (predictions < 0).any():
        raise RuntimeError("Spatial cross-validation predictions are incomplete")
    matrix = confusion_matrix(truth, predictions, labels=[0, 1, 2])
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(truth, predictions, average="macro", labels=[0, 1, 2], zero_division=0)),
        "class_f1": {
            str(class_id): float(f1_score(truth, predictions, labels=[class_id], average="macro", zero_division=0))
            for class_id in (0, 1, 2)
        },
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": [0, 1, 2],
        "majority_accuracy_baseline": float(train["risk_class"].value_counts(normalize=True).max()),
        "folds": 5,
        "grouping": "district_code",
        "sample_count": int(len(truth)),
    }


def train_model(predictor_path: Path, label_path: Path, output_path: Path) -> dict:
    labels = pd.read_csv(label_path, dtype={"district_code": str})
    labels["month"] = pd.to_datetime(labels["month"], errors="raise")
    samples, features = load_model_samples(labels, predictor_path)
    train = samples.loc[samples["year"].isin(config.TRAIN_YEARS)].copy()
    train["risk_class"] = train["spi3_class"].astype(int).clip(upper=2)
    if set(train["risk_class"].unique()) != {0, 1, 2}:
        raise ValueError(
            f"Training years {config.TRAIN_START_YEAR}-{config.TRAIN_END_YEAR} must contain all three supported risk classes"
        )

    candidates = {
        name: _spatial_cv_scores(train, features, name)
        for name in ("random_forest", "hist_gradient_boosting")
    }
    selected_name = max(
        candidates,
        key=lambda name: (
            candidates[name]["macro_f1"],
            candidates[name]["balanced_accuracy"],
            candidates[name]["accuracy"],
        ),
    )
    estimator = make_model(selected_name)
    estimator.fit(train[features], train["risk_class"])

    bundle = {
        "model": estimator,
        "feature_names": list(features),
        "risk_classes": RISK_CLASSES,
        "model_name": f"{selected_name}_spi3_three_level_risk",
        "model_version": "0.2.0",
        "target": "Three ordered risk classes derived from CHIRPS SPI-3; original classes 2 and 3 merged as severe/extreme.",
        "training_years": list(config.TRAIN_YEARS),
        "training_row_count": int(len(train)),
        "training_district_count": int(train["district_code"].nunique()),
        "training_class_counts": {int(key): int(value) for key, value in train["risk_class"].value_counts().sort_index().items()},
        "candidate_grouped_spatial_cv": candidates,
        "selected_model": selected_name,
        "probabilities_calibrated": False,
        "validation_note": (
            f"Candidate selection by five-fold district-grouped cross-validation using only "
            f"{config.TRAIN_START_YEAR}-{config.TRAIN_END_YEAR} rows; "
            f"{min(config.TEST_YEARS)}-{max(config.TEST_YEARS)} were excluded. Probabilities are uncalibrated. "
            "Extreme drought is merged into class 2 for three-level risk compatibility."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and validate the experimental three-level SPI-3 risk model")
    parser.add_argument("--predictors", type=Path, default=PREDICTOR_PATH)
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    bundle = train_model(args.predictors, args.labels, args.output)
    print(f"Saved {bundle['model_name']} to {args.output}")
    for model_name, scores in bundle["candidate_grouped_spatial_cv"].items():
        print(
            f"{model_name}: macro-F1={scores['macro_f1']:.3f}, "
            f"balanced accuracy={scores['balanced_accuracy']:.3f}, accuracy={scores['accuracy']:.3f}, "
            f"majority baseline={scores['majority_accuracy_baseline']:.3f}"
        )


if __name__ == "__main__":
    main()
