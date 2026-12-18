import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import config
from research.drought.temporal_recall_experiment import (
    CLASS_IDS,
    CLASS_NAMES,
    LABEL_PATH,
    OUTPUT_DIR as V3_OUTPUT_DIR,
    PRECISION_FLOORS,
)


ROOT = Path(__file__).resolve().parents[2]
SPI_OUTPUT_DIR = ROOT / "09_results" / "spi3_drought_classification"
ALTERNATE_LABEL_PATH = SPI_OUTPUT_DIR / "spi3_district_month_labels_1991_2020.csv"
OUTPUT_DIR = SPI_OUTPUT_DIR / "moderate_high_recall_temporal_error_analysis_v3"
OOF_PATH = V3_OUTPUT_DIR / "rolling_temporal_oof_probabilities.csv"
SWEEP_PATH = V3_OUTPUT_DIR / "training_only_threshold_sweep.csv"
V3_SUMMARY_PATH = V3_OUTPUT_DIR / "moderate_high_recall_temporal_summary.json"
PROBABILITY_COLUMNS = [
    f"probability_class_{class_id}" for class_id in CLASS_IDS
]
CLASS_LABELS = {class_id: CLASS_NAMES[class_id] for class_id in CLASS_IDS}
BOUNDARY_TOLERANCES = (0.05, 0.10, 0.25)
CLASS_BOUNDARIES = (-1.0, -1.5)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_oof(path):
    frame = pd.read_csv(path, dtype={"district_code": str})
    required = {
        "validation_year",
        "year",
        "month",
        "district_code",
        "district_name",
        "risk_class",
        "model",
        *PROBABILITY_COLUMNS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"OOF file is missing required columns: {sorted(missing)}")
    frame["validation_year"] = pd.to_numeric(
        frame["validation_year"], errors="raise"
    ).astype(int)
    frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
    frame["risk_class"] = pd.to_numeric(frame["risk_class"], errors="raise").astype(int)
    if frame.empty:
        raise ValueError("OOF file contains no training predictions")
    maximum_training_year = max(config.TRAIN_YEARS)
    if frame["validation_year"].max() > maximum_training_year:
        raise ValueError("OOF file includes years beyond the training period")
    if frame["year"].max() > maximum_training_year:
        raise ValueError("OOF file includes temporal holdout rows")
    if not frame["year"].eq(frame["validation_year"]).all():
        raise ValueError("OOF observation year does not match its validation year")
    probabilities = frame[PROBABILITY_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("OOF probabilities contain non-finite values")
    if np.any(probabilities < 0) or not np.allclose(
        probabilities.sum(axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("OOF class probabilities must be nonnegative and sum to one")
    if not frame["risk_class"].isin(CLASS_IDS).all():
        raise ValueError("OOF contains class values outside the 3-class target")
    frame["month_key"] = pd.to_datetime(frame["month"], errors="raise").dt.strftime(
        "%Y-%m"
    )
    frame["argmax_prediction"] = np.argmax(probabilities, axis=1)
    frame["error_type"] = np.select(
        [
            frame["risk_class"].eq(1) & frame["argmax_prediction"].eq(0),
            frame["risk_class"].eq(2) & frame["argmax_prediction"].eq(1),
            frame["risk_class"].eq(2) & frame["argmax_prediction"].eq(0),
        ],
        [
            "moderate_predicted_low",
            "high_predicted_moderate",
            "high_predicted_low",
        ],
        default="correct_or_other_error",
    )
    return frame


def grouped_confusion_rows(frame, group_columns):
    rows = []
    groups = frame.groupby(group_columns, sort=True, dropna=False)
    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)
        group_values = dict(zip(group_columns, key))
        matrix = confusion_matrix(
            group["risk_class"],
            group["argmax_prediction"],
            labels=CLASS_IDS,
        )
        support = matrix.sum(axis=1)
        for true_position, true_class in enumerate(CLASS_IDS):
            for predicted_position, predicted_class in enumerate(CLASS_IDS):
                count = int(matrix[true_position, predicted_position])
                rows.append({
                    **group_values,
                    "true_class": true_class,
                    "true_class_name": CLASS_LABELS[true_class],
                    "predicted_class": predicted_class,
                    "predicted_class_name": CLASS_LABELS[predicted_class],
                    "count": count,
                    "true_class_support": int(support[true_position]),
                    "share_of_true_class": (
                        float(count / support[true_position])
                        if support[true_position]
                        else None
                    ),
                    "decision_rule": "unthresholded_argmax",
                })
    return pd.DataFrame(rows)


def grouped_error_rows(frame, group_columns):
    rows = []
    groups = frame.groupby(group_columns, sort=True, dropna=False)
    for key, group in groups:
        if not isinstance(key, tuple):
            key = (key,)
        values = dict(zip(group_columns, key))
        truth = group["risk_class"]
        prediction = group["argmax_prediction"]
        moderate_support = int(truth.eq(1).sum())
        high_support = int(truth.eq(2).sum())
        moderate_to_low = int((truth.eq(1) & prediction.eq(0)).sum())
        high_to_moderate = int((truth.eq(2) & prediction.eq(1)).sum())
        high_to_low = int((truth.eq(2) & prediction.eq(0)).sum())
        rows.append({
            **values,
            "sample_count": int(len(group)),
            "moderate_support": moderate_support,
            "moderate_predicted_low_count": moderate_to_low,
            "moderate_predicted_low_rate": (
                moderate_to_low / moderate_support if moderate_support else None
            ),
            "high_support": high_support,
            "high_predicted_moderate_count": high_to_moderate,
            "high_predicted_moderate_rate": (
                high_to_moderate / high_support if high_support else None
            ),
            "high_predicted_low_count": high_to_low,
            "high_predicted_low_rate": (
                high_to_low / high_support if high_support else None
            ),
            "decision_rule": "unthresholded_argmax",
        })
    return pd.DataFrame(rows)


def probability_separation_rows(frame):
    rows = []
    for model_name, model_frame in frame.groupby("model", sort=True):
        groups = [("all_oof_years", model_frame)]
        groups.extend(
            (str(year), group)
            for year, group in model_frame.groupby("validation_year", sort=True)
        )
        for period, group in groups:
            for true_class in CLASS_IDS:
                selected = group.loc[group["risk_class"].eq(true_class)]
                if selected.empty:
                    continue
                row = {
                    "model": model_name,
                    "period": period,
                    "true_class": true_class,
                    "true_class_name": CLASS_LABELS[true_class],
                    "sample_count": int(len(selected)),
                }
                for predicted_class in CLASS_IDS:
                    probabilities = selected[
                        f"probability_class_{predicted_class}"
                    ]
                    row[f"mean_probability_class_{predicted_class}"] = float(
                        probabilities.mean()
                    )
                    row[f"median_probability_class_{predicted_class}"] = float(
                        probabilities.median()
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def load_training_labels(primary_path, alternate_path):
    primary = pd.read_csv(primary_path, dtype={"district_code": str})
    alternate = pd.read_csv(alternate_path, dtype={"district_code": str})
    for frame in (primary, alternate):
        frame["month_key"] = pd.to_datetime(
            frame["month"], errors="raise"
        ).dt.strftime("%Y-%m")
        frame["year"] = pd.to_numeric(frame["year"], errors="raise").astype(int)
        frame["spi3_class"] = pd.to_numeric(frame["spi3_class"], errors="coerce")
    primary = primary.loc[
        primary["year"].isin(config.TRAIN_YEARS)
        & primary["spi3_class"].notna()
    ].copy()
    alternate = alternate.loc[
        alternate["year"].isin(config.TRAIN_YEARS)
        & alternate["spi3_class"].notna()
    ].copy()
    if primary.duplicated(["district_code", "month_key"]).any():
        raise ValueError("Primary SPI labels contain duplicate district-month keys")
    if alternate.duplicated(["district_code", "month_key"]).any():
        raise ValueError("Alternate SPI labels contain duplicate district-month keys")
    primary["risk_class"] = primary["spi3_class"].clip(upper=2).astype(int)
    alternate["alternate_risk_class"] = (
        alternate["spi3_class"].clip(upper=2).astype(int)
    )
    return primary, alternate


def training_label_distribution(primary, oof):
    grouped = (
        primary.groupby(
            ["district_code", "district_name", "year", "risk_class"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "class_count"})
    )
    counts = grouped.pivot_table(
        index=["district_code", "district_name", "year"],
        columns="risk_class",
        values="class_count",
        fill_value=0,
        aggfunc="sum",
    )
    for class_id in CLASS_IDS:
        if class_id not in counts.columns:
            counts[class_id] = 0
    counts = counts.rename(columns={
        0: "low_count",
        1: "moderate_count",
        2: "high_count",
    })
    counts = counts.reset_index()
    counts["valid_label_count"] = counts[
        ["low_count", "moderate_count", "high_count"]
    ].sum(axis=1)
    counts["high_share_of_year_district"] = (
        counts["high_count"] / counts["valid_label_count"]
    )
    high_total = int(counts["high_count"].sum())
    counts["high_share_of_all_training_high"] = (
        counts["high_count"] / high_total if high_total else 0.0
    )
    first_model = sorted(oof["model"].unique())[0]
    oof_coverage = (
        oof.loc[oof["model"].eq(first_model)]
        .groupby(["district_code", "year"])
        .size()
        .rename("rolling_oof_count")
        .reset_index()
    )
    counts = counts.merge(
        oof_coverage,
        on=["district_code", "year"],
        how="left",
        validate="one_to_one",
    )
    counts["rolling_oof_count"] = counts["rolling_oof_count"].fillna(0).astype(int)
    counts["rolling_oof_coverage"] = (
        counts["rolling_oof_count"] / counts["valid_label_count"]
    )
    counts["year"] = counts["year"].astype(int)
    return counts.sort_values(
        ["year", "district_name"], kind="stable"
    ).reset_index(drop=True)


def baseline_sensitivity(primary, alternate):
    primary_labels = primary[[
        "district_code", "district_name", "month_key", "year", "risk_class",
    ]]
    alternate_labels = alternate[[
        "district_code", "month_key", "alternate_risk_class",
    ]]
    joined = primary_labels.merge(
        alternate_labels,
        on=["district_code", "month_key"],
        how="inner",
        validate="one_to_one",
    )
    if joined.empty:
        raise ValueError("No common training labels across SPI baselines")
    joined["agree"] = joined["risk_class"].eq(joined["alternate_risk_class"])
    summary = (
        joined.groupby(["year", "risk_class"], as_index=False)
        .agg(
            common_rows=("agree", "size"),
            agreement=("agree", "mean"),
        )
        .rename(columns={
            "risk_class": "primary_class",
            "agreement": "class_agreement",
        })
    )
    summary["primary_class_name"] = summary["primary_class"].map(CLASS_LABELS)
    transitions = (
        joined.groupby(
            ["risk_class", "alternate_risk_class"], as_index=False
        )
        .size()
        .rename(columns={
            "risk_class": "primary_class",
            "alternate_risk_class": "alternate_class",
            "size": "count",
        })
    )
    primary_support = transitions.groupby("primary_class")["count"].transform("sum")
    transitions["share_of_primary_class"] = transitions["count"] / primary_support
    transitions["primary_class_name"] = transitions["primary_class"].map(CLASS_LABELS)
    transitions["alternate_class_name"] = transitions["alternate_class"].map(CLASS_LABELS)
    return summary, transitions, joined


def spi_boundary_sensitivity(primary):
    rows = []
    valid = primary.loc[pd.to_numeric(primary["spi3"], errors="coerce").notna()].copy()
    valid["spi3"] = pd.to_numeric(valid["spi3"], errors="raise")
    for boundary in CLASS_BOUNDARIES:
        distance = (valid["spi3"] - boundary).abs()
        for tolerance in BOUNDARY_TOLERANCES:
            for class_id in CLASS_IDS:
                class_rows = valid.loc[valid["risk_class"].eq(class_id)]
                class_distance = (class_rows["spi3"] - boundary).abs()
                near_count = int(class_distance.le(tolerance).sum())
                rows.append({
                    "spi_boundary": boundary,
                    "distance_tolerance": tolerance,
                    "class_id": class_id,
                    "class_name": CLASS_LABELS[class_id],
                    "training_label_count": int(len(class_rows)),
                    "rows_within_boundary_tolerance": near_count,
                    "share_within_boundary_tolerance": (
                        near_count / len(class_rows) if len(class_rows) else None
                    ),
                    "all_class_rows_within_tolerance": int(distance.le(tolerance).sum()),
                    "interpretation": (
                        "Proximity to the SPI class cut point; not a calibrated "
                        "probability of label error."
                    ),
                })
    return pd.DataFrame(rows)


def prepare_row_level_errors(oof, primary, alternate):
    labels = primary[[
        "district_code", "month_key", "spi3", "risk_class",
    ]].rename(columns={
        "spi3": "spi3_primary",
        "risk_class": "primary_label_class",
    })
    alternate_labels = alternate[[
        "district_code", "month_key", "alternate_risk_class",
    ]]
    frame = oof.merge(
        labels,
        on=["district_code", "month_key"],
        how="left",
        validate="many_to_one",
    ).merge(
        alternate_labels,
        on=["district_code", "month_key"],
        how="left",
        validate="many_to_one",
    )
    if frame["primary_label_class"].isna().any():
        raise ValueError("Some OOF rows do not match a valid primary SPI label")
    if not frame["risk_class"].eq(frame["primary_label_class"]).all():
        raise ValueError("OOF target does not match the primary SPI label")
    frame["primary_alternate_label_agreement"] = frame["risk_class"].eq(
        frame["alternate_risk_class"]
    )
    return frame.drop(columns=["primary_label_class"])


def run_analysis(
    oof_path=OOF_PATH,
    labels_path=LABEL_PATH,
    alternate_labels_path=ALTERNATE_LABEL_PATH,
    threshold_sweep_path=SWEEP_PATH,
    v3_summary_path=V3_SUMMARY_PATH,
    output_dir=OUTPUT_DIR,
):
    paths = {
        "rolling_temporal_oof_probabilities": Path(oof_path),
        "training_only_threshold_sweep": Path(threshold_sweep_path),
        "v3_summary": Path(v3_summary_path),
        "primary_spi_labels": Path(labels_path),
        "alternate_spi_labels": Path(alternate_labels_path),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required error-analysis input is missing: {path}")

    oof = load_oof(paths["rolling_temporal_oof_probabilities"])
    primary, alternate = load_training_labels(
        paths["primary_spi_labels"],
        paths["alternate_spi_labels"],
    )
    errors = prepare_row_level_errors(oof, primary, alternate)
    label_distribution = training_label_distribution(primary, oof)
    baseline_summary, baseline_transitions, baseline_joined = baseline_sensitivity(
        primary, alternate
    )

    all_confusion = grouped_confusion_rows(errors, ["model"])
    yearly_confusion = grouped_confusion_rows(
        errors, ["model", "validation_year"]
    )
    all_errors = grouped_error_rows(errors, ["model"])
    yearly_errors = grouped_error_rows(
        errors, ["model", "validation_year"]
    )
    probability_rows = probability_separation_rows(errors)
    boundary_rows = spi_boundary_sensitivity(primary)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "argmax_oof_predictions": output_dir / "oof_argmax_predictions.csv",
        "confusion_by_model": output_dir / "confusion_by_model.csv",
        "confusion_by_model_year": output_dir / "confusion_by_model_year.csv",
        "moderate_high_errors_by_model": output_dir / "moderate_high_errors_by_model.csv",
        "moderate_high_errors_by_model_year": output_dir / "moderate_high_errors_by_model_year.csv",
        "probability_separation": output_dir / "probability_separation_by_truth_class.csv",
        "high_distribution": output_dir / "high_label_distribution_by_district_year.csv",
        "baseline_sensitivity": output_dir / "spi_baseline_sensitivity_training.csv",
        "baseline_transitions": output_dir / "spi_baseline_class_transitions_training.csv",
        "boundary_sensitivity": output_dir / "spi_class_boundary_proximity_training.csv",
    }
    errors.to_csv(outputs["argmax_oof_predictions"], index=False, encoding="utf-8-sig")
    all_confusion.to_csv(outputs["confusion_by_model"], index=False, encoding="utf-8-sig")
    yearly_confusion.to_csv(
        outputs["confusion_by_model_year"], index=False, encoding="utf-8-sig"
    )
    all_errors.to_csv(
        outputs["moderate_high_errors_by_model"], index=False, encoding="utf-8-sig"
    )
    yearly_errors.to_csv(
        outputs["moderate_high_errors_by_model_year"],
        index=False,
        encoding="utf-8-sig",
    )
    probability_rows.to_csv(
        outputs["probability_separation"], index=False, encoding="utf-8-sig"
    )
    label_distribution.to_csv(
        outputs["high_distribution"], index=False, encoding="utf-8-sig"
    )
    baseline_summary.to_csv(
        outputs["baseline_sensitivity"], index=False, encoding="utf-8-sig"
    )
    baseline_transitions.to_csv(
        outputs["baseline_transitions"], index=False, encoding="utf-8-sig"
    )
    boundary_rows.to_csv(
        outputs["boundary_sensitivity"], index=False, encoding="utf-8-sig"
    )

    with paths["v3_summary"].open("r", encoding="utf-8") as source:
        v3_summary = json.load(source)
    v3_input_names = (
        "rolling_temporal_oof_probabilities",
        "training_only_threshold_sweep",
        "v3_summary",
    )
    v3_input_integrity = {
        key: {
            "path": str(paths[key]),
            "size_bytes": paths[key].stat().st_size,
            "sha256": sha256_file(paths[key]),
        }
        for key in v3_input_names
    }
    label_counts = (
        label_distribution[["low_count", "moderate_count", "high_count"]]
        .sum()
        .astype(int)
        .to_dict()
    )
    oof_class_counts = (
        errors.loc[errors["model"].eq(sorted(errors["model"].unique())[0])]
        ["risk_class"]
        .value_counts()
        .reindex(CLASS_IDS, fill_value=0)
        .astype(int)
        .to_dict()
    )
    model_error_summary = all_errors.to_dict(orient="records")
    baseline_agreement = float(baseline_joined["risk_class"].eq(
        baseline_joined["alternate_risk_class"]
    ).mean())
    summary = {
        "status": "training_oof_error_analysis_only",
        "temporal_holdout_evaluated": False,
        "v3_status": v3_summary.get("status"),
        "precision_floors": {
            CLASS_LABELS[class_id]: PRECISION_FLOORS[class_id]
            for class_id in (1, 2)
        },
        "decision_rule": (
            "Unthresholded argmax of saved rolling temporal OOF probabilities; "
            "no threshold search, model fitting, or holdout use in this analysis."
        ),
        "training_years": list(config.TRAIN_YEARS),
        "oof_validation_years": sorted(errors["validation_year"].unique().tolist()),
        "oof_rows_per_model": {
            str(model): int(count)
            for model, count in errors.groupby("model").size().items()
        },
        "primary_training_label_counts": {
            CLASS_LABELS[class_id]: int(label_counts[
                {0: "low_count", 1: "moderate_count", 2: "high_count"}[class_id]
            ])
            for class_id in CLASS_IDS
        },
        "rolling_oof_label_counts_per_model": {
            CLASS_LABELS[class_id]: int(oof_class_counts[class_id])
            for class_id in CLASS_IDS
        },
        "moderate_high_error_summary_unthresholded_argmax": model_error_summary,
        "primary_vs_alternate_spi_baseline_training_agreement": {
            "common_rows": int(len(baseline_joined)),
            "agreement": baseline_agreement,
            "agreement_by_class": baseline_summary.groupby(
                "primary_class_name"
            ).apply(
                lambda group: float(
                    np.average(
                        group["class_agreement"],
                        weights=group["common_rows"],
                    )
                ),
                include_groups=False,
            ).to_dict(),
        },
        "interpretation_limits": [
            "The saved OOF probabilities use satellite/environment predictors, but this analysis does not estimate causal feature effects or prove feature insufficiency.",
            "SPI boundary proximity and agreement between two climatology periods measure label sensitivity, not calibrated label-error probabilities.",
            "CHIRPS SPI-3 is a rainfall-derived reference, not an independent field or agricultural-impact truth; the existing two-station rainfall comparison is not district-level SPI validation.",
            "Do not promote this classifier or infer performance on 2024-2026 from this training-only analysis.",
        ],
        "v3_inputs_sha256": v3_input_integrity,
        "outputs": {key: str(path) for key, path in outputs.items()},
    }
    summary_path = output_dir / "temporal_recall_error_analysis_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Training-only error analysis written to: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"V3 status remains: {summary['v3_status']}")
    print("Temporal holdout evaluated: false")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze saved training-only drought classifier OOF errors without "
            "threshold tuning or temporal holdout evaluation."
        )
    )
    parser.add_argument("--oof", type=Path, default=OOF_PATH)
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--alternate-labels", type=Path, default=ALTERNATE_LABEL_PATH)
    parser.add_argument("--threshold-sweep", type=Path, default=SWEEP_PATH)
    parser.add_argument("--v3-summary", type=Path, default=V3_SUMMARY_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    run_analysis(
        oof_path=args.oof,
        labels_path=args.labels,
        alternate_labels_path=args.alternate_labels,
        threshold_sweep_path=args.threshold_sweep,
        v3_summary_path=args.v3_summary,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
