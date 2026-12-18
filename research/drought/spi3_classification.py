import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

import config


ROOT = Path(__file__).resolve().parents[2]
PREDICTOR_PATH = ROOT / "06_processed" / "district_month_rice_weighted.csv"
PRECIPITATION_PATH = ROOT / "06_processed" / "chirps_3month_district.csv"
OUTPUT_DIR = ROOT / "09_results" / "spi3_drought_classification"
BASELINE_START = config.SPI_BASELINE_START
BASELINE_END = config.SPI_BASELINE_END
TRAIN_YEARS = list(config.TRAIN_YEARS)
TEST_YEARS = list(config.TEST_YEARS)
CLASSES = [0, 1, 2, 3]
CLASS_NAMES = {
    0: "no_meteorological_drought_spi_gt_minus_1",
    1: "moderate_drought_minus_1_to_minus_1_49",
    2: "severe_drought_minus_1_5_to_minus_1_99",
    3: "extreme_drought_spi_le_minus_2",
}

# Rainfall and its derivatives are intentionally absent: rainfall generates SPI-3 labels.
BASE_FEATURES = [
    "s1_vv_db_rice_weighted_mean",
    "s1_vh_db_rice_weighted_mean",
    "s1_vv_vh_linear_ratio_rice_weighted_mean",
    "ndvi_rice_weighted_mean",
    "ndmi_rice_weighted_mean",
    "evi_rice_weighted_mean",
    "lswi_rice_weighted_mean",
    "temperature_c_mean_rice_weighted_mean",
    "temperature_c_max_rice_weighted_mean",
    "soil_temperature_c_level1_rice_weighted_mean",
    "potential_evaporation_mm_rice_weighted_mean",
    "total_evaporation_mm_rice_weighted_mean",
]
CORE_FEATURE_COVERAGE = {
    "temperature_c_mean_rice_weighted_mean": "temperature_c_mean_valid_rice_area_fraction",
}
ALL_FEATURE_COVERAGE = {
    feature: feature.removesuffix("_rice_weighted_mean") + "_valid_rice_area_fraction"
    for feature in BASE_FEATURES
}


def fit_spi_distribution(baseline_values, minimum_samples=30):
    values = np.asarray(baseline_values, dtype=float)
    values = values[np.isfinite(values) & (values >= 0)]
    if values.size < minimum_samples:
        raise ValueError(f"SPI baseline needs at least {minimum_samples} valid values; found {values.size}")
    positive = values[values > 0]
    if positive.size < minimum_samples:
        raise ValueError("Too few positive precipitation totals to fit a gamma distribution")
    zero_probability = float(np.count_nonzero(values == 0) / values.size)
    shape, _, scale = gamma.fit(positive, floc=0)
    if not np.isfinite(shape) or not np.isfinite(scale) or shape <= 0 or scale <= 0:
        raise ValueError(f"Invalid fitted gamma parameters: shape={shape}, scale={scale}")
    return {
        "shape": float(shape),
        "scale": float(scale),
        "zero_probability": zero_probability,
        "sample_count": int(values.size),
        "positive_count": int(positive.size),
    }


def precipitation_to_spi(values, parameters):
    values = np.asarray(values, dtype=float)
    cdf = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values) & (values >= 0)
    cdf[valid] = parameters["zero_probability"] + (
        1 - parameters["zero_probability"]
    ) * gamma.cdf(values[valid], a=parameters["shape"], loc=0, scale=parameters["scale"])
    epsilon = 1.0 / (2 * parameters["sample_count"])
    return norm.ppf(np.clip(cdf, epsilon, 1 - epsilon))


def spi_drought_class(spi_values):
    values = np.asarray(spi_values, dtype=float)
    labels = np.full(values.shape, -1, dtype=np.int8)
    valid = np.isfinite(values)
    labels[valid] = np.select(
        [values[valid] > -1.0, values[valid] > -1.5, values[valid] > -2.0],
        [0, 1, 2],
        default=3,
    ).astype(np.int8)
    return labels


def build_spi_labels(precipitation, baseline_start=BASELINE_START, baseline_end=BASELINE_END):
    required = {
        "district_code", "district_name", "month", "precip_3m_mm",
        "valid_pixel", "expected_days_3m", "chirps_image_count_3m",
    }
    missing = sorted(required.difference(precipitation.columns))
    if missing:
        raise ValueError(f"CHIRPS export is missing columns: {missing}")
    frame = precipitation.copy()
    frame["district_code"] = frame["district_code"].astype(str)
    frame["month"] = pd.to_datetime(frame["month"], format="%Y-%m", errors="raise")
    frame["year"] = frame["month"].dt.year
    for column in ("precip_3m_mm", "valid_pixel", "expected_days_3m", "chirps_image_count_3m"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(["district_code", "month"]).any():
        raise ValueError("Duplicate district-month rows in CHIRPS export")

    expected = frame["expected_days_3m"]
    adequate = (
        frame["valid_pixel"].ge(0.9)
        & frame["chirps_image_count_3m"].ge(0.9 * expected)
        & frame["precip_3m_mm"].ge(0)
    )
    frame.loc[~adequate, "precip_3m_mm"] = np.nan
    frame["calendar_month"] = frame["month"].dt.month
    frame["spi3"] = np.nan
    parameters_by_group = {}

    for (district, calendar_month), indices in frame.groupby(
        ["district_code", "calendar_month"], sort=True
    ).groups.items():
        subset = frame.loc[indices]
        baseline = subset.loc[
            subset["year"].between(baseline_start, baseline_end), "precip_3m_mm"
        ].to_numpy(dtype=float)
        if np.count_nonzero(np.isfinite(baseline)) < 30:
            raise ValueError(
                f"Insufficient {baseline_start}-{baseline_end} baseline for district {district}, "
                f"calendar month {calendar_month}: {np.count_nonzero(np.isfinite(baseline))}"
            )
        parameters = fit_spi_distribution(baseline)
        valid_values = subset["precip_3m_mm"].to_numpy(dtype=float)
        frame.loc[indices, "spi3"] = precipitation_to_spi(valid_values, parameters)
        parameters_by_group[f"{district}|{calendar_month:02d}"] = parameters

    frame["spi3_class"] = spi_drought_class(frame["spi3"])
    frame.loc[frame["spi3_class"] < 0, "spi3_class"] = np.nan
    frame["spi3_class_name"] = frame["spi3_class"].map(
        lambda value: CLASS_NAMES[int(value)] if pd.notna(value) else ""
    )
    frame["baseline_start_year"] = baseline_start
    frame["baseline_end_year"] = baseline_end
    frame["label_status"] = np.where(frame["spi3"].notna(), "valid", "missing_or_incomplete")
    return frame, parameters_by_group


def load_model_samples(labels, predictor_path=PREDICTOR_PATH):
    predictors = pd.read_csv(predictor_path, dtype={"district_code": str})
    required_predictor_columns = {
        "month", "year", "district_code", "district_name", "mask_year", "mask_status",
        "rice_area_stack_grid_km2", *BASE_FEATURES, *ALL_FEATURE_COVERAGE.values(),
        *CORE_FEATURE_COVERAGE.values(),
    }
    missing = sorted(required_predictor_columns.difference(predictors.columns))
    if missing:
        raise ValueError(f"District-month predictor table is missing columns: {missing}")
    predictors["month"] = pd.to_datetime(predictors["month"], format="%Y-%m", errors="raise")
    predictors["year"] = predictors["month"].dt.year
    predictors = predictors.loc[predictors["district_code"] != "BOUNDARY_UNALLOCATED"].copy()
    labels = labels.loc[labels["district_code"].astype(str) != "BOUNDARY_UNALLOCATED"].copy()
    labels["district_code"] = labels["district_code"].astype(str)
    predictors["district_code"] = predictors["district_code"].astype(str)
    samples = predictors.merge(
        labels[["district_code", "month", "precip_3m_mm", "valid_pixel", "spi3", "spi3_class",
                "spi3_class_name", "label_status", "baseline_start_year", "baseline_end_year"]],
        on=["district_code", "month"],
        how="left",
        validate="one_to_one",
    )
    samples = samples.loc[samples["year"].isin(TRAIN_YEARS + TEST_YEARS)].copy()
    samples["spi3_class"] = pd.to_numeric(samples["spi3_class"], errors="coerce")
    samples["rice_area_stack_grid_km2"] = pd.to_numeric(samples["rice_area_stack_grid_km2"], errors="coerce")
    for feature, coverage_column in ALL_FEATURE_COVERAGE.items():
        samples[feature] = pd.to_numeric(samples[feature], errors="coerce")
        coverage = pd.to_numeric(samples[coverage_column], errors="coerce").fillna(0)
        samples.loc[coverage < 0.8, feature] = np.nan
    for feature, coverage_column in CORE_FEATURE_COVERAGE.items():
        samples = samples.loc[pd.to_numeric(samples[coverage_column], errors="coerce").ge(0.8)]
    samples = samples.loc[
        samples["spi3_class"].isin(CLASSES)
        & samples["rice_area_stack_grid_km2"].gt(0)
    ].copy()
    samples["calendar_month"] = samples["month"].dt.month
    samples["month_sin"] = np.sin(2 * np.pi * samples["calendar_month"] / 12)
    samples["month_cos"] = np.cos(2 * np.pi * samples["calendar_month"] / 12)
    features = BASE_FEATURES + ["month_sin", "month_cos"]
    for feature in features:
        samples[feature] = pd.to_numeric(samples[feature], errors="coerce")
    if not np.isfinite(samples["rice_area_stack_grid_km2"].to_numpy(dtype=float)).all():
        raise ValueError("Rice-area sample weights contain non-finite values")
    if np.isinf(samples[features].to_numpy(dtype=float)).any():
        raise ValueError("Predictor matrix contains infinite values")
    if samples.empty:
        raise RuntimeError("No valid labeled district-month rows remain after coverage checks")
    return samples, features


def metric_records(y_true, y_pred, weights, year, fold, model_name):
    rows = []
    for weighting in ("district_month_equal", "rice_area_weighted"):
        selected_weights = None if weighting == "district_month_equal" else weights
        matrix = confusion_matrix(y_true, y_pred, labels=CLASSES, sample_weight=selected_weights)
        supports = matrix.sum(axis=1)
        predicted_supports = matrix.sum(axis=0)
        true_positives = np.diag(matrix)
        precision = np.divide(true_positives, predicted_supports, out=np.zeros(len(CLASSES)), where=predicted_supports > 0)
        recall = np.divide(true_positives, supports, out=np.zeros(len(CLASSES)), where=supports > 0)
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(CLASSES)), where=(precision + recall) > 0)
        support_total = supports.sum()
        macro_precision = float(np.mean(precision))
        macro_recall = float(np.mean(recall))
        macro_f1 = float(np.mean(f1))
        weighted_precision = float(np.average(precision, weights=supports)) if support_total else 0.0
        weighted_recall = float(np.average(recall, weights=supports)) if support_total else 0.0
        weighted_f1 = float(np.average(f1, weights=supports)) if support_total else 0.0
        row = {
            "year": int(year), "fold": str(fold), "model": model_name, "weighting": weighting,
            "sample_count": int(len(y_true)),
            "accuracy": float(true_positives.sum() / support_total) if support_total else 0.0,
            "balanced_accuracy": float(np.mean(recall[supports > 0])) if np.any(supports > 0) else 0.0,
            "macro_precision": macro_precision, "macro_recall": macro_recall,
            "macro_f1": macro_f1, "weighted_precision": weighted_precision,
            "weighted_recall": weighted_recall, "weighted_f1": weighted_f1,
        }
        for index, class_id in enumerate(CLASSES):
            row[f"class_{class_id}_{CLASS_NAMES[class_id]}_precision"] = float(precision[index])
            row[f"class_{class_id}_{CLASS_NAMES[class_id]}_recall"] = float(recall[index])
            row[f"class_{class_id}_{CLASS_NAMES[class_id]}_f1"] = float(f1[index])
            row[f"class_{class_id}_{CLASS_NAMES[class_id]}_support"] = float(supports[index])
        for true_index, true_class in enumerate(CLASSES):
            for pred_index, pred_class in enumerate(CLASSES):
                row[f"cm_true_{true_class}_pred_{pred_class}"] = float(matrix[true_index, pred_index])
        rows.append(row)
    return rows


def train_evaluate(samples, features):
    train = samples.loc[samples["year"].isin(TRAIN_YEARS)].copy()
    test_pool = samples.loc[samples["year"].isin(TEST_YEARS)].copy()
    if train.empty or test_pool.empty:
        raise RuntimeError(
            f"Need labeled train rows in {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)} and evaluation rows in {min(TEST_YEARS)}-{max(TEST_YEARS)}"
        )
    if train["spi3_class"].nunique() < 2:
        raise RuntimeError("Training data contain fewer than two SPI drought classes")
    districts = np.array(sorted(samples["district_code"].unique()), dtype=object)
    if len(districts) < 5:
        raise RuntimeError(f"Spatial GroupKFold requires at least five districts; found {len(districts)}")

    metrics = []
    predictions = []
    tested_districts = []
    splitter = GroupKFold(n_splits=5)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(districts, groups=districts), start=1):
        train_districts = districts[train_idx].tolist()
        test_districts = districts[test_idx].tolist()
        tested_districts.extend(test_districts)
        fold_train = train.loc[train["district_code"].isin(train_districts)].copy()
        if set(fold_train["district_code"]).intersection(test_districts):
            raise RuntimeError(f"Spatial leakage in fold {fold}")
        if fold_train["spi3_class"].nunique() < 2:
            raise RuntimeError(f"Fold {fold} training set contains fewer than two classes")
        x_train = fold_train[features]
        y_train = fold_train["spi3_class"].astype(int).to_numpy()
        rice_weights = fold_train["rice_area_stack_grid_km2"].to_numpy(dtype=float)
        balanced_weights = compute_sample_weight("balanced", y_train) * rice_weights
        model = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=7,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        )
        model.fit(x_train, y_train, sample_weight=balanced_weights)
        class_area = fold_train.groupby("spi3_class")["rice_area_stack_grid_km2"].sum()
        majority_class = int(class_area.idxmax())

        for year in TEST_YEARS:
            test = test_pool.loc[
                test_pool["year"].eq(year) & test_pool["district_code"].isin(test_districts)
            ].copy()
            if test.empty:
                continue
            y_true = test["spi3_class"].astype(int).to_numpy()
            y_pred = model.predict(test[features]).astype(int)
            baseline = np.full(len(test), majority_class, dtype=int)
            weights = test["rice_area_stack_grid_km2"].to_numpy(dtype=float)
            metrics.extend(metric_records(y_true, y_pred, weights, year, fold, "HistGradientBoosting_spi3"))
            metrics.extend(metric_records(y_true, baseline, weights, year, fold, "TrainingMajorityBaseline"))
            for position, (_, row) in enumerate(test.iterrows()):
                predictions.append({
                    "fold": fold, "month": row["month"].strftime("%Y-%m"), "year": int(year),
                    "district_code": row["district_code"], "district_name": row["district_name"],
                    "mask_year": int(row["mask_year"]), "mask_status": row["mask_status"],
                    "precip_3m_mm_label_source": float(row["precip_3m_mm"]),
                    "valid_pixel_fraction_label_source": float(row["valid_pixel"]),
                    "spi3_reference": float(row["spi3"]), "reference_class": int(y_true[position]),
                    "reference_class_name": CLASS_NAMES[int(y_true[position])],
                    "predicted_class": int(y_pred[position]),
                    "predicted_class_name": CLASS_NAMES[int(y_pred[position])],
                    "majority_baseline_class": majority_class,
                    "prediction_correct": bool(y_pred[position] == y_true[position]),
                    "baseline_prediction_correct": bool(baseline[position] == y_true[position]),
                    "rice_area_stack_grid_km2": float(weights[position]),
                    "evaluation_note": "partial_2026_chirps_through_october" if year == 2026 else "later_year_spatial_holdout",
                })
        print(f"Completed spatial fold {fold}/5; held-out districts={len(test_districts)}", flush=True)

    if sorted(tested_districts) != sorted(districts.tolist()):
        raise RuntimeError("Every modeled district must be held out exactly once")
    prediction_frame = pd.DataFrame(predictions)
    observed_test_districts = set(test_pool["district_code"].unique())
    if set(prediction_frame["district_code"].unique()) != observed_test_districts:
        raise RuntimeError("Some districts with test labels did not receive out-of-fold predictions")
    for year in TEST_YEARS:
        year_rows = prediction_frame.loc[prediction_frame["year"] == year]
        if year_rows.empty:
            continue
        truth = year_rows["reference_class"].to_numpy(dtype=int)
        weights = year_rows["rice_area_stack_grid_km2"].to_numpy(dtype=float)
        metrics.extend(metric_records(
            truth, year_rows["predicted_class"].to_numpy(dtype=int), weights, year, "all_folds", "HistGradientBoosting_spi3"
        ))
        metrics.extend(metric_records(
            truth, year_rows["majority_baseline_class"].to_numpy(dtype=int), weights, year, "all_folds", "TrainingMajorityBaseline"
        ))
    return pd.DataFrame(metrics), prediction_frame


def main():
    parser = argparse.ArgumentParser(description="Build SPI-3 labels and evaluate a non-rainfall drought classifier.")
    parser.add_argument("--precipitation", type=Path, default=PRECIPITATION_PATH)
    parser.add_argument("--predictors", type=Path, default=PREDICTOR_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.precipitation.exists():
        raise FileNotFoundError(
            f"Missing CHIRPS export {args.precipitation}. First run "
            "python -m pipelines.gee.export_chirps_spi3_precipitation "
            "and download its CSV from Google Drive to 06_processed/chirps_3month_district.csv."
        )
    if not args.predictors.exists():
        raise FileNotFoundError(f"Missing predictor table: {args.predictors}")

    raw = pd.read_csv(args.precipitation)
    labels, spi_parameters = build_spi_labels(raw)
    labels_path = args.output_dir / "spi3_district_month_labels.csv"
    labels.to_csv(labels_path, index=False, encoding="utf-8-sig")
    parameter_path = args.output_dir / "spi3_gamma_parameters.json"
    parameter_path.write_text(json.dumps(spi_parameters, indent=2), encoding="utf-8")

    samples, features = load_model_samples(labels, args.predictors)
    metrics, predictions = train_evaluate(samples, features)
    metrics["spi_baseline_period"] = f"{BASELINE_START}-{BASELINE_END}"
    predictions["spi_baseline_period"] = f"{BASELINE_START}-{BASELINE_END}"

    sensitivity_start, sensitivity_end = config.SPI_SENSITIVITY_START, config.SPI_SENSITIVITY_END
    sensitivity_labels, sensitivity_parameters = build_spi_labels(
        raw, baseline_start=sensitivity_start, baseline_end=sensitivity_end
    )
    sensitivity_label_path = args.output_dir / "spi3_district_month_labels_1991_2020.csv"
    sensitivity_labels.to_csv(sensitivity_label_path, index=False, encoding="utf-8-sig")
    sensitivity_parameter_path = args.output_dir / "spi3_gamma_parameters_1991_2020.json"
    sensitivity_parameter_path.write_text(json.dumps(sensitivity_parameters, indent=2), encoding="utf-8")
    sensitivity_samples, sensitivity_features = load_model_samples(sensitivity_labels, args.predictors)
    sensitivity_metrics, sensitivity_predictions = train_evaluate(sensitivity_samples, sensitivity_features)
    sensitivity_metrics["spi_baseline_period"] = f"{sensitivity_start}-{sensitivity_end}"
    sensitivity_predictions["spi_baseline_period"] = f"{sensitivity_start}-{sensitivity_end}"

    metrics = pd.concat([metrics, sensitivity_metrics], ignore_index=True)
    predictions = pd.concat([predictions, sensitivity_predictions], ignore_index=True)
    metrics_path = args.output_dir / "spi3_classification_metrics.csv"
    predictions_path = args.output_dir / "spi3_classification_predictions.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    base_eval = labels.loc[labels["year"].isin(TEST_YEARS), ["district_code", "month", "spi3_class"]]
    sensitivity_eval = sensitivity_labels.loc[
        sensitivity_labels["year"].isin(TEST_YEARS), ["district_code", "month", "spi3_class"]
    ]
    baseline_comparison = base_eval.merge(
        sensitivity_eval, on=["district_code", "month"], suffixes=("_1981_2020", "_1991_2020"), validate="one_to_one"
    ).dropna()
    sensitivity_summary = {
        "primary_baseline_period_years": [BASELINE_START, BASELINE_END],
        "alternate_baseline_period_years": [sensitivity_start, sensitivity_end],
        "common_evaluation_rows": int(len(baseline_comparison)),
        "class_agreement": float(
            baseline_comparison["spi3_class_1981_2020"].eq(baseline_comparison["spi3_class_1991_2020"]).mean()
        ) if not baseline_comparison.empty else None,
        "class_agreement_by_year": {
            str(int(year)): {
                "common_rows": int(len(group)),
                "agreement": float(
                    group["spi3_class_1981_2020"].eq(group["spi3_class_1991_2020"]).mean()
                ),
            }
            for year, group in baseline_comparison.groupby(baseline_comparison["month"].dt.year)
        } if not baseline_comparison.empty else {},
    }
    sensitivity_summary_path = args.output_dir / "spi3_baseline_sensitivity.json"
    sensitivity_summary_path.write_text(json.dumps(sensitivity_summary, indent=2), encoding="utf-8")

    summary = {
        "target": "SPI-3 meteorological drought class derived from district-mean CHIRPS v3 DAILY_RNL precipitation",
        "target_interpretation": "Agreement with district-mean CHIRPS-derived SPI-3; rainfall is averaged over the district polygon, not rice-only pixels, and is not field-verified agricultural drought impact. DAILY_RNL uses ERA5 daily precipitation to partition pentadal CHIRPS-v3 totals.",
        "spi_reference_period_years": [BASELINE_START, BASELINE_END],
        "spi_distribution": "Two-parameter gamma fitted by maximum likelihood to positive 3-month rainfall totals; zero-rainfall probability accounted for; transformed to standard normal probabilities.",
        "minimum_baseline_samples_per_district_calendar_month": 30,
        "classes": {
            str(key): {"name": CLASS_NAMES[key], "definition": definition}
            for key, definition in {
                0: "SPI > -1.0 (no meteorological drought; includes near-normal/wetter)",
                1: "-1.5 < SPI <= -1.0 (moderate drought)",
                2: "-2.0 < SPI <= -1.5 (severe drought)",
                3: "SPI <= -2.0 (extreme drought)",
            }.items()
        },
        "spatial_temporal_split": (
            f"5-fold GroupKFold by district; classifier trains on {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)} "
            f"and tests only on held-out districts in {min(TEST_YEARS)}-{max(TEST_YEARS)}."
        ),
        "training_years": TRAIN_YEARS,
        "evaluation_years": TEST_YEARS,
        "evaluation_samples_by_year": {
            str(year): int((predictions.loc[
                predictions["spi_baseline_period"] == f"{BASELINE_START}-{BASELINE_END}", "year"
            ] == year).sum()) for year in TEST_YEARS
        },
        "valid_spi_labels_by_year": {
            str(year): int(labels.loc[labels["year"] == year, "spi3_class"].notna().sum())
            for year in sorted(set(TRAIN_YEARS + TEST_YEARS))
        },
        "evaluation_class_prevalence_by_year": {
            str(year): {
                CLASS_NAMES[class_id]: int(
                    ((predictions["year"] == year)
                     & (predictions["spi_baseline_period"] == f"{BASELINE_START}-{BASELINE_END}")
                     & (predictions["reference_class"] == class_id)).sum()
                )
                for class_id in CLASSES
            }
            for year in TEST_YEARS
        },
        "baseline_sensitivity": sensitivity_summary,
        "references": [
            {
                "title": "CHIRPS v3 Daily Reanalysis dataset catalog (Earth Engine)",
                "url": "https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_DAILY_RNL",
                "used_for": "Dataset availability, cadence, native resolution, version, and public-domain terms; daily ERA5 precipitation partitions pentadal CHIRPS-v3 totals.",
            },
            {
                "title": "Standardized Precipitation Index User Guide",
                "citation": "World Meteorological Organization, 2012, WMO-No. 1090.",
                "url": "https://library.wmo.int/records/item/39629-standardized-precipitation-index-user-guide",
                "used_for": "SPI method and standard precipitation-deficit interpretation.",
            },
            {
                "title": "Standardized Precipitation Index (SPI)",
                "url": "https://climatedataguide.ucar.edu/climate-data/standardized-precipitation-index-spi",
                "used_for": "Gamma-distribution method and minimum-length discussion for the reference series.",
            },
        ],
        "features": features,
        "excluded_predictor_families": [
            "CHIRPS precipitation, all rainfall windows, rainfall anomaly, SPI and other CHIRPS-derived features",
            "SMAP soil moisture",
        ],
        "coverage_rules": {
            "label_valid_pixel_fraction_min": 0.9,
            "valid_CHIRPS_days_min_fraction_of_3_month_window": 0.9,
            "core_predictor_rice_area_coverage_min": 0.8,
            "null_label_policy": "Dropped; never imputed",
        },
        "limitations": [
            "CHIRPS v3 DAILY_RNL provides daily precipitation from 1981; this yields a 40-year 1981-2020 baseline, below the 50-year sample recommendation cited in climate literature. Run a 1991-2020 sensitivity analysis and report baseline sensitivity.",
            "Evaluation is against district-mean CHIRPS-derived SPI-3, not an independent drought-impact or field reference; the target rainfall is not restricted to rice pixels.",
            "DAILY_RNL uses ERA5 daily precipitation to partition pentadal CHIRPS-v3 totals; results are therefore not independent of that rainfall input, which is not used as a model predictor.",
            "Same-month Sentinel and ERA5 predictors support nowcasting/agreement, not advance forecasting.",
            "2025-2026 rice weights use the fixed 2024 rice mask; 2026 CHIRPS v3 DAILY_RNL data end 2026-10-31 in the checked GEE catalog.",
            "SRTM static terrain features are omitted because the current district-month predictor table has no verified district-level terrain summaries.",
            "Spatial CV tests new districts and later years jointly; metrics must be read with sample coverage, class prevalence, and baseline results.",
        ],
        "outputs": {
            "labels": str(labels_path), "gamma_parameters": str(parameter_path),
            "sensitivity_labels": str(sensitivity_label_path),
            "sensitivity_parameters": str(sensitivity_parameter_path),
            "baseline_sensitivity": str(sensitivity_summary_path),
            "metrics": str(metrics_path), "predictions": str(predictions_path),
        },
    }
    summary_path = args.output_dir / "spi3_classification_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote SPI-3 labels: {labels_path}")
    print(f"Wrote classification metrics: {metrics_path}")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
