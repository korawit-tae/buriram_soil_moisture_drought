import argparse
import calendar
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "06_processed" / "district_month_rice_weighted.csv"
DEFAULT_OUTPUT_DIR = ROOT / "09_results" / "climatology_baseline"
TEMPORAL_PREDS_PATH = ROOT / "09_results" / "soil_moisture_regression" / "heldout_predictions.csv"
NESTED_OOF_PREDS_PATH = (
    ROOT / "09_results" / "soil_moisture_regression" / "nested_model_benchmark" / "outer_spatial_oof_predictions.csv"
)
SPATIAL_CV_PREDS_PATH = (
    ROOT / "09_results" / "soil_moisture_regression" / "spatial_cross_validation" / "spatial_cross_validation_predictions.csv"
)

TARGET = "sm_surface_mean_rice_weighted_mean"
TARGET_COVERAGE = "sm_surface_mean_valid_rice_area_fraction"
TARGET_COUNT = "smap_valid_obs_count_rice_weighted_mean"
AREA_WEIGHT = "rice_area_stack_grid_km2"


def expected_days_in_month(month_str):
    year, month_number = (int(part) for part in month_str.split("-"))
    return calendar.monthrange(year, month_number)[1]


def load_smap_eligible_samples(input_path):
    if not input_path.exists():
        raise FileNotFoundError(f"Missing district-month table: {input_path}")
    frame = pd.read_csv(input_path)
    required = {"month", "year", "district_code", "district_name", TARGET, TARGET_COVERAGE, TARGET_COUNT, AREA_WEIGHT}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"District-month table is missing required columns: {missing}")

    frame = frame.loc[frame["district_code"] != "BOUNDARY_UNALLOCATED"].copy()
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
    frame["month_number"] = frame["month"].str[-2:].astype(int)
    for col in (TARGET, TARGET_COVERAGE, TARGET_COUNT, AREA_WEIGHT):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")

    expected_obs = frame["month"].map(lambda value: expected_days_in_month(value) * 8)
    eligible = (
        frame["year"].notna()
        & (frame[TARGET_COUNT] >= 0.9 * expected_obs)
        & (frame[TARGET_COVERAGE] >= 0.99)
        & (frame[AREA_WEIGHT] > 0)
        & frame[TARGET].between(0, 1, inclusive="both")
    )
    samples = frame.loc[eligible].copy()
    samples["year"] = samples["year"].astype(int)
    if samples.empty:
        raise RuntimeError("No eligible SMAP samples found after coverage checks")
    return samples


def weighted_average(values, weights=None):
    if weights is None:
        return float(np.mean(values))
    return float(np.average(values, weights=weights))


def weighted_pearson_r(x, y, weights=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is None:
        w = np.ones(len(x), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    w_sum = np.sum(w)
    if w_sum <= 0 or len(x) < 2:
        return np.nan
    mx = np.sum(w * x) / w_sum
    my = np.sum(w * y) / w_sum
    dx = x - mx
    dy = y - my
    vx = np.sum(w * dx * dx)
    vy = np.sum(w * dy * dy)
    if vx <= 1e-15 or vy <= 1e-15:
        return np.nan
    return float(np.sum(w * dx * dy) / np.sqrt(vx * vy))


def anomaly_r2(y_true, y_pred, clim, weights=None):
    y_anom = np.asarray(y_true, dtype=float) - np.asarray(clim, dtype=float)
    p_anom = np.asarray(y_pred, dtype=float) - np.asarray(clim, dtype=float)
    if np.allclose(y_anom, np.average(y_anom, weights=weights)):
        return np.nan
    return float(r2_score(y_anom, p_anom, sample_weight=weights))


def compute_metrics_row(
    evaluation_suite,
    split_year,
    model_name,
    weighting,
    y_true,
    y_pred,
    weights,
    month_clim,
    district_month_clim,
):
    selected_weights = weights if weighting == "rice_area_weighted" else None
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=selected_weights)))
    return {
        "evaluation_suite": evaluation_suite,
        "split_year": str(split_year),
        "model": model_name,
        "metric_weighting": weighting,
        "n_district_months": int(len(y_true)),
        "ME_pred_minus_SMAP": float(np.average(y_pred - y_true, weights=selected_weights)),
        "MAE": float(mean_absolute_error(y_true, y_pred, sample_weight=selected_weights)),
        "RMSE": rmse,
        "R2": float(r2_score(y_true, y_pred, sample_weight=selected_weights)),
        "anomaly_pearson_r_vs_month_clim": weighted_pearson_r(
            y_true - month_clim, y_pred - month_clim, selected_weights
        ),
        "anomaly_R2_vs_month_clim": anomaly_r2(y_true, y_pred, month_clim, selected_weights),
        "anomaly_pearson_r_vs_district_month_clim": weighted_pearson_r(
            y_true - district_month_clim, y_pred - district_month_clim, selected_weights
        ),
        "anomaly_R2_vs_district_month_clim": anomaly_r2(
            y_true, y_pred, district_month_clim, selected_weights
        ),
    }


def build_climatology_tables(train_samples):
    global_equal = float(train_samples[TARGET].mean())
    global_weighted = weighted_average(
        train_samples[TARGET].to_numpy(dtype=float),
        train_samples[AREA_WEIGHT].to_numpy(dtype=float),
    )

    monthly_rows = []
    for month_number in range(1, 13):
        sub = train_samples.loc[train_samples["month_number"] == month_number]
        if sub.empty:
            continue
        vals = sub[TARGET].to_numpy(dtype=float)
        wts = sub[AREA_WEIGHT].to_numpy(dtype=float)
        monthly_rows.append({
            "month_number": int(month_number),
            "n_samples": int(len(sub)),
            "n_years": int(sub["year"].nunique()),
            "n_districts": int(sub["district_code"].nunique()),
            "climatology_equal": float(np.mean(vals)),
            "climatology_rice_area_weighted": weighted_average(vals, wts),
            "std_equal": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        })
    monthly_df = pd.DataFrame(monthly_rows)

    month_eq_map = dict(zip(monthly_df["month_number"], monthly_df["climatology_equal"]))
    month_wt_map = dict(zip(monthly_df["month_number"], monthly_df["climatology_rice_area_weighted"]))

    dm_rows = []
    for (district_code, district_name, month_number), sub in train_samples.groupby(
        ["district_code", "district_name", "month_number"], sort=True
    ):
        vals = sub[TARGET].to_numpy(dtype=float)
        wts = sub[AREA_WEIGHT].to_numpy(dtype=float)
        dm_rows.append({
            "district_code": district_code,
            "district_name": district_name,
            "month_number": int(month_number),
            "n_years": int(sub["year"].nunique()),
            "climatology_equal": float(np.mean(vals)),
            "climatology_rice_area_weighted": weighted_average(vals, wts),
            "std_equal": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        })
    dm_df = pd.DataFrame(dm_rows)
    dm_eq_map = {
        (row["district_code"], int(row["month_number"])): row["climatology_equal"]
        for _, row in dm_df.iterrows()
    }
    dm_wt_map = {
        (row["district_code"], int(row["month_number"])): row["climatology_rice_area_weighted"]
        for _, row in dm_df.iterrows()
    }

    return {
        "global_equal": global_equal,
        "global_weighted": global_weighted,
        "monthly_df": monthly_df,
        "dm_df": dm_df,
        "month_eq_map": month_eq_map,
        "month_wt_map": month_wt_map,
        "dm_eq_map": dm_eq_map,
        "dm_wt_map": dm_wt_map,
    }


def evaluate_suite(suite_name, frame, model_col, model_label, clim_data, train_samples):
    df = frame.copy()
    df["month_number"] = df["month"].str[-2:].astype(int)
    df["year"] = df["year"].astype(int)

    # Align anomaly reference with weighting mode when evaluating climatologies.
    month_clim_eq = df["month_number"].map(clim_data["month_eq_map"]).to_numpy(dtype=float)
    month_clim_wt = df["month_number"].map(clim_data["month_wt_map"]).to_numpy(dtype=float)
    dm_clim_eq = np.array([
        clim_data["dm_eq_map"].get((dc, mn), clim_data["month_eq_map"][mn])
        for dc, mn in zip(df["district_code"], df["month_number"])
    ], dtype=float)
    dm_clim_wt = np.array([
        clim_data["dm_wt_map"].get((dc, mn), clim_data["month_wt_map"][mn])
        for dc, mn in zip(df["district_code"], df["month_number"])
    ], dtype=float)

    candidates = [
        (model_label, df[model_col].to_numpy(dtype=float), df[model_col].to_numpy(dtype=float)),
        (
            "TrainingMeanBaseline",
            np.full(len(df), clim_data["global_equal"], dtype=float),
            np.full(len(df), clim_data["global_weighted"], dtype=float),
        ),
        ("MonthClimatology", month_clim_eq, month_clim_wt),
        ("DistrictMonthClimatology", dm_clim_eq, dm_clim_wt),
    ]

    if "fold" in df.columns:
        # Strict spatial out-of-fold month climatology (excludes test-fold districts).
        oof_eq = np.empty(len(df), dtype=float)
        oof_wt = np.empty(len(df), dtype=float)
        for fold, fold_rows in df.groupby("fold"):
            test_districts = set(fold_rows["district_code"].unique())
            fold_train = train_samples.loc[~train_samples["district_code"].isin(test_districts)]
            fold_clim = build_climatology_tables(fold_train)
            idx = df.index.get_indexer(fold_rows.index)
            oof_eq[idx] = fold_rows["month_number"].map(fold_clim["month_eq_map"]).to_numpy(dtype=float)
            oof_wt[idx] = fold_rows["month_number"].map(fold_clim["month_wt_map"]).to_numpy(dtype=float)
        candidates.append(("MonthClimatology_OOF", oof_eq, oof_wt))

    metric_rows = []
    splits = [(str(y), df["year"] == y) for y in sorted(df["year"].unique())]
    splits.append(("2024-2026_pooled", pd.Series(True, index=df.index)))

    for split_label, mask in splits:
        sub = df.loc[mask]
        y_true = sub["smap_true"].to_numpy(dtype=float)
        weights = sub[AREA_WEIGHT].to_numpy(dtype=float)
        pos = df.index.get_indexer(sub.index)

        for name, pred_eq, pred_wt in candidates:
            metric_rows.append(
                compute_metrics_row(
                    suite_name,
                    split_label,
                    name,
                    "district_month_equal",
                    y_true,
                    pred_eq[pos],
                    weights,
                    month_clim_eq[pos],
                    dm_clim_eq[pos],
                )
            )
            metric_rows.append(
                compute_metrics_row(
                    suite_name,
                    split_label,
                    name,
                    "rice_area_weighted",
                    y_true,
                    pred_wt[pos],
                    weights,
                    month_clim_wt[pos],
                    dm_clim_wt[pos],
                )
            )
    return metric_rows


def main():
    parser = argparse.ArgumentParser(
        description="Compute SMAP monthly & district-month climatologies and benchmark against 2024-2026 models."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-start-year", type=int, default=config.TRAIN_START_YEAR)
    parser.add_argument("--train-end-year", type=int, default=config.TRAIN_END_YEAR)
    parser.add_argument("--eval-years", type=int, nargs="+", default=list(config.TEST_YEARS))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_smap_eligible_samples(args.input)
    train_samples = samples.loc[samples["year"].between(args.train_start_year, args.train_end_year)].copy()
    if train_samples.empty:
        raise RuntimeError(
            f"No eligible SMAP samples found in baseline window {args.train_start_year}-{args.train_end_year}"
        )

    actual_train_years = sorted(train_samples["year"].unique().tolist())
    clim_data = build_climatology_tables(train_samples)

    monthly_path = args.output_dir / "climatology_monthly_table.csv"
    dm_path = args.output_dir / "climatology_district_month_table.csv"
    clim_data["monthly_df"].to_csv(monthly_path, index=False, encoding="utf-8-sig")
    clim_data["dm_df"].to_csv(dm_path, index=False, encoding="utf-8-sig")

    all_metrics = []

    # 1. Pure SMAP evaluation set (from district_month_rice_weighted.csv itself, if eval_years exist)
    eval_samples = samples.loc[samples["year"].isin(args.eval_years)].copy()
    if not eval_samples.empty:
        eval_samples = eval_samples.rename(columns={TARGET: "smap_true"})
        # Use MonthClimatology as dummy placeholder column; suite compares baselines directly.
        eval_samples["month_clim_dummy"] = eval_samples["month_number"].map(clim_data["month_wt_map"])
        suite_rows = evaluate_suite(
            "smap_eval_table_baselines_only",
            eval_samples,
            "month_clim_dummy",
            "MonthClimatology_Ref",
            clim_data,
            train_samples,
        )
        all_metrics.extend([r for r in suite_rows if r["model"] != "MonthClimatology_Ref"])

    # 2. Same-district temporal holdout predictions (HistGradientBoosting)
    if TEMPORAL_PREDS_PATH.exists():
        temp_df = pd.read_csv(TEMPORAL_PREDS_PATH).rename(
            columns={"smap_reference_sm_surface": "smap_true"}
        )
        all_metrics.extend(
            evaluate_suite(
                "temporal_same_district_holdout",
                temp_df,
                "predicted_sm_surface",
                "HistGradientBoosting",
                clim_data,
                train_samples,
            )
        )

    # 3. Held-out-district nested model benchmark (ExtraTrees / selected model)
    if NESTED_OOF_PREDS_PATH.exists():
        nested_df = pd.read_csv(NESTED_OOF_PREDS_PATH).rename(
            columns={"smap_reference": "smap_true"}
        )
        all_metrics.extend(
            evaluate_suite(
                "spatial_nested_oof_heldout_districts",
                nested_df,
                "predicted_smap_reference",
                "NestedSpatiallySelectedModel",
                clim_data,
                train_samples,
            )
        )

    # 4. Held-out-district 5-fold Spatial CV (HistGradientBoosting)
    if SPATIAL_CV_PREDS_PATH.exists():
        scv_df = pd.read_csv(SPATIAL_CV_PREDS_PATH).rename(
            columns={"smap_reference_sm_surface": "smap_true"}
        )
        all_metrics.extend(
            evaluate_suite(
                "spatial_5fold_cv_heldout_districts",
                scv_df,
                "predicted_sm_surface",
                "HistGradientBoosting_SpatialCV",
                clim_data,
                train_samples,
            )
        )

    metrics_path = args.output_dir / "climatology_vs_models_metrics.csv"
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_metrics[0]))
        writer.writeheader()
        writer.writerows(all_metrics)

    def rel(path):
        try:
            return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            return str(path)

    summary = {
        "input": rel(args.input),
        "requested_climatology_window": [args.train_start_year, args.train_end_year],
        "actual_climatology_years": actual_train_years,
        "climatology_sample_count": int(len(train_samples)),
        "climatology_district_count": int(train_samples["district_code"].nunique()),
        "note": (
            "SMAP L4 is a satellite-assimilated model product, not in-situ field soil moisture. "
            "If 2015-2020 SMAP rows are not yet in district_month_rice_weighted.csv, actual_climatology_years "
            "reflects the available years (e.g. 2021-2023) and will automatically extend to 2015-2023 after table rebuild."
        ),
        "outputs": {
            "monthly_climatology": rel(monthly_path),
            "district_month_climatology": rel(dm_path),
            "comparison_metrics": rel(metrics_path),
        },
    }
    summary_path = args.output_dir / "climatology_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Climatology computed from years {actual_train_years} "
        f"({len(train_samples)} district-months)."
    )
    weighted_rows = [
        r for r in all_metrics
        if r["metric_weighting"] == "rice_area_weighted"
        and r["evaluation_suite"] in {"temporal_same_district_holdout", "spatial_nested_oof_heldout_districts"}
        and r["split_year"] in {"2024", "2025", "2026"}
    ]
    for r in weighted_rows:
        print(
            f"[{r['evaluation_suite']}] {r['split_year']} | {r['model']:28s} | "
            f"RMSE={r['RMSE']:.4f} | R2={r['R2']:.3f} | "
            f"anom_r(month)={r['anomaly_pearson_r_vs_month_clim']:.3f}"
        )


if __name__ == "__main__":
    main()
