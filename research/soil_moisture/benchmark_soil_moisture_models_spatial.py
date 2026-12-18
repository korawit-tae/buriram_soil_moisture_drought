import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from research.soil_moisture import train_soil_moisture_regression as regression


OUTPUT_DIR = regression.OUTPUT_DIR / "nested_model_benchmark"
TRAINING_YEARS = list(config.TRAIN_YEARS)
EVALUATION_YEARS = list(config.TEST_YEARS)
OUTER_SPLITS = 5
INNER_SPLITS = 4
CANDIDATES = [
    {"name": "hist_gradient_boosting_leaf7", "family": "hist_gradient_boosting", "max_iter": 150, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"name": "hist_gradient_boosting_leaf15", "family": "hist_gradient_boosting", "max_iter": 200, "max_leaf_nodes": 15, "l2_regularization": 2.0},
    {"name": "extra_trees_leaf2", "family": "extra_trees", "n_estimators": 300, "min_samples_leaf": 2, "max_features": 0.8},
    {"name": "random_forest_leaf2", "family": "random_forest", "n_estimators": 300, "min_samples_leaf": 2, "max_features": 0.8},
    {"name": "random_forest_leaf5", "family": "random_forest", "n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.8},
    {"name": "ridge_alpha10", "family": "ridge", "alpha": 10.0},
]


def make_estimator(config, n_jobs=-1):
    family = config["family"]
    if family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=config["max_iter"],
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=config["l2_regularization"],
            early_stopping=False,
            random_state=42,
        )
    if family == "extra_trees":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            ExtraTreesRegressor(
                n_estimators=config["n_estimators"],
                min_samples_leaf=config["min_samples_leaf"],
                max_features=config["max_features"],
                random_state=42,
                n_jobs=n_jobs,
            ),
        )
    if family == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestRegressor(
                n_estimators=config["n_estimators"],
                min_samples_leaf=config["min_samples_leaf"],
                max_features=config["max_features"],
                random_state=42,
                n_jobs=n_jobs,
            ),
        )
    if family == "ridge":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=config["alpha"]),
        )
    raise ValueError(f"Unsupported model family: {family}")


def fit_model(estimator, config, x, y, weights):
    if config["family"] == "hist_gradient_boosting":
        estimator.fit(x, y, sample_weight=weights)
    elif config["family"] in {"extra_trees", "random_forest", "ridge"}:
        final_step = estimator.steps[-1][0]
        estimator.fit(x, y, **{f"{final_step}__sample_weight": weights})
    else:
        raise ValueError(f"Unsupported model family: {config['family']}")


def weighted_rmse(y_true, y_pred, weights):
    return float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=weights)))


def tune_on_training_districts(train, features):
    districts = np.array(sorted(train["district_code"].unique()), dtype=object)
    if len(districts) < INNER_SPLITS:
        raise ValueError(f"Need {INNER_SPLITS} districts for inner validation; found {len(districts)}")
    split_groups = list(GroupKFold(n_splits=INNER_SPLITS).split(districts, groups=districts))
    records = []
    for config in CANDIDATES:
        actual = np.full(len(train), np.nan, dtype=float)
        for fit_group_idx, valid_group_idx in split_groups:
            fit_districts = set(districts[fit_group_idx])
            valid_districts = set(districts[valid_group_idx])
            if fit_districts.intersection(valid_districts):
                raise RuntimeError("District leakage in inner regression CV")
            fit_rows = train[train["district_code"].isin(fit_districts)]
            valid_rows = train[train["district_code"].isin(valid_districts)]
            estimator = make_estimator(config)
            fit_model(
                estimator, config, fit_rows[features],
                fit_rows[regression.TARGET].to_numpy(dtype=float),
                fit_rows[regression.AREA_WEIGHT].to_numpy(dtype=float),
            )
            positions = train.index.get_indexer(valid_rows.index)
            actual[positions] = estimator.predict(valid_rows[features])
        if not np.isfinite(actual).all():
            raise RuntimeError(f"Incomplete inner out-of-fold estimates for {config['name']}")
        y = train[regression.TARGET].to_numpy(dtype=float)
        w = train[regression.AREA_WEIGHT].to_numpy(dtype=float)
        records.append({
            **config,
            "inner_rice_area_weighted_rmse": weighted_rmse(y, actual, w),
            "inner_rice_area_weighted_mae": float(mean_absolute_error(y, actual, sample_weight=w)),
            "inner_equal_month_rmse": float(np.sqrt(mean_squared_error(y, actual))),
        })
    results = pd.DataFrame(records).sort_values(
        ["inner_rice_area_weighted_rmse", "inner_rice_area_weighted_mae"],
        ascending=True,
        kind="stable",
    )
    selected = next(config for config in CANDIDATES if config["name"] == results.iloc[0]["name"])
    return selected, results


def metrics_for_predictions(test, predictions, baseline, year, model_name):
    y = test[regression.TARGET].to_numpy(dtype=float)
    weights = test[regression.AREA_WEIGHT].to_numpy(dtype=float)
    records = []
    for weighting in ["district_month_equal", "rice_area_weighted"]:
        selected_weights = None if weighting == "district_month_equal" else weights
        for name, estimate in [(model_name, predictions), ("TrainingMeanBaseline", baseline)]:
            records.append({
                "year": int(year),
                "model": name,
                "weighting": weighting,
                "sample_count": int(len(test)),
                "ME_pred_minus_SMAP": float(np.average(estimate - y, weights=selected_weights)),
                "MAE": float(mean_absolute_error(y, estimate, sample_weight=selected_weights)),
                "RMSE": float(np.sqrt(mean_squared_error(y, estimate, sample_weight=selected_weights))),
                "R2": float(r2_score(y, estimate, sample_weight=selected_weights)),
            })
    return records


def run_benchmark():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    training_pool = samples[samples["year"].isin(TRAINING_YEARS)].copy()
    evaluation_pool = samples[samples["year"].isin(EVALUATION_YEARS)].copy()
    districts = np.array(sorted(samples["district_code"].unique()), dtype=object)
    if len(districts) != 23:
        raise ValueError(f"Expected 23 districts after excluding unallocated boundary; found {len(districts)}")
    outer_groups = list(GroupKFold(n_splits=OUTER_SPLITS).split(districts, groups=districts))
    all_metrics = []
    all_predictions = []
    all_tuning = []
    fold_selection = []

    for fold_number, (train_group_idx, test_group_idx) in enumerate(outer_groups, start=1):
        train_districts = set(districts[train_group_idx])
        test_districts = set(districts[test_group_idx])
        if train_districts.intersection(test_districts):
            raise RuntimeError(f"District leakage in outer fold {fold_number}")
        train = training_pool[training_pool["district_code"].isin(train_districts)].copy()
        selected, tuning = tune_on_training_districts(train, features)
        tuning["outer_fold"] = fold_number
        all_tuning.extend(tuning.to_dict(orient="records"))
        fitted = make_estimator(selected)
        train_y = train[regression.TARGET].to_numpy(dtype=float)
        train_weights = train[regression.AREA_WEIGHT].to_numpy(dtype=float)
        fit_model(fitted, selected, train[features], train_y, train_weights)
        train_mean = float(np.average(train_y, weights=train_weights))

        fold_selection.append({
            "fold": fold_number,
            "train_district_count": len(train_districts),
            "test_district_count": len(test_districts),
            "training_samples": int(len(train)),
            "selected_model": selected["name"],
            "inner_rice_area_weighted_rmse": float(tuning.loc[tuning["name"].eq(selected["name"]), "inner_rice_area_weighted_rmse"].iloc[0]),
        })
        for year in EVALUATION_YEARS:
            test = evaluation_pool[
                evaluation_pool["district_code"].isin(test_districts)
                & evaluation_pool["year"].eq(year)
            ].copy()
            if test.empty:
                raise RuntimeError(f"No test samples in fold {fold_number}, year {year}")
            predicted = fitted.predict(test[features])
            baseline = np.full(len(test), train_mean, dtype=float)
            all_metrics.extend(metrics_for_predictions(test, predicted, baseline, year, selected["name"]))
            for i, (_, row) in enumerate(test.iterrows()):
                all_predictions.append({
                    "fold": fold_number,
                    "month": row["month"],
                    "year": int(year),
                    "district_code": row["district_code"],
                    "district_name": row["district_name"],
                    "mask_status": row["mask_status"],
                    "rice_area_stack_grid_km2": float(row[regression.AREA_WEIGHT]),
                    "smap_reference": float(row[regression.TARGET]),
                    "predicted_smap_reference": float(predicted[i]),
                    "training_mean_baseline": train_mean,
                    "model_selected_using_training_only": selected["name"],
                })
        print(
            f"Outer fold {fold_number}/{OUTER_SPLITS}: selected {selected['name']} "
            f"using inner spatial CV; tested districts={len(test_districts)}",
            flush=True,
        )

    prediction_frame = pd.DataFrame(all_predictions)
    if prediction_frame.duplicated(["district_code", "year", "month"]).any():
        raise RuntimeError("Duplicate outer-fold prediction rows")
    metrics_frame = pd.DataFrame(all_metrics)
    pooled_rows = []
    for year, group in prediction_frame.groupby("year", sort=True):
        test = group.rename(columns={
            "smap_reference": regression.TARGET,
            "rice_area_stack_grid_km2": regression.AREA_WEIGHT,
        })
        y = test[regression.TARGET].to_numpy(dtype=float)
        weights = test[regression.AREA_WEIGHT].to_numpy(dtype=float)
        for weighting in ["district_month_equal", "rice_area_weighted"]:
            selected_weights = None if weighting == "district_month_equal" else weights
            for name, estimate in [
                ("NestedSpatiallySelectedModel", test["predicted_smap_reference"].to_numpy(dtype=float)),
                ("TrainingMeanBaseline", test["training_mean_baseline"].to_numpy(dtype=float)),
            ]:
                pooled_rows.append({
                    "year": int(year), "model": name, "weighting": weighting,
                    "sample_count": int(len(test)),
                    "ME_pred_minus_SMAP": float(np.average(estimate-y, weights=selected_weights)),
                    "MAE": float(mean_absolute_error(y, estimate, sample_weight=selected_weights)),
                    "RMSE": float(np.sqrt(mean_squared_error(y, estimate, sample_weight=selected_weights))),
                    "R2": float(r2_score(y, estimate, sample_weight=selected_weights)),
                })

    tuning_path = OUTPUT_DIR / "nested_inner_model_scores.csv"
    selection_path = OUTPUT_DIR / "outer_fold_model_selection.csv"
    predictions_path = OUTPUT_DIR / "outer_spatial_oof_predictions.csv"
    metrics_path = OUTPUT_DIR / "outer_spatial_fold_metrics.csv"
    pooled_path = OUTPUT_DIR / "outer_spatial_pooled_metrics.csv"
    pd.DataFrame(all_tuning).to_csv(tuning_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_selection).to_csv(selection_path, index=False, encoding="utf-8-sig")
    prediction_frame.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(pooled_rows).to_csv(pooled_path, index=False, encoding="utf-8-sig")

    # Refit a final candidate on all available labeled rows only after nested evaluation is complete.
    full_train_selected, full_train_scores = tune_on_training_districts(training_pool, features)
    final_model = make_estimator(full_train_selected)
    fit_model(
        final_model,
        full_train_selected,
        training_pool[features],
        training_pool[regression.TARGET].to_numpy(dtype=float),
        training_pool[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )
    train_span = f"{min(TRAINING_YEARS)}_{max(TRAINING_YEARS)}"
    final_model_path = OUTPUT_DIR / f"soil_moisture_nested_selected_model_{train_span}.joblib"
    joblib.dump({
        "model": final_model,
        "features": features,
        "target": regression.TARGET,
        "training_years": TRAINING_YEARS,
        "selected_config": full_train_selected,
        "selection_metric": f"four-fold district GroupKFold rice-area-weighted RMSE within {min(TRAINING_YEARS)}-{max(TRAINING_YEARS)} training rows",
        "warning": "Experimental estimate of SMAP reference, not field-validated soil moisture; same-month features make this a nowcast, not a forecast.",
    }, final_model_path, compress=3)

    summary = {
        "target": regression.TARGET,
        "target_interpretation": "SMAP satellite product reference; no in-situ soil-moisture validation available.",
        "training_years": TRAINING_YEARS,
        "evaluation_years": EVALUATION_YEARS,
        "outer_validation": f"5-fold GroupKFold by district; test years {min(EVALUATION_YEARS)}-{max(EVALUATION_YEARS)}; each district held out once.",
        "inner_selection": f"For each outer fold, select among candidate regressors by 4-fold district GroupKFold rice-area-weighted RMSE using only {min(TRAINING_YEARS)}-{max(TRAINING_YEARS)} rows in outer training districts.",
        "selection_metric": "Rice-area-weighted RMSE",
        "features": features,
        "candidate_models": CANDIDATES,
        "outer_fold_selection": fold_selection,
        "full_training_selected_model": full_train_selected["name"],
        "full_training_inner_scores": full_train_scores.to_dict(orient="records"),
        "evaluation_samples_by_year": {str(year): int((prediction_frame["year"] == year).sum()) for year in EVALUATION_YEARS},
        "limitations": [
            "The reference is coarse-grid SMAP, not field measurements.",
            "Only 23 districts are available; monthly records are temporally correlated.",
            "Features summarize the target month, so evaluation is a spatially held-out nowcast/reconstruction, not advance forecasting.",
            "2026 results cover only eligible months through October.",
        ],
        "outputs": {
            "inner_candidate_scores": str(tuning_path),
            "outer_fold_selection": str(selection_path),
            "outer_spatial_predictions": str(predictions_path),
            "outer_fold_metrics": str(metrics_path),
            "pooled_metrics": str(pooled_path),
            "final_selected_model": str(final_model_path),
        },
    }
    summary_path = OUTPUT_DIR / "nested_model_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPooled spatial out-of-fold metrics:")
    print(pd.DataFrame(pooled_rows).to_string(index=False))
    print("\nSelected model per outer fold:")
    print(pd.DataFrame(fold_selection).to_string(index=False))
    print(f"Summary: {summary_path}")


def export_final_model_only(candidate_name="extra_trees_leaf2"):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    samples, features = regression.prepare_samples()
    training_pool = samples[samples["year"].isin(TRAINING_YEARS)].copy()
    selected = next((c for c in CANDIDATES if c["name"] == candidate_name), None)
    if selected is None:
        raise ValueError(f"Unknown candidate model: {candidate_name}")
    final_model = make_estimator(selected, n_jobs=1)
    fit_model(
        final_model,
        selected,
        training_pool[features],
        training_pool[regression.TARGET].to_numpy(dtype=float),
        training_pool[regression.AREA_WEIGHT].to_numpy(dtype=float),
    )
    train_span = f"{min(TRAINING_YEARS)}_{max(TRAINING_YEARS)}"
    final_model_path = OUTPUT_DIR / f"soil_moisture_nested_selected_model_{train_span}.joblib"
    joblib.dump({
        "model": final_model,
        "features": features,
        "target": regression.TARGET,
        "training_years": TRAINING_YEARS,
        "selected_config": selected,
        "selection_metric": f"four-fold district GroupKFold rice-area-weighted RMSE within {min(TRAINING_YEARS)}-{max(TRAINING_YEARS)} training rows",
        "warning": "Experimental estimate of SMAP reference, not field-validated soil moisture; same-month features make this a nowcast, not a forecast.",
    }, final_model_path, compress=3)
    print(f"Saved {candidate_name} ({len(training_pool)} rows) to {final_model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nested spatial benchmark for soil-moisture models.")
    parser.add_argument("--final-only", action="store_true", help="Fit and save only the final selected candidate model.")
    parser.add_argument("--candidate", default="extra_trees_leaf2")
    cli_args = parser.parse_args()
    if cli_args.final_only:
        export_final_model_only(cli_args.candidate)
    else:
        run_benchmark()
