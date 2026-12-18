from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.config import PROJECT_DIR
from app.database.connection import connect
from app.database.repositories import query_district_features
from app.services.feature_service import prepare_model_features

router = APIRouter(prefix="/soil-moisture", tags=["soil moisture"])
_REGRESSION_DIR = PROJECT_DIR / "09_results" / "soil_moisture_regression"
_ANOMALY_MODEL_PATH = _REGRESSION_DIR / "anomaly_regression" / "anomalyextratrees_2015_2023.joblib"
_NESTED_DIR = _REGRESSION_DIR / "nested_model_benchmark"
_LEGACY_MODEL_PATH = (
    _NESTED_DIR / "soil_moisture_nested_selected_model_2015_2023.joblib"
    if (_NESTED_DIR / "soil_moisture_nested_selected_model_2015_2023.joblib").is_file()
    else _NESTED_DIR / "soil_moisture_nested_selected_model_2021_2023.joblib"
)
SOIL_MODEL_PATH = _ANOMALY_MODEL_PATH if _ANOMALY_MODEL_PATH.is_file() else _LEGACY_MODEL_PATH


@lru_cache(maxsize=1)
def _load_soil_model(path: str) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Soil-moisture model artifact does not exist: {model_path}")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or not {"model", "features", "target"}.issubset(bundle):
        raise ValueError("Soil-moisture model artifact has an invalid feature schema")
    anomaly_keys = {"anomaly_features", "target_climatology", "feature_climatology"}
    if anomaly_keys.intersection(bundle) and not anomaly_keys.issubset(bundle):
        raise ValueError("Soil-moisture anomaly model artifact has an incomplete climatology schema")
    return bundle


def _anomaly_climatology_lookups(bundle):
    target_frame = bundle["target_climatology"].copy()
    feature_frame = bundle["feature_climatology"].copy()
    for frame in (target_frame, feature_frame):
        frame["district_code"] = frame["district_code"].astype(str)
        frame["month_number"] = frame["month_number"].astype(int)
    target_lookup = target_frame.set_index(["district_code", "month_number"])[bundle["target"]].to_dict()
    feature_lookup = feature_frame.set_index(["district_code", "month_number"])[
        bundle["anomaly_features"]
    ].to_dict(orient="index")
    return target_lookup, feature_lookup


def _apply_anomaly_climatology(features, row, bundle, target_lookup, feature_lookup):
    month_number = int(row["month"].split("-")[1])
    key = (str(row["district_code"]), month_number)
    if key not in target_lookup or key not in feature_lookup:
        raise ValueError(
            f"No training-period soil-moisture climatology exists for district-month {key}"
        )
    for feature in bundle["anomaly_features"]:
        baseline = feature_lookup[key][feature]
        value = features.at[0, feature]
        features.at[0, feature] = value - baseline if pd.notna(value) and pd.notna(baseline) else float("nan")
    return features, target_lookup[key]


@router.get("")
def read_soil_moisture(
    district_code: str = Query(min_length=1, max_length=64),
    from_month: str = Query(default="2015-04", pattern=r"^\d{4}-(0[1-9]|1[0-2])$"),
    to_month: str = Query(default="2026-10", pattern=r"^\d{4}-(0[1-9]|1[0-2])$"),
):
    if from_month > to_month:
        raise HTTPException(status_code=422, detail="from_month must be on or before to_month")
    connection = connect()
    try:
        rows = query_district_features(connection, district_code, from_month, to_month)
    finally:
        connection.close()
    if not rows:
        raise HTTPException(status_code=404, detail="No stored satellite/climate features exist for this district and date range")
    try:
        bundle = _load_soil_model(str(SOIL_MODEL_PATH))
        valid_rows = []
        vectors = []
        target_climatologies = []
        invalid_months = set()
        is_anomaly_model = "anomaly_features" in bundle
        if is_anomaly_model:
            target_lookup, feature_lookup = _anomaly_climatology_lookups(bundle)
        for row in rows:
            try:
                features = prepare_model_features(row, bundle["features"])
            except ValueError:
                invalid_months.add(row["month"])
                continue
            if is_anomaly_model:
                features, target_climatology = _apply_anomaly_climatology(
                    features, row, bundle, target_lookup, feature_lookup
                )
            vectors.append(features)
            valid_rows.append(row)
            if is_anomaly_model:
                target_climatologies.append(target_climatology)
        estimates = []
        if vectors:
            frame = pd.concat(vectors, ignore_index=True)
            estimates = bundle["model"].predict(frame)
            if is_anomaly_model:
                estimates = estimates + target_climatologies
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    estimate_by_month = {
        row["month"]: float(estimate)
        for row, estimate in zip(valid_rows, estimates, strict=True)
    }
    records = []
    for row in rows:
        observed = row.get("sm_surface_mean_rice_weighted_mean")
        try:
            observed = float(observed) if observed is not None else None
        except (TypeError, ValueError):
            observed = None
        records.append({
            "month": row["month"],
            "predicted_surface_soil_moisture": estimate_by_month.get(row["month"]),
            "smap_reference_surface_soil_moisture": observed,
            "prediction_status": "insufficient_feature_coverage" if row["month"] in invalid_months else "ok",
        })
    return {
        "district_code": district_code,
        "target": bundle["target"],
        "model": bundle.get("model_name", bundle.get("selected_config", {}).get("name", "unknown")),
        "training_years": bundle["training_years"],
        "warning": bundle.get(
            "warning",
            "Same-month anomaly reconstruction of the SMAP reference; not field-measured soil moisture.",
        ),
        "records": records,
    }
