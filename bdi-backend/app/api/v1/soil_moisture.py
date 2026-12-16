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
_NESTED_DIR = PROJECT_DIR / "09_results" / "soil_moisture_regression" / "nested_model_benchmark"
SOIL_MODEL_PATH = (
    _NESTED_DIR / "soil_moisture_nested_selected_model_2015_2023.joblib"
    if (_NESTED_DIR / "soil_moisture_nested_selected_model_2015_2023.joblib").is_file()
    else _NESTED_DIR / "soil_moisture_nested_selected_model_2021_2023.joblib"
)


@lru_cache(maxsize=1)
def _load_soil_model(path: str) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Soil-moisture model artifact does not exist: {model_path}")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or not {"model", "features", "target"}.issubset(bundle):
        raise ValueError("Soil-moisture model artifact has an invalid feature schema")
    return bundle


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
        invalid_months = set()
        for row in rows:
            try:
                vectors.append(prepare_model_features(row, bundle["features"]))
                valid_rows.append(row)
            except ValueError:
                invalid_months.add(row["month"])
        estimates = []
        if vectors:
            frame = pd.concat(vectors, ignore_index=True)
            estimates = bundle["model"].predict(frame)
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
        "model": bundle["selected_config"]["name"],
        "training_years": bundle["training_years"],
        "warning": bundle["warning"],
        "records": records,
    }
