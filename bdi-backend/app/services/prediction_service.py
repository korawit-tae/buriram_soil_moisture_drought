from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.config import MODEL_PATH
from app.services.feature_service import prepare_model_features


RISK_CLASSES = {
    0: ("low", "No meteorological drought (SPI-3 > -1)."),
    1: ("moderate", "Moderate meteorological drought (-1.5 < SPI-3 <= -1)."),
    2: ("high", "Severe or extreme meteorological drought (SPI-3 <= -1.5)."),
}
LIMITATIONS = [
    "This experimental model predicts CHIRPS-derived SPI-3 categories, not independently verified agricultural damage.",
    "Rainfall and SPI-3 are returned as historical reference data and are excluded from model inputs to prevent target leakage.",
    "Same-month satellite/climate summaries are used; this is a retrospective reconstruction, not an advance forecast.",
    "Class 2 combines severe and extreme drought because the training period contains no extreme-class samples; separate extreme risk is unsupported.",
    "Probabilities are model scores and have not been calibrated; grouped spatial cross-validation metrics are included in model metadata.",
]


@lru_cache(maxsize=2)
def load_model_bundle(model_path: str) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact does not exist: {path}")
    bundle = joblib.load(path)
    required = {"model", "feature_names", "model_name", "model_version", "risk_classes"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"Model bundle is missing metadata fields: {sorted(missing)}")
    if not isinstance(bundle["feature_names"], list) or not bundle["feature_names"]:
        raise ValueError("Model bundle has no valid feature schema")
    return bundle


def predict_district_month(
    row: dict[str, Any],
    label: dict[str, Any] | None = None,
    model_path=MODEL_PATH,
) -> dict[str, Any]:
    bundle = load_model_bundle(str(model_path))
    features: pd.DataFrame = prepare_model_features(row, bundle["feature_names"])
    estimator = bundle["model"]
    model_classes = [int(value) for value in estimator.classes_]
    probabilities = estimator.predict_proba(features)[0]
    class_metadata = bundle["risk_classes"]
    class_probabilities = []
    for class_id in sorted(class_metadata):
        risk_level, description = class_metadata[class_id]
        score = float(probabilities[model_classes.index(class_id)]) if class_id in model_classes else 0.0
        class_probabilities.append({
            "class_id": int(class_id),
            "risk_level": risk_level,
            "description": description,
            "probability": score,
        })
    top_class = max(class_probabilities, key=lambda item: item["probability"])
    label = label or {}
    input_features = {
        "vv_db": _optional_float(row.get("s1_vv_db_rice_weighted_mean")),
        "vh_db": _optional_float(row.get("s1_vh_db_rice_weighted_mean")),
        "ndvi": _optional_float(row.get("ndvi_rice_weighted_mean")),
        "ndmi": _optional_float(row.get("ndmi_rice_weighted_mean")),
        "temperature_c": _optional_float(row.get("temperature_c_mean_rice_weighted_mean")),
    }
    reference_data = {
        "precip_3m_mm": _optional_float(label.get("precip_3m_mm")),
        "spi3": _optional_float(label.get("spi3")),
        "spi3_class": _optional_int(label.get("spi3_class")),
    }
    return {
        "district_code": str(row["district_code"]),
        "district_name": str(row["district_name"]),
        "month": str(row["month"]),
        "risk_level": top_class["risk_level"],
        "risk_class": top_class["class_id"],
        "class_probabilities": class_probabilities,
        "probabilities_calibrated": False,
        "target_definition": "CHIRPS-derived SPI-3 classes: low (> -1), moderate (-1.5 to -1), and severe/extreme (<= -1.5).",
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "feature_period": str(row["month"]),
        "input_features": input_features,
        "reference_data": reference_data,
        "limitations": LIMITATIONS,
    }


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    value = _optional_float(value)
    return int(value) if value is not None else None
