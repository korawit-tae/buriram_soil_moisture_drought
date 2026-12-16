import math
from typing import Any

import pandas as pd


CORE_COVERAGE_FEATURES = {
    "s1_vv_db_rice_weighted_mean": "s1_vv_db_valid_rice_area_fraction",
    "s1_vh_db_rice_weighted_mean": "s1_vh_db_valid_rice_area_fraction",
    "temperature_c_mean_rice_weighted_mean": "temperature_c_mean_valid_rice_area_fraction",
}


def prepare_model_features(row: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    rice_area = _number(row.get("rice_area_stack_grid_km2"))
    if rice_area is None or rice_area <= 0:
        raise ValueError("No valid rice-area pixels are available for this district-month")

    for feature, coverage_column in CORE_COVERAGE_FEATURES.items():
        coverage = _number(row.get(coverage_column)) or 0.0
        if coverage < 0.8:
            raise ValueError(f"Insufficient coverage for required feature {feature}: {coverage:.3f}")
        if _number(row.get(feature)) is None:
            raise ValueError(f"Required feature {feature} is missing for this district-month")

    values: dict[str, float | None] = {}
    for feature in feature_names:
        if feature in {"month_sin", "month_cos"}:
            continue
        value = _number(row.get(feature))
        coverage_name = feature.removesuffix("_rice_weighted_mean") + "_valid_rice_area_fraction"
        coverage = _number(row.get(coverage_name)) or 0.0
        values[feature] = value if coverage >= 0.8 else None

    month_number = int(str(row["month"]).split("-")[1])
    angle = 2 * math.pi * month_number / 12
    if "month_sin" in feature_names:
        values["month_sin"] = math.sin(angle)
    if "month_cos" in feature_names:
        values["month_cos"] = math.cos(angle)

    data = {feature: values.get(feature) for feature in feature_names}
    frame = pd.DataFrame([data], columns=feature_names, dtype=float)
    if frame.select_dtypes(include="number").isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("Model features contain an infinite value")
    return frame


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None
