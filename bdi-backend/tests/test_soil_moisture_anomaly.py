import pandas as pd
import pytest

from app.api.v1.soil_moisture import (
    _anomaly_climatology_lookups,
    _apply_anomaly_climatology,
)


def test_anomaly_features_use_training_normals_and_preserve_month_encoding():
    bundle = {
        "target": "sm_surface_mean_rice_weighted_mean",
        "anomaly_features": ["rainfall_30d_mm_rice_weighted_mean"],
        "target_climatology": pd.DataFrame({
            "district_code": [123],
            "month_number": [1],
            "sm_surface_mean_rice_weighted_mean": [0.3],
        }),
        "feature_climatology": pd.DataFrame({
            "district_code": [123],
            "month_number": [1],
            "rainfall_30d_mm_rice_weighted_mean": [10.0],
        }),
    }
    target_lookup, feature_lookup = _anomaly_climatology_lookups(bundle)
    row = {"district_code": "123", "month": "2025-01"}
    frame = pd.DataFrame({
        "rainfall_30d_mm_rice_weighted_mean": [25.0],
        "month_sin": [0.5],
    })

    anomaly_features, target_climatology = _apply_anomaly_climatology(
        frame, row, bundle, target_lookup, feature_lookup
    )

    assert anomaly_features.loc[0, "rainfall_30d_mm_rice_weighted_mean"] == pytest.approx(15.0)
    assert anomaly_features.loc[0, "month_sin"] == pytest.approx(0.5)
    assert target_climatology == pytest.approx(0.3)
