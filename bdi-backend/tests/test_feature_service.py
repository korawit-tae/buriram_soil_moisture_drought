import pytest

from app.services.feature_service import CORE_COVERAGE_FEATURES, prepare_model_features


def test_feature_vector_uses_training_schema_and_month_encoding():
    feature_names = ["s1_vv_db_rice_weighted_mean", "temperature_c_mean_rice_weighted_mean", "month_sin", "month_cos"]
    row = {
        "month": "2024-01",
        "rice_area_stack_grid_km2": 1,
        "s1_vv_db_rice_weighted_mean": -10,
        "s1_vv_db_valid_rice_area_fraction": 0.9,
        "s1_vh_db_rice_weighted_mean": -18,
        "s1_vh_db_valid_rice_area_fraction": 0.9,
        "temperature_c_mean_rice_weighted_mean": 25,
        "temperature_c_mean_valid_rice_area_fraction": 0.9,
    }
    result = prepare_model_features(row, feature_names)
    assert list(result.columns) == feature_names
    assert result.loc[0, "s1_vv_db_rice_weighted_mean"] == -10
    assert result.loc[0, "month_sin"] == pytest.approx(0.5)
    assert result.loc[0, "month_cos"] == pytest.approx(3**0.5 / 2)


def test_feature_vector_rejects_low_core_coverage():
    row = {"month": "2024-01", "rice_area_stack_grid_km2": 1}
    for feature, coverage_column in CORE_COVERAGE_FEATURES.items():
        row[coverage_column] = 0.79 if feature.startswith("s1_vv") else 0.9
    with pytest.raises(ValueError, match="Insufficient coverage"):
        prepare_model_features(row, list(CORE_COVERAGE_FEATURES))
