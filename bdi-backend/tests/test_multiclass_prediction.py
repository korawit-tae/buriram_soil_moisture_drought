import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from app.schemas.prediction import PredictionResponse
from app.services.prediction_service import RISK_CLASSES, predict_district_month


def test_prediction_returns_class_probabilities_and_separates_reference_data(tmp_path):
    feature_names = ["s1_vv_db_rice_weighted_mean", "s1_vh_db_rice_weighted_mean", "month_sin", "month_cos"]
    training = pd.DataFrame([
        [-12, -19, 0.5, 0.866], [-11, -18, 0.5, 0.866],
        [-18, -25, 0.5, 0.866], [-17, -24, 0.5, 0.866],
        [-25, -31, 0.5, 0.866], [-24, -30, 0.5, 0.866],
    ], columns=feature_names)
    target = np.array([0, 0, 1, 1, 2, 2])
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", RandomForestClassifier(n_estimators=20, random_state=5)),
    ])
    model.fit(training, target)
    model_path = tmp_path / "test-model.joblib"
    joblib.dump({
        "model": model,
        "feature_names": feature_names,
        "risk_classes": RISK_CLASSES,
        "model_name": "test-random-forest",
        "model_version": "test",
    }, model_path)

    row = {
        "district_code": "123",
        "district_name": "Test District",
        "month": "2024-01",
        "rice_area_stack_grid_km2": 1,
        "s1_vv_db_rice_weighted_mean": -24,
        "s1_vv_db_valid_rice_area_fraction": 0.9,
        "s1_vh_db_rice_weighted_mean": -30,
        "s1_vh_db_valid_rice_area_fraction": 0.9,
        "temperature_c_mean_rice_weighted_mean": 26,
        "temperature_c_mean_valid_rice_area_fraction": 0.9,
        "ndvi_rice_weighted_mean": 0.4,
        "ndmi_rice_weighted_mean": 0.2,
    }
    label = {"precip_3m_mm": 80, "spi3": -1.7, "spi3_class": 2}
    result = predict_district_month(row, label, model_path)
    validated = PredictionResponse(**result)

    assert validated.risk_level == "high"
    assert [item.class_id for item in validated.class_probabilities] == [0, 1, 2]
    assert sum(item.probability for item in validated.class_probabilities) == 1
    assert validated.probabilities_calibrated is False
    assert validated.reference_data["spi3"] == -1.7
    assert validated.reference_data["precip_3m_mm"] == 80
    assert validated.input_features["ndvi"] == 0.4
    assert "spi3" not in feature_names
