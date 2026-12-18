import pandas as pd
import pytest

from research.soil_moisture import audit_soil_moisture_anomaly as audit
from research.soil_moisture import train_soil_moisture_regression as regression


def test_spatial_climatology_excludes_heldout_district_rows():
    training = pd.DataFrame({
        "month_number": [1, 1],
        "district_code": ["A", "B"],
        regression.TARGET: [0.1, 0.9],
        regression.FEATURES[0]: [10.0, 900.0],
    })

    climatology = audit.build_month_climatology(
        training.loc[training["district_code"].eq("A")],
        [regression.TARGET, regression.FEATURES[0]],
    )
    heldout = pd.DataFrame({"month_number": [1]})
    heldout_baseline = audit.apply_month_climatology(
        heldout, climatology, [regression.TARGET, regression.FEATURES[0]]
    )

    assert heldout_baseline.loc[0, regression.TARGET] == pytest.approx(0.1)
    assert heldout_baseline.loc[0, regression.FEATURES[0]] == pytest.approx(10.0)


def test_spatial_cross_fitted_anomalies_exclude_the_current_year():
    frame = pd.DataFrame({
        "district_code": ["A", "B", "A", "B", "A", "B"],
        "month_number": [1] * 6,
        "year": [2020, 2020, 2021, 2021, 2022, 2022],
        regression.TARGET: [0.1, 0.2, 0.2, 0.3, 0.3, 0.4],
        regression.FEATURES[0]: [10.0, 20.0, 20.0, 30.0, 30.0, 40.0],
        "month_sin": [0.5] * 6,
        "month_cos": [0.8] * 6,
    })

    anomaly_features, target_anomaly = audit.build_cross_fitted_training_anomalies(
        frame, [regression.FEATURES[0], "month_sin", "month_cos"]
    )

    assert anomaly_features.loc[0, regression.FEATURES[0]] == pytest.approx(-20.0)
    assert target_anomaly.loc[0] == pytest.approx(-0.2)
    assert anomaly_features["month_sin"].tolist() == frame["month_sin"].tolist()
