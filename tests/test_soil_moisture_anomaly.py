import pandas as pd
import pytest

from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture import benchmark_soil_moisture_anomaly_regression as anomaly


def sample_frame():
    return pd.DataFrame({
        "district_code": ["A", "A", "A"],
        "month_number": [1, 1, 1],
        "year": [2020, 2021, 2022],
        regression.TARGET: [0.1, 0.2, 0.3],
        regression.FEATURES[0]: [10.0, 20.0, 30.0],
        "month_sin": [0.5, 0.5, 0.5],
        "month_cos": [0.8, 0.8, 0.8],
    })


def test_training_anomalies_exclude_the_current_year_from_climatology():
    frame = sample_frame()
    features = [regression.FEATURES[0], "month_sin", "month_cos"]

    anomaly_features, target_anomaly = anomaly.build_cross_fitted_training_anomalies(
        frame, features
    )

    assert anomaly_features.loc[0, regression.FEATURES[0]] == pytest.approx(-15.0)
    assert target_anomaly.loc[0] == pytest.approx(-0.15)
    assert anomaly_features["month_sin"].tolist() == frame["month_sin"].tolist()


def test_climatology_is_built_only_from_the_supplied_training_rows():
    frame = sample_frame()
    train = frame.loc[frame["year"].lt(2022)]
    heldout = pd.DataFrame({
        "district_code": ["A"],
        "month_number": [1],
        regression.FEATURES[0]: [1000.0],
    })

    climatology = anomaly.build_climatology(
        train, [regression.FEATURES[0]]
    )
    heldout_value = anomaly.apply_climatology(
        heldout, climatology, [regression.FEATURES[0]]
    ).iloc[0, 0]

    assert heldout_value == pytest.approx(15.0)
