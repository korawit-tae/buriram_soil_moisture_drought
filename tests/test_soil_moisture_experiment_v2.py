import numpy as np
import pandas as pd

from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.run_soil_moisture_experiment_v2 import (
    anomaly_features_for_climatology,
    fit_weighted_global_bias,
    metric_records,
)


def test_global_bias_is_weighted_training_oof_prediction_error():
    calibration = pd.DataFrame({
        regression.TARGET: [0.2, 0.4],
        regression.AREA_WEIGHT: [1.0, 3.0],
    })
    oof_prediction = np.array([0.3, 0.5])

    bias = fit_weighted_global_bias(calibration, oof_prediction)

    assert np.isclose(bias, 0.1)
    assert np.allclose(oof_prediction - bias, [0.2, 0.4])


def test_anomaly_transform_preserves_coordinates_and_month_features():
    frame = pd.DataFrame({
        "district_code": ["a", "a"],
        "month_number": [1, 1],
        "sm_surface_mean_rice_weighted_mean": [0.2, 0.4],
        regression.FEATURES[0]: [10.0, 14.0],
        "spatial_easting_100km": [4.1, 4.1],
        "month_sin": [0.5, 0.5],
    })
    climatology = frame.groupby(["district_code", "month_number"])[
        [regression.FEATURES[0]]
    ].mean()
    features = [
        regression.FEATURES[0],
        "spatial_easting_100km",
        "month_sin",
    ]

    transformed = anomaly_features_for_climatology(frame, features, climatology)

    assert transformed[regression.FEATURES[0]].tolist() == [-2.0, 2.0]
    assert transformed["spatial_easting_100km"].tolist() == [4.1, 4.1]
    assert transformed["month_sin"].tolist() == [0.5, 0.5]


def test_comparison_metrics_report_error_sign_and_anomaly_correlation():
    frame = pd.DataFrame({
        regression.TARGET: [0.2, 0.4, 0.6],
        regression.AREA_WEIGHT: [1.0, 1.0, 1.0],
    })
    baseline = np.array([0.3, 0.3, 0.3])
    prediction = np.array([0.25, 0.45, 0.65])

    records = metric_records(
        frame, prediction, baseline, "candidate", "temporal test"
    )
    rice_area = next(
        record for record in records
        if record["weighting"] == "rice_area_weighted"
    )

    assert np.isclose(rice_area["mean_error_pred_minus_SMAP"], 0.05)
    assert np.isclose(rice_area["MAE"], 0.05)
    assert np.isclose(rice_area["anomaly_correlation"], 1.0)
