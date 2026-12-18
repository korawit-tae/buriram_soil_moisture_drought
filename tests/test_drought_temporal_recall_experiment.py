import numpy as np

from research.drought.temporal_recall_experiment import (
    add_lagged_predictors,
    class_metrics,
    sweep_thresholds,
    threshold_predictions,
)


def test_high_threshold_takes_precedence_over_moderate():
    probabilities = np.array([
        [0.10, 0.60, 0.30],
        [0.10, 0.20, 0.70],
        [0.80, 0.10, 0.10],
    ])

    prediction = threshold_predictions(
        probabilities, moderate_threshold=0.15, high_threshold=0.25
    )

    assert prediction.tolist() == [2, 2, 0]


def test_class_metrics_keep_recall_undefined_when_class_has_no_support():
    _, support, _, precision, recall, _ = class_metrics(
        np.array([0, 0, 1]),
        np.array([0, 1, 1]),
    )

    assert support.tolist() == [2.0, 1.0, 0.0]
    assert precision[2] == 0.0
    assert np.isnan(recall[2])


def test_threshold_sweep_marks_only_precision_feasible_pairs():
    probabilities = np.array([
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.8, 0.1, 0.1],
        [0.1, 0.7, 0.2],
    ])
    truth = np.array([1, 2, 0, 1])

    records = sweep_thresholds(
        "candidate",
        probabilities,
        truth,
        {1: 0.4, 2: 0.25},
    )

    assert records
    assert any(record["meets_precision_floors"] for record in records)
    assert all(
        record["moderate_precision"] >= 0.4
        and record["high_precision"] >= 0.25
        for record in records
        if record["meets_precision_floors"]
    )


def test_lagged_predictors_use_exact_prior_calendar_months():
    import pandas as pd

    samples = pd.DataFrame({
        "district_code": ["a", "a", "a"],
        "year": [2020, 2020, 2020],
        "month": pd.to_datetime(["2020-01-01", "2020-03-01", "2020-04-01"]),
        "satellite_index": [1.0, 3.0, 4.0],
        "month_sin": [0.5, 1.0, 0.5],
    })

    lagged, features = add_lagged_predictors(
        samples, ["satellite_index", "month_sin"]
    )

    march = lagged.loc[lagged["month"].eq(pd.Timestamp("2020-03-01"))].iloc[0]
    april = lagged.loc[lagged["month"].eq(pd.Timestamp("2020-04-01"))].iloc[0]
    assert pd.isna(march["satellite_index_lag1m"])
    assert april["satellite_index_lag1m"] == 3.0
    assert april["satellite_index_lag3m"] == 1.0
    assert "month_sin_lag1m" not in features
