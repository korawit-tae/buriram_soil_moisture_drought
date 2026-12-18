import pandas as pd

from research.drought.analyze_temporal_recall_errors import (
    grouped_confusion_rows,
    grouped_error_rows,
)


def test_argmax_error_analysis_counts_moderate_and_high_misses():
    frame = pd.DataFrame({
        "model": ["model_a"] * 5,
        "validation_year": [2020] * 5,
        "risk_class": [0, 1, 1, 2, 2],
        "argmax_prediction": [0, 0, 1, 1, 0],
    })

    errors = grouped_error_rows(frame, ["model"])
    row = errors.iloc[0]
    assert row["moderate_support"] == 2
    assert row["moderate_predicted_low_count"] == 1
    assert row["moderate_predicted_low_rate"] == 0.5
    assert row["high_support"] == 2
    assert row["high_predicted_moderate_count"] == 1
    assert row["high_predicted_low_count"] == 1


def test_confusion_rows_report_within_class_error_shares():
    frame = pd.DataFrame({
        "model": ["model_a"] * 4,
        "risk_class": [0, 1, 1, 2],
        "argmax_prediction": [0, 0, 1, 1],
    })

    confusion = grouped_confusion_rows(frame, ["model"])
    moderate_as_low = confusion.loc[
        confusion["true_class"].eq(1) & confusion["predicted_class"].eq(0)
    ].iloc[0]
    high_as_moderate = confusion.loc[
        confusion["true_class"].eq(2) & confusion["predicted_class"].eq(1)
    ].iloc[0]
    assert moderate_as_low["count"] == 1
    assert moderate_as_low["share_of_true_class"] == 0.5
    assert high_as_moderate["count"] == 1
    assert high_as_moderate["share_of_true_class"] == 1.0
    assert set(confusion["decision_rule"]) == {"unthresholded_argmax"}
