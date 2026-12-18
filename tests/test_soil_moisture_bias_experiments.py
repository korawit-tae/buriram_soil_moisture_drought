import pandas as pd
import pytest

from research.soil_moisture import train_soil_moisture_regression as regression
from research.soil_moisture.run_soil_moisture_bias_experiments import (
    add_moisture_bin,
    apply_bias_lookup,
    fit_bias_lookup,
    moisture_edges,
    summarize_residual_groups,
)


def _training_residuals():
    return pd.DataFrame({
        regression.TARGET: [0.1, 0.2, 0.4, 0.5],
        "predicted_sm_surface": [0.2, 0.4, 0.3, 0.6],
        regression.AREA_WEIGHT: [1.0, 1.0, 1.0, 1.0],
        "district_code": ["A", "A", "B", "B"],
        "month_number": [1, 2, 1, 2],
    })


def test_bias_lookup_is_fit_from_training_residuals_and_shrunk():
    training = _training_residuals()
    lookup = fit_bias_lookup(training, ["district_code"], prior_strength=2)
    test = pd.DataFrame({"district_code": ["A", "B", "new"]})

    corrections = apply_bias_lookup(test, lookup)

    assert lookup["global_bias"] == pytest.approx(0.075)
    assert corrections[0] == pytest.approx(0.1125)
    assert corrections[1] == pytest.approx(0.0375)
    assert corrections[2] == pytest.approx(lookup["global_bias"])


def test_moisture_bins_use_cut_points_and_preserve_order():
    training_edges = moisture_edges([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    frame = pd.DataFrame({"prediction": [0.1, 0.3, 0.6]})

    result = add_moisture_bin(
        frame, frame["prediction"], training_edges, "moisture_bin"
    )

    assert result["moisture_bin"].tolist() == [
        "Low moisture", "Mid moisture", "High moisture"
    ]


def test_non_district_residual_summaries_do_not_assign_a_false_district():
    frame = _training_residuals()
    frame["month_number"] = [1, 1, 2, 2]
    frame["district_name"] = ["A", "A", "B", "B"]
    frame["predicted_moisture_tercile"] = ["Low", "Low", "High", "High"]

    summary = summarize_residual_groups(frame, ["predicted_moisture_tercile"])

    assert "district_name" not in summary.columns
