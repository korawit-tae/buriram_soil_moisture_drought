import numpy as np
import pytest

from research.drought.evaluate_random_forest_temporal_holdout import class_metric_rows


def test_class_recall_is_undefined_when_holdout_has_no_class_support():
    matrix, recall, precision, f1 = class_metric_rows(
        np.array([0, 1, 1]),
        np.array([0, 0, 1]),
    )

    assert matrix.shape == (3, 3)
    assert recall[0] == pytest.approx(1.0)
    assert recall[1] == pytest.approx(0.5)
    assert np.isnan(recall[2])
    assert precision.shape == f1.shape == (3,)
