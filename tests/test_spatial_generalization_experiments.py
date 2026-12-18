import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from research.soil_moisture.run_spatial_generalization_experiments import (
    assert_contiguous_groups,
    permute_within_calendar_month,
)


def test_spatial_blocks_must_be_contiguous():
    geometries = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1)]

    assert_contiguous_groups(geometries, ["west", "west", "east"])
    with pytest.raises(ValueError, match="not geographically contiguous"):
        assert_contiguous_groups(geometries, ["same", "other", "same"])


def test_feature_permutation_preserves_calendar_month_values():
    frame = pd.DataFrame({"ndvi": [1.0, 2.0, 3.0, 4.0]})
    months = np.array([1, 1, 2, 2])

    permuted = permute_within_calendar_month(
        frame, ["ndvi"], months, random_state=4
    )

    assert sorted(permuted.loc[months == 1, "ndvi"]) == [1.0, 2.0]
    assert sorted(permuted.loc[months == 2, "ndvi"]) == [3.0, 4.0]
