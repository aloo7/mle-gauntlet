from math import isclose

import numpy as np
from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("evl_calibration")


@given(st.lists(st.integers(0, 3), min_size=1), st.integers(1, 50))
def test_one_hot_correct_predictions_are_calibrated(labels, bins):
    p = np.eye(4)[labels]
    for mode in ("mass", "width"):
        assert ref.ece(p, np.array(labels), bins, binning=mode, classwise=True) == 0


@given(st.lists(st.tuples(st.integers(5, 10), st.integers(0, 1)), min_size=1), st.integers(1, 25))
def test_mass_bins_are_permutation_invariant(rows, bins):
    p = np.array([x / 10 for x, _ in rows])
    x, y = np.column_stack((p, 1 - p)), np.array([y for _, y in rows])
    a = ref.ece(x, y, bins, binning="mass", classwise=True)
    b = ref.ece(x[::-1], y[::-1], bins, binning="mass", classwise=True)
    assert isclose(a, b, abs_tol=1e-12)


@given(st.integers(-5000, 5000), st.sampled_from([0.5, 1, 2, 4]))
def test_temperature_shift_and_scale(shift, scale):
    x = np.array([[3, 0], [0, 3], [2, 0], [0, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 1])
    baseline = ref.fit_temperature(x, y)
    transformed = x * scale + shift * np.array([[1], [2], [-1], [0]])
    assert isclose(ref.fit_temperature(transformed, y), scale * baseline, rel_tol=2e-6)
