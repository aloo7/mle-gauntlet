"""Hypothesis: the reference meets the spec on inputs the grader never saw."""

import math

import numpy as np
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("cmp_int8")
weights = hnp.arrays(
    np.float64,
    st.tuples(st.integers(1, 6), st.integers(1, 8)),
    elements=st.floats(-1e3, 1e3, allow_nan=False, allow_subnormal=False),
)
int8s = st.integers(-127, 127)


@given(weights, st.sampled_from([0, 1, -1, -2]))
def test_weight_error_is_at_most_half_a_step(w, axis):
    codes, scales = ref.quantize_weight(w, axis)
    assert codes.dtype == np.int8
    assert int(codes.min()) >= -127
    shape = [1] * w.ndim
    shape[axis] = -1
    err = np.abs(codes.astype(np.float64) * scales.reshape(shape) - w)
    assert (err <= 0.5 * scales.reshape(shape) * (1 + 1e-12)).all()


@given(weights)
def test_every_nonzero_channel_uses_the_full_range(w):
    codes, _ = ref.quantize_weight(w, 0)
    for row, c in zip(w, codes, strict=True):
        assert int(np.abs(c).max()) == (127 if row.any() else 0)


@given(st.floats(2.0**-24, 127.99, allow_nan=False))
def test_multiplier_is_normalised_and_accurate(m):
    mult, shift = ref.fixed_point_multiplier(m)
    assert 2**30 <= mult < 2**31
    assert abs(mult / 2.0**shift - m) <= m * 2.0**-31 * (1 + 1e-12)


@given(
    hnp.arrays(np.int8, (3, 7), elements=int8s),
    hnp.arrays(np.int8, (4, 7), elements=int8s),
    st.floats(0.5, 2.0),
    st.floats(0.01, 0.1),
)
def test_negating_the_input_negates_the_output(xq, wq, sx, sy):
    # Round half away from zero and a symmetric range make the whole pipeline odd.
    sw = np.array([0.5, 0.25, 0.125, 0.0625])
    a = ref.qlinear_forward(xq, sx, wq, sw, None, sy)
    b = ref.qlinear_forward(-xq, sx, wq, sw, None, sy)
    assert np.array_equal(a.astype(np.int16), -b.astype(np.int16))


@given(
    hnp.arrays(np.float64, hnp.array_shapes(max_dims=3, max_side=5), elements=st.floats(-50, 50))
)
def test_requantising_the_dequantised_activation_changes_nothing(x):
    codes, s = ref.quantize_activation(x)
    again, s2 = ref.quantize_activation(codes.astype(np.float64) * s, s)
    assert s2 == s
    assert np.array_equal(codes, again)


@settings(deadline=None)
@given(
    hnp.arrays(np.int8, (2, 40), elements=int8s),
    hnp.arrays(np.int8, (3, 40), elements=int8s),
    hnp.arrays(np.float64, 3, elements=st.floats(-5, 5)),
)
def test_output_follows_the_float_layer(xq, wq, bias):
    sx, sw = 0.02, np.array([0.01, 0.02, 0.03])
    ref_out = (xq * sx) @ (wq * sw[:, None]).T + bias
    sy = max(float(np.abs(ref_out).max()), 1e-3) / 100.0
    got = ref.qlinear_forward(xq, sx, wq, sw, bias, sy)
    bound = 0.5 * sy + 0.5 * sx * sw[None, :] + 1e-6 * sy
    assert (np.abs(got * sy - ref_out) <= bound).all()
    assert math.isfinite(sy)
