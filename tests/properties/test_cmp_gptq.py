"""Hypothesis: the reference meets the spec on inputs the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("cmp_gptq")
FAST = settings(max_examples=60, deadline=None, derandomize=True)


def weights(rows, cols):
    # Rationals with a prime denominator: no weight sits on a rounding tie by accident.
    return hnp.arrays(
        np.float64, (rows, cols), elements=st.integers(-10_000, 10_000).map(lambda v: v / 1009.0)
    )


def calibration(n, cols):
    return hnp.arrays(np.float64, (n, cols), elements=st.integers(-3, 3).map(float))


@st.composite
def problems(draw, max_cols=6):
    rows, cols, n = draw(st.integers(1, 4)), draw(st.integers(1, max_cols)), draw(st.integers(1, 6))
    return draw(weights(rows, cols)), draw(calibration(n, cols))


@FAST
@given(problems(), st.integers(2, 8), st.integers(1, 7), st.booleans())
def test_output_is_on_the_grid_and_q_is_codes_times_scales(problem, bits, gs, act):
    w, x = problem
    codes, scales, q = ref.gptq_quantize(w, x, bits, gs, 0.01, act)
    qmax = 2 ** (bits - 1) - 1
    cols = w.shape[1]
    assert codes.dtype == np.int8
    assert int(codes.min()) >= -qmax
    assert int(codes.max()) <= qmax
    assert scales.shape == (w.shape[0], -(-cols // gs))
    expanded = np.repeat(scales, gs, axis=1)[:, :cols]
    assert np.array_equal(q, codes.astype(np.float64) * expanded)
    assert (scales > 0).all()


@FAST
@given(
    problems(), st.integers(2, 6), st.sampled_from([-1, 2, 3]), st.booleans(), st.integers(-3, 3)
)
def test_scaling_the_calibration_data_by_a_power_of_two_changes_nothing(problem, bits, gs, act, k):
    # H scales by 4**k and so does the damping, so every update ratio is unchanged. Not with a dead
    # column: its H entry is the constant 1.0, which does not scale and so shifts the damping mean.
    w, x = problem
    assume(bool((x != 0).any(axis=0).all()))
    a = ref.gptq_quantize(w, x, bits, gs, 0.05, act)
    b = ref.gptq_quantize(w, x * 2.0**k, bits, gs, 0.05, act)
    assert np.array_equal(a[0], b[0])
    assert np.allclose(a[2], b[2], rtol=1e-9, atol=1e-12)


@FAST
@given(problems(), st.integers(2, 6), st.integers(1, 4), st.booleans(), st.data())
def test_rows_are_independent(problem, bits, gs, act, data):
    w, x = problem
    keep = data.draw(st.lists(st.integers(0, w.shape[0] - 1), min_size=1, max_size=4, unique=True))
    full = ref.gptq_quantize(w, x, bits, gs, 0.02, act)
    part = ref.gptq_quantize(w[keep], x, bits, gs, 0.02, act)
    assert np.array_equal(full[0][keep], part[0])
    assert np.allclose(full[1][keep], part[1], rtol=1e-12, atol=0)
    assert np.allclose(full[2][keep], part[2], rtol=1e-9, atol=1e-12)


@FAST
@given(problems(), st.integers(2, 6), st.integers(1, 4), st.data())
def test_dead_columns_are_zero_and_their_weights_are_irrelevant(problem, bits, gs, data):
    w, x = problem
    cols = w.shape[1]
    dead = sorted(data.draw(st.sets(st.integers(0, cols - 1), max_size=cols)))
    x = x.copy()
    x[:, dead] = 0.0
    other = w.copy()
    other[:, dead] = data.draw(st.floats(-50, 50))
    a = ref.gptq_quantize(w, x, bits, gs, 0.01, False)
    b = ref.gptq_quantize(other, x, bits, gs, 0.01, False)
    assert (a[0][:, dead] == 0).all()
    assert (a[2][:, dead] == 0).all()
    for u, v in zip(a, b, strict=True):
        assert np.array_equal(u, v)


@FAST
@given(problems(), st.integers(2, 6))
def test_actorder_with_one_group_equals_the_plain_run_on_permuted_columns(problem, bits):
    w, x = problem
    d = np.diag(x.T @ x)
    if (
        d.min() == 0
    ):  # dead columns have their own rule, which the permuted plain run would not share
        return
    order = np.argsort(-d, kind="stable")
    a = ref.gptq_quantize(w, x, bits, -1, 0.03, True)
    b = ref.gptq_quantize(w[:, order], x[:, order], bits, -1, 0.03, False)
    inverse = np.argsort(order)
    assert np.array_equal(a[0], b[0][:, inverse])
    assert np.allclose(a[2], b[2][:, inverse], rtol=1e-9, atol=1e-12)
    assert np.allclose(a[1], b[1], rtol=1e-9, atol=0)
