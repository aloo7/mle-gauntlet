"""Hypothesis: the reference meets the sampling spec on arrays the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("inf_sampling")
logit = st.floats(-30, 30, allow_nan=False)
rows = hnp.arrays(np.float64, st.tuples(st.integers(1, 4), st.integers(1, 9)), elements=logit)
temps = st.floats(0.05, 5.0)
tops = st.floats(0.05, 1.0)


@given(rows, temps, st.integers(0, 12), tops, st.floats(0, 1))
@settings(deadline=None)
def test_rows_are_distributions(x, t, k, p, m):
    got = ref.filtered_probs(x, temperature=t, top_k=k, top_p=p, min_p=m)
    assert got.shape == x.shape
    assert (got >= 0).all()
    assert np.allclose(got.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    # the most likely token (lowest index among ties) always survives every filter
    assert (got[np.arange(len(x)), x.argmax(axis=1)] > 0).all()


@given(rows, temps)
def test_filters_off_is_stable_softmax(x, t):
    got = ref.filtered_probs(x, temperature=t)
    z = x / t
    e = np.exp(z - z.max(axis=1, keepdims=True))
    assert np.allclose(got, e / e.sum(axis=1, keepdims=True), rtol=1e-12, atol=1e-15)


@given(rows, st.integers(1, 9))
def test_top_k_support_size(x, k):
    got = ref.filtered_probs(x, top_k=k)
    assert ((got > 0).sum(axis=1) == min(k, x.shape[1])).all()


@given(rows, st.floats(-5.0, 5.0), temps)
def test_row_shift_changes_nothing(x, c, t):
    # no filters: a filter threshold could sit within rounding of a shifted value
    a = ref.filtered_probs(x, temperature=t)
    b = ref.filtered_probs(x + c, temperature=t)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)


@given(
    hnp.arrays(np.float64, st.integers(1, 9), elements=st.floats(0, 1)).filter(
        lambda a: a.sum() > 0
    ),
    st.floats(0, 1, exclude_max=True),
)
def test_sample_never_returns_zero_probability(p, u):
    row = (p / p.sum())[None, :]
    tok = int(ref.sample(row, np.array([u]))[0])
    assert 0 <= tok < row.shape[1]
    assert row[0, tok] > 0
