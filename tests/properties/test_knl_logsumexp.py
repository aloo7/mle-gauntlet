"""Hypothesis: the reference meets the spec on arrays the grader never saw."""

from decimal import Decimal, localcontext

import numpy as np
from _support import reference
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("knl_logsumexp")
finite = st.floats(-600, 600, allow_nan=False)
vectors = hnp.arrays(np.float64, st.integers(1, 12), elements=finite)


@given(vectors)
def test_log_softmax_matches_decimal(x):
    got = ref.log_softmax(x)
    with localcontext() as ctx:
        ctx.prec = 80
        for i, a in enumerate(x):
            d = [Decimal(float(b)) - Decimal(float(a)) for j, b in enumerate(x) if j != i]
            # -log p_i = log(1 + sum of exp(others - a)), exact at 80 digits for the gaps used.
            t = sum((g.exp() for g in d), Decimal(0))
            want = -(t - t * t / 2 if t < Decimal("1e-35") else (1 + t).ln())
            ulp = Decimal(float(np.spacing(abs(float(want)))))
            slack = Decimal("0.75") * ulp + Decimal("1e-280")
            assert abs(Decimal(float(got[i])) - want) <= slack


@given(vectors)
def test_logsumexp_of_log_probabilities_keeps_its_digits(x):
    y = ref.log_softmax(x)
    with localcontext() as ctx:
        ctx.prec = 80
        d = sorted((Decimal(float(b)) for b in y), reverse=True)
        t = sum(((b - d[0]).exp() for b in d[1:]), Decimal(0))
        want = d[0] + (t - t * t / 2 if t < Decimal("1e-35") else (1 + t).ln())
        bound = Decimal("1e-26") * (1 + abs(d[0]))
        assert abs(Decimal(float(ref.logsumexp(y))) - want) <= bound + abs(want) * Decimal("2e-16")


@given(vectors, st.floats(-1e3, 1e3))
def test_logsumexp_shift_equivariance(x, c):
    a, b = float(ref.logsumexp(x + c)), float(ref.logsumexp(x)) + c
    assert abs(a - b) <= 1e-11 * max(1.0, abs(c), float(np.abs(x).max()))


@given(vectors)
def test_probabilities_sum_to_one(x):
    assert abs(float(np.exp(ref.log_softmax(x)).sum()) - 1.0) <= 1e-12


@given(
    hnp.arrays(np.float64, hnp.array_shapes(min_dims=1, max_dims=3, max_side=4), elements=finite)
)
def test_reducing_in_two_steps_matches_one(x):
    whole = float(ref.logsumexp(x))
    parts = float(ref.logsumexp(ref.logsumexp(x, axis=0)))
    assert abs(whole - parts) <= 1e-11 * max(1.0, abs(whole))
