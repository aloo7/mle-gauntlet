from math import isclose

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("evl_judge_agreement")
labels = st.integers(0, 5)
verdicts = st.integers(-1, 1)


@given(st.lists(st.tuples(labels, labels), min_size=1))
def test_kappa_symmetric_between_raters(pairs):
    a, b = zip(*pairs, strict=True)
    for weighted in (False, True):
        assert ref.cohen_kappa(a, b, 6, weighted=weighted) == ref.cohen_kappa(
            b, a, 6, weighted=weighted
        )


@given(st.lists(st.tuples(labels, labels), min_size=1), st.integers(1, 10))
def test_weighted_agreement_unchanged_by_stretching_ordinal_scale(pairs, scale):
    a, b = zip(*pairs, strict=True)
    assert ref.cohen_kappa(a, b, 6, weighted=True) == ref.cohen_kappa(
        [2 + x * scale for x in a], [2 + y * scale for y in b], 6 * scale + 2, weighted=True
    )


@given(st.lists(st.tuples(verdicts, verdicts), min_size=1))
def test_switching_item_names_complements_credit_and_interval(pairs):
    a, b = zip(*pairs, strict=True)
    counts, rate, lo, hi, p = ref.swap_test(a, b)
    reverse, new_rate, new_lo, new_hi, new_p = ref.swap_test(b, a)
    assert sum(counts) == len(a)
    assert reverse == (counts[1], counts[0], *counts[2:])
    assert new_p == p
    assert isclose(new_rate, 1 - rate, abs_tol=1e-12)
    assert isclose(new_lo, 1 - hi, abs_tol=1e-12)
    assert isclose(new_hi, 1 - lo, abs_tol=1e-12)
