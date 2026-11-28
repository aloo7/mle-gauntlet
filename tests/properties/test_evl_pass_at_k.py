from fractions import Fraction
from math import comb, isclose

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("evl_pass_at_k")


@given(st.integers(1, 300), st.data())
def test_combination_identity(n, data):
    c, k = (data.draw(st.integers(0, n)) for _ in range(2))
    want = 1 - Fraction(comb(n - c, k), comb(n, k))
    assert isclose(ref.pass_at_k(n, c, k), want, abs_tol=1e-12, rel_tol=0)


@given(st.lists(st.integers(0, 16), min_size=1), st.integers(0, 16))
def test_macro_average_ignores_replication(cs, k):
    rows = [(16, c) for c in cs]
    assert isclose(ref.mean_pass_at_k(rows, k), ref.mean_pass_at_k(rows * 3, k), abs_tol=1e-12)


@given(st.lists(st.tuples(st.integers(0, 8), st.integers(0, 8)), min_size=1), st.integers(0, 100))
def test_swapping_pair_negates_effect_and_reverses_interval(pairs, seed):
    a, b = [(8, x) for x, _ in pairs], [(8, y) for _, y in pairs]
    d, lo, hi, p = ref.paired_bootstrap(a, b, 2, seed=seed, replicates=53)
    swapped = ref.paired_bootstrap(b, a, 2, seed=seed, replicates=53)
    assert all(
        isclose(x, y, abs_tol=1e-12) for x, y in zip(swapped, (-d, -hi, -lo, p), strict=True)
    )
