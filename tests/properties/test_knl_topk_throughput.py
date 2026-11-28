"""Hypothesis: the reference obeys the identities of the ranking on shapes the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("knl_topk_throughput")
# small integers make dot products exact, so ties are common and every order of summation agrees
cells = st.integers(-2, 2).map(float)


@st.composite
def problems(draw):
    n_q, n, d = draw(st.integers(0, 5)), draw(st.integers(0, 14)), draw(st.integers(0, 3))
    q = draw(hnp.arrays(np.float64, (n_q, d), elements=cells))
    c = draw(hnp.arrays(np.float64, (n, d), elements=cells))
    return q, c


def brute(q, c, k, banned=None):
    """Python sort of (-score, index): the definition in the spec."""
    out_i, out_s = [], []
    for i in range(len(q)):
        pairs = [
            (-float(q[i] @ c[j]), j) for j in range(len(c)) if not banned or j not in banned[i]
        ]
        pairs.sort()
        top = pairs[: min(k, len(c))]
        pad = min(k, len(c)) - len(top)
        out_i.append([j for _, j in top] + [-1] * pad)
        out_s.append([-s for s, _ in top] + [-np.inf] * pad)
    shape = (len(q), min(k, len(c)))
    return np.array(out_i, np.int64).reshape(shape), np.array(out_s).reshape(shape)


@given(problems(), st.integers(0, 16), st.integers(1, 16))
def test_equals_the_definition(prob, k, block):
    q, c = prob
    idx, sc = ref.topk_inner_product(q, c, k, block)
    want_i, want_s = brute(q, c, k)
    assert np.array_equal(idx, want_i)
    assert np.array_equal(sc, want_s)


@given(problems(), st.integers(0, 16), st.integers(1, 20), st.integers(1, 20))
def test_block_size_does_not_matter(prob, k, b1, b2):
    q, c = prob
    a = ref.topk_inner_product(q, c, k, b1)
    b = ref.topk_inner_product(q, c, k, b2)
    assert np.array_equal(a[0], b[0])
    assert np.array_equal(a[1], b[1])


@given(problems(), st.integers(1, 16), st.integers(1, 9), st.data())
def test_smaller_k_is_a_prefix_of_larger_k(prob, k, block, data):
    q, c = prob
    small = data.draw(st.integers(0, k))
    big = ref.topk_inner_product(q, c, k, block)
    part = ref.topk_inner_product(q, c, small, block)
    assert np.array_equal(part[0], big[0][:, : part[0].shape[1]])
    assert np.array_equal(part[1], big[1][:, : part[1].shape[1]])


@given(problems(), st.integers(1, 16), st.integers(1, 9), st.data())
def test_excluding_rows_equals_deleting_them(prob, k, block, data):
    q, c = prob
    banned = [
        data.draw(st.lists(st.integers(0, max(len(c) - 1, 0)), max_size=6)) if len(c) else []
        for _ in range(len(q))
    ]
    got_i, got_s = ref.topk_inner_product(q, c, k, block, banned)
    want_i, want_s = brute(q, c, k, [set(b) for b in banned])
    assert np.array_equal(got_i, want_i)
    assert np.array_equal(got_s, want_s)


@given(problems(), st.integers(1, 16), st.integers(1, 9))
def test_returned_scores_belong_to_returned_indices(prob, k, block):
    q, c = prob
    idx, sc = ref.topk_inner_product(q, c, k, block)
    for i in range(len(q)):
        for r in range(idx.shape[1]):
            if idx[i, r] >= 0:
                assert sc[i, r] == q[i] @ c[idx[i, r]]
            else:
                assert sc[i, r] == -np.inf
        assert (idx[i][idx[i] >= 0] < len(c)).all()
        assert len(set(idx[i][idx[i] >= 0].tolist())) == (idx[i] >= 0).sum()
