"""Hypothesis: the reference meets the spec on shapes, tiles and masks the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("knl_online_softmax")
elems = st.floats(-6, 6, allow_nan=False, width=64)


@st.composite
def problems(draw):
    nb, nh = draw(st.integers(1, 2)), draw(st.integers(1, 2))
    nq, nk = draw(st.integers(0, 9)), draw(st.integers(0, 12))
    d, dv = draw(st.integers(1, 4)), draw(st.integers(1, 3))
    q = draw(hnp.arrays(np.float64, (nb, nh, nq, d), elements=elems))
    k = draw(hnp.arrays(np.float64, (nb, nh, nk, d), elements=elems))
    v = draw(hnp.arrays(np.float64, (nb, nh, nk, dv), elements=elems))
    mask = draw(st.one_of(st.none(), hnp.arrays(np.bool_, (nb, nk))))
    return q, k, v, mask, draw(st.booleans())


def dense(q, k, v, mask, causal):
    """Plain softmax attention with an explicit boolean allowed matrix."""
    nb, nh, nq, d = q.shape
    nk = k.shape[2]
    out = np.zeros((nb, nh, nq, v.shape[3]))
    for b in range(nb):
        allowed = np.ones((nq, nk), dtype=bool)
        if causal:
            allowed &= np.arange(nk)[None, :] <= np.arange(nq)[:, None] + (nk - nq)
        if mask is not None:
            allowed &= mask[b][None, :]
        for h in range(nh):
            s = q[b, h] @ k[b, h].T / np.sqrt(d)
            for i in range(nq):
                if allowed[i].any():
                    w = np.exp(s[i, allowed[i]] - s[i, allowed[i]].max())
                    out[b, h, i] = (w / w.sum()) @ v[b, h, allowed[i]]
    return out


@given(problems(), st.integers(1, 15), st.integers(1, 15))
def test_matches_dense_attention(prob, bq, bk):
    q, k, v, mask, causal = prob
    got = ref.tiled_attention(q, k, v, bq, bk, causal=causal, key_padding_mask=mask)
    np.testing.assert_allclose(got, dense(q, k, v, mask, causal), rtol=1e-10, atol=1e-12)


@given(problems(), st.integers(1, 15), st.integers(1, 15), st.integers(1, 15), st.integers(1, 15))
def test_result_does_not_depend_on_tile_sizes(prob, a, b, c, d):
    q, k, v, mask, causal = prob
    one = ref.tiled_attention(q, k, v, a, b, causal=causal, key_padding_mask=mask)
    two = ref.tiled_attention(q, k, v, c, d, causal=causal, key_padding_mask=mask)
    np.testing.assert_allclose(one, two, rtol=1e-10, atol=1e-12)


@given(problems(), st.randoms(use_true_random=False))
def test_key_order_does_not_matter_without_causal(prob, rnd):
    q, k, v, mask, _ = prob
    perm = list(range(k.shape[2]))
    rnd.shuffle(perm)
    perm = np.array(perm, dtype=int)
    base = ref.tiled_attention(q, k, v, 3, 4, key_padding_mask=mask)
    shuffled = ref.tiled_attention(
        q,
        k[:, :, perm],
        v[:, :, perm],
        3,
        4,
        key_padding_mask=None if mask is None else mask[:, perm],
    )
    np.testing.assert_allclose(base, shuffled, rtol=1e-10, atol=1e-12)


@given(problems())
def test_output_is_a_convex_combination_of_allowed_values(prob):
    q, k, v, mask, causal = prob
    got = ref.tiled_attention(q, k, v, 4, 5, causal=causal, key_padding_mask=mask)
    nq, nk = q.shape[2], k.shape[2]
    for b in range(q.shape[0]):
        allowed = np.ones((nq, nk), dtype=bool)
        if causal:
            allowed &= np.arange(nk)[None, :] <= np.arange(nq)[:, None] + (nk - nq)
        if mask is not None:
            allowed &= mask[b][None, :]
        for i in range(nq):
            if not allowed[i].any():
                assert (got[b, :, i] == 0.0).all()
                continue
            vals = v[b][:, allowed[i]]
            assert (got[b, :, i] <= vals.max(axis=1) + 1e-12).all()
            assert (got[b, :, i] >= vals.min(axis=1) - 1e-12).all()


@given(st.floats(-1e4, 1e4), st.integers(1, 6))
def test_shifting_all_scores_changes_nothing(c, bk):
    # D = 1, scale 1: adding c to every key adds c * q_i to every score of row i, a row constant
    q = np.full((1, 1, 3, 1), 1.0)
    k = np.linspace(-3, 3, 9).reshape(1, 1, 9, 1)
    v = np.linspace(0, 1, 9).reshape(1, 1, 9, 1)
    a = ref.tiled_attention(q, k, v, 2, bk, scale=1.0)
    b = ref.tiled_attention(q, k + c, v, 2, bk, scale=1.0)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
