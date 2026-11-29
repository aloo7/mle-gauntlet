"""Hypothesis: the reference obeys the identities of the loss on shapes the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

ref = reference("knl_ce_memory")
elems = st.floats(-3, 3, allow_nan=False, width=64)


@st.composite
def problems(draw):
    n, v, d = draw(st.integers(0, 9)), draw(st.integers(1, 7)), draw(st.integers(0, 4))
    h = draw(hnp.arrays(np.float64, (n, d), elements=elems))
    w = draw(hnp.arrays(np.float64, (v, d), elements=elems))
    t = draw(hnp.arrays(np.int64, (n,), elements=st.integers(-1, v - 1)))  # -1 is ignored
    return h, w, t


def run(h, w, t, **kw):
    return ref.chunked_cross_entropy(h, w, t, ignore_index=-1, **kw)


@given(problems(), st.integers(1, 12), st.integers(1, 12), st.floats(0, 1))
def test_chunk_size_does_not_matter(prob, c1, c2, eps):
    h, w, t = prob
    a = run(h, w, t, chunk=c1, label_smoothing=eps)
    b = run(h, w, t, chunk=c2, label_smoothing=eps)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(a[2], b[2], rtol=1e-10, atol=1e-13)


@given(problems(), st.floats(0, 1))
def test_logit_gradients_sum_to_zero_over_classes(prob, eps):
    # d loss / d z_i sums to 0 over classes (softmax is shift invariant), so sum_j grad_weight[j]
    # = sum_i (sum_j dz_ij) h_i must vanish for every token mix, smoothing and reduction.
    h, w, t = prob
    for red in ("mean", "sum"):
        _, _, gw = run(h, w, t, label_smoothing=eps, reduction=red)
        np.testing.assert_allclose(gw.sum(axis=0), 0.0, atol=1e-10)


@given(problems(), st.floats(0, 1))
def test_sum_is_n_times_mean_and_ignored_rows_are_zero(prob, eps):
    h, w, t = prob
    n = int((t != -1).sum())
    lm, ghm, gwm = run(h, w, t, label_smoothing=eps)
    ls, ghs, gws = run(h, w, t, label_smoothing=eps, reduction="sum")
    np.testing.assert_allclose(ls, n * lm, rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(ghs, n * ghm, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(gws, n * gwm, rtol=1e-10, atol=1e-13)
    assert not ghs[t == -1].any()


@given(problems())
def test_full_smoothing_ignores_the_targets(prob):
    # eps = 1 leaves only mean_j(-log p_j), which does not look at the target at all.
    h, w, t = prob
    t2 = np.where(t == -1, -1, (t + 1) % w.shape[0])
    a = run(h, w, t, label_smoothing=1.0)
    b = run(h, w, t2, label_smoothing=1.0)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-11, atol=1e-14)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-10, atol=1e-13)


@settings(deadline=None)
@given(problems(), st.floats(0, 1), st.randoms(use_true_random=False))
def test_gradient_matches_a_central_difference(prob, eps, rnd):
    h, w, t = prob
    if h.size == 0 or not (t != -1).any():
        return
    _, gh, gw = run(h, w, t, label_smoothing=eps)
    dh = np.array([rnd.uniform(-1, 1) for _ in range(h.size)]).reshape(h.shape)
    dw = np.array([rnd.uniform(-1, 1) for _ in range(w.size)]).reshape(w.shape)
    s = 1e-6
    up = run(h + s * dh, w + s * dw, t, label_smoothing=eps)[0]
    down = run(h - s * dh, w - s * dw, t, label_smoothing=eps)[0]
    slope = (up - down) / (2 * s)
    exact = float((gh * dh).sum() + (gw * dw).sum())
    assert abs(slope - exact) <= 1e-6 * (1 + abs(exact))
