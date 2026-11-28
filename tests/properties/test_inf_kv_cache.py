"""Hypothesis: the reference obeys the invariances the spec implies on unseen shapes."""

import numpy as np
import torch
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("inf_kv_cache")
D, H = 8, 2
SETTINGS = settings(max_examples=40, deadline=None)


def make(seed, window=None, rollback=0):
    g = np.random.default_rng(seed)
    w = [torch.from_numpy(g.normal(0, D**-0.5, (D, D))) for _ in range(4)]
    return g, ref.CachedAttention(*w, H, window=window, rollback=rollback)


def tokens(g, b, n):
    return torch.from_numpy(g.normal(0, 1, (b, n, D)))


def left_padded(g, pads, t):
    x = tokens(g, len(pads), t)
    mask = torch.ones(len(pads), t, dtype=torch.bool)
    for b, p in enumerate(pads):
        mask[b, :p] = False
        x[b, :p] = torch.from_numpy(g.normal(0, 50, (p, D)))
    return x, mask


@st.composite
def setups(draw):
    t = draw(st.integers(1, 6))
    pads = draw(st.lists(st.integers(0, t), min_size=1, max_size=3))
    return draw(st.integers(0, 10**6)), pads, t


@SETTINGS
@given(setups(), st.lists(st.integers(1, 4), min_size=1, max_size=4))
def test_any_chunk_split_gives_the_same_outputs(setup, split):
    seed, pads, t = setup
    g, a = make(seed)
    x, mask = left_padded(g, pads, t)
    tail = tokens(g, len(pads), sum(split))
    a.prefill(x, mask)
    parts, i = [], 0
    for n in split:
        parts.append(a.decode(tail[:, i : i + n]))
        i += n
    _, b = make(seed)
    b.prefill(x, mask)
    assert torch.allclose(torch.cat(parts, 1), b.decode(tail), rtol=1e-10, atol=1e-10)


@SETTINGS
@given(setups(), st.integers(1, 4), st.integers(1, 4))
def test_truncate_undoes_a_decode(setup, n_wrong, n_right):
    seed, pads, t = setup
    g, a = make(seed)
    x, mask = left_padded(g, pads, t)
    a.prefill(x, mask)
    a.decode(tokens(g, len(pads), n_wrong))
    a.truncate(n_wrong)
    good = tokens(g, len(pads), n_right)
    _, b = make(seed)
    b.prefill(x, mask)
    assert a.lengths() == b.lengths()
    assert torch.allclose(a.decode(good), b.decode(good), rtol=1e-10, atol=1e-10)


@SETTINGS
@given(setups(), st.integers(0, 3))
def test_padding_junk_never_matters(setup, extra):
    seed, pads, t = setup
    g, a = make(seed)
    x, mask = left_padded(g, pads, t)
    out = a.prefill(x, mask)
    x2 = x.clone()
    x2[~mask] = torch.from_numpy(g.normal(0, 900, (int((~mask).sum()), D)))
    _, b = make(seed)
    assert torch.equal(b.prefill(x2, mask), out)
    assert bool((out[~mask] == 0).all())


@SETTINGS
@given(setups(), st.integers(1, 5))
def test_window_that_covers_everything_changes_nothing(setup, n):
    seed, pads, t = setup
    g, a = make(seed)
    x, mask = left_padded(g, pads, t)
    tail = tokens(g, len(pads), n)
    a.prefill(x, mask)
    plain = a.decode(tail)
    _, b = make(seed, window=t + n + 1, rollback=0)
    b.prefill(x, mask)
    assert torch.allclose(b.decode(tail), plain, rtol=1e-10, atol=1e-10)
