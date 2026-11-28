"""Hypothesis: the reference step is independent of how the same tokens are split into batches."""

import math
from itertools import pairwise

import torch
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

from gauntlet.spec import repo_root
from gauntlet.worker import load_module

ref = reference("mlo_grad_accum")
grader = load_module(
    repo_root() / "tasks" / "mlo_grad_accum" / "grader.py", "_grader_mlo_grad_accum"
)
V = grader.V


@st.composite
def rows(draw):
    """A list of (tokens, labels) rows with a fixed length T, some labels ignored (-100)."""
    t = draw(st.integers(1, 5))
    n = draw(st.integers(1, 9))
    xs = draw(
        st.lists(st.lists(st.integers(0, V - 1), min_size=t, max_size=t), min_size=n, max_size=n)
    )
    ys = draw(
        st.lists(
            st.lists(st.one_of(st.integers(0, V - 1), st.just(-100)), min_size=t, max_size=t),
            min_size=n,
            max_size=n,
        )
    )
    return xs, ys


def pack(xs, ys, cuts):
    """Cut the rows into consecutive micro-batches; repeated cuts make empty micro-batches."""
    t = len(xs[0])
    bounds = [0, *sorted(c % (len(xs) + 1) for c in cuts), len(xs)]
    out = []
    for a, b in pairwise(bounds):
        x = torch.tensor(xs[a:b], dtype=torch.long).reshape(b - a, t)
        y = torch.tensor(ys[a:b], dtype=torch.long).reshape(b - a, t)
        out.append((x, y))
    return out


def run(batches, **kw):
    model = grader.Toy(torch.float64)
    loss, norm = ref.train_step(model, batches, grader.Momentum(model), **kw)
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for p in model.parameters()]
    return loss, norm, grads


def assert_same(a, b, tol=1e-10):
    assert abs(a[0] - b[0]) <= tol * max(1.0, abs(a[0]))
    assert abs(a[1] - b[1]) <= tol * max(1.0, abs(a[1]))
    for g, h in zip(a[2], b[2], strict=True):
        assert float((g - h).abs().max()) <= tol * max(1.0, float(h.abs().max()))


@settings(deadline=None, max_examples=60)
@given(rows(), st.lists(st.integers(0, 50), max_size=4), st.floats(0.0, 0.5))
def test_result_does_not_depend_on_the_split(data, cuts, l2):
    xs, ys = data
    whole = run(pack(xs, ys, []), l2=l2)
    split = run(pack(xs, ys, cuts), l2=l2)
    assert_same(whole, split)


@settings(deadline=None, max_examples=40)
@given(
    rows(), st.lists(st.integers(0, 50), min_size=1, max_size=4), st.randoms(use_true_random=False)
)
def test_order_of_micro_batches_is_irrelevant(data, cuts, rnd):
    xs, ys = data
    batches = pack(xs, ys, cuts)
    shuffled = list(batches)
    rnd.shuffle(shuffled)
    assert_same(run(batches, l2=0.1), run(shuffled, l2=0.1), tol=1e-9)


@settings(deadline=None, max_examples=40)
@given(rows(), st.integers(0, 3))
def test_dead_micro_batches_change_nothing(data, n_dead):
    xs, ys = data
    t = len(xs[0])
    base = pack(xs, ys, [])
    dead = [(torch.zeros(2, t, dtype=torch.long), torch.full((2, t), -100)) for _ in range(n_dead)]
    empty = [(torch.zeros(0, t, dtype=torch.long), torch.zeros(0, t, dtype=torch.long))]
    assert_same(run(base, l2=0.2), run(dead + base + empty, l2=0.2))


@settings(deadline=None, max_examples=40)
@given(rows(), st.floats(0.01, 2.0))
def test_clipping_caps_the_norm_and_keeps_the_direction(data, max_norm):
    xs, ys = data
    batches = pack(xs, ys, [2])
    free = run(batches)
    clipped = run(batches, max_norm=max_norm)
    assert math.isclose(free[1], clipped[1], rel_tol=1e-12, abs_tol=1e-14)  # pre-clip norm
    after = math.sqrt(sum(float((g * g).sum()) for g in clipped[2]))
    assert after <= max_norm * (1 + 1e-9) + 1e-12
    if free[1] > max_norm:
        scale = after / free[1]
        for g, h in zip(clipped[2], free[2], strict=True):
            assert float((g - h * scale).abs().max()) <= 1e-9
