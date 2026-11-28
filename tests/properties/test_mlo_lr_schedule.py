"""Hypothesis: the reference schedule obeys the invariants the spec implies."""

import math
import pickle
from itertools import pairwise
from types import SimpleNamespace

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("mlo_lr_schedule")

bases = st.floats(1e-6, 10.0, allow_nan=False)
ratios = st.floats(0.0, 1.0, allow_nan=False)


@st.composite
def shapes(draw):
    total = draw(st.integers(1, 400))
    warm = draw(st.integers(0, total))
    d = total - warm
    cycles = draw(st.integers(1, max(1, d)))
    return total, warm, cycles


def fake_optimizer(*lrs):
    return SimpleNamespace(param_groups=[{"lr": lr} for lr in lrs])


@given(shapes(), bases, ratios)
def test_cycles_start_at_base_and_never_rise(shape, base, ratio):
    total, warm, cycles = shape
    d = total - warm
    lo = base * ratio
    if d == 0:
        return
    for k in range(cycles):
        start, stop = warm + (k * d) // cycles, warm + ((k + 1) * d) // cycles
        vals = [ref.lr_at(s, base, total, warm, ratio, cycles) for s in range(start, stop)]
        assert vals[0] == base
        assert all(lo <= v <= base for v in vals)
        assert all(a >= b for a, b in pairwise(vals))


@given(shapes(), bases, ratios, st.integers(0, 10**9))
def test_end_is_exactly_the_floor(shape, base, ratio, extra):
    total, warm, cycles = shape
    assert ref.lr_at(total + extra, base, total, warm, ratio, cycles) == base * ratio


@given(shapes(), bases, ratios)
def test_warmup_is_increasing_and_peaks_at_base(shape, base, ratio):
    total, warm, cycles = shape
    if warm == 0:
        return
    vals = [ref.lr_at(s, base, total, warm, ratio, cycles) for s in range(warm)]
    assert vals[-1] == base
    assert all(a < b or a == b for a, b in pairwise(vals))
    assert vals[0] > 0
    assert math.isclose(vals[0], base / warm, rel_tol=1e-12)


@given(shapes(), st.lists(bases, min_size=1, max_size=3), ratios, st.integers(0, 450))
def test_scheduler_equals_function(shape, group_bases, ratio, n):
    total, warm, cycles = shape
    opt = fake_optimizer(*group_bases)
    sched = ref.WarmupCosine(opt, total, warm, ratio, cycles)
    for _ in range(n):
        sched.step()
    assert sched.last_step == n
    for g, b in zip(opt.param_groups, group_bases, strict=True):
        assert g["lr"] == ref.lr_at(n, b, total, warm, ratio, cycles)
    assert sched.get_last_lr() == [g["lr"] for g in opt.param_groups]


@given(shapes(), bases, ratios, st.integers(0, 200), st.integers(0, 200))
def test_resume_continues_bitwise(shape, base, ratio, k, m):
    total, warm, cycles = shape
    a = ref.WarmupCosine(fake_optimizer(base), total, warm, ratio, cycles)
    for _ in range(k):
        a.step()
    state = pickle.loads(pickle.dumps(a.state_dict()))
    b = ref.WarmupCosine(fake_optimizer(123.0), 7, 0, 0.5, 1)
    b.load_state_dict(state)
    for _ in range(m):
        a.step()
        b.step()
        assert a.get_last_lr() == b.get_last_lr()
