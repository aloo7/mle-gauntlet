"""Hypothesis: the reference meets the loss scaler spec on configurations the grader never built."""

import math

import numpy as np
import torch
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("mlo_loss_scaling")


class Stub:
    """An optimiser that is only param_groups and step(); it records what it saw."""

    def __init__(self, params):
        self.param_groups = [{"params": list(params)}]
        self.calls = 0
        self.seen = []

    def step(self):
        self.calls += 1
        self.seen.append([p.grad.detach().clone() for p in self.param_groups[0]["params"]])


class Sched:
    def __init__(self):
        self.count = 0

    def step(self):
        self.count += 1


configs = st.builds(
    lambda init_pow, growth, backoff, interval, lo_pow, hi_pow: {
        "init_scale": 2.0**init_pow,
        "growth_factor": growth,
        "backoff_factor": backoff,
        "growth_interval": interval,
        "min_scale": 2.0**lo_pow,
        "max_scale": 2.0**hi_pow,
    },
    st.integers(0, 6),
    st.sampled_from([1.5, 2.0, 3.0, 10.0]),
    st.sampled_from([0.1, 0.3, 0.5, 0.9]),
    st.integers(1, 6),
    st.integers(-2, 0),
    st.integers(6, 9),
)
patterns = st.lists(st.booleans(), min_size=1, max_size=40)


def run(cfg, pattern, scaler=None):
    """One parameter, one iteration per entry of `pattern` (True means an overflow)."""
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    opt, sched = Stub([p]), Sched()
    sc = scaler or ref.LossScaler(**cfg)
    trace = []
    for bad in pattern:
        p.grad = torch.from_numpy(np.array([0.5, -0.25, 1.0]) * sc.get_scale())
        if bad:
            p.grad[1] = float("inf")
        ok, norm = sc.step(opt, scheduler=sched)
        assert ok is (not bad)
        assert norm is None
        sc.update()
        trace.append((sc.get_scale(), sc.state_dict()["growth_tracker"]))
    return sc, opt, sched, trace


@settings(derandomize=True, deadline=None, max_examples=80)
@given(configs, patterns)
def test_state_machine_matches_the_two_line_rule_and_stays_in_bounds(cfg, pattern):
    _, _, _, trace = run(cfg, pattern)
    scale, tracker = cfg["init_scale"], 0
    for bad, (got_scale, got_tracker) in zip(pattern, trace, strict=True):
        if bad:
            scale, tracker = max(scale * cfg["backoff_factor"], cfg["min_scale"]), 0
        else:
            tracker += 1
            if tracker == cfg["growth_interval"]:
                scale, tracker = min(scale * cfg["growth_factor"], cfg["max_scale"]), 0
        assert got_scale == scale
        assert got_tracker == tracker
        assert cfg["min_scale"] <= got_scale <= cfg["max_scale"]
        assert 0 <= got_tracker < cfg["growth_interval"]


@settings(derandomize=True, deadline=None, max_examples=60)
@given(configs, patterns)
def test_skipped_iterations_touch_neither_optimiser_nor_scheduler(cfg, pattern):
    _, opt, sched, _ = run(cfg, pattern)
    good = pattern.count(False)
    assert opt.calls == good
    assert sched.count == good
    # Every step the optimiser saw had the true (unscaled) gradient, never a scaled one.
    for seen in opt.seen:
        np.testing.assert_allclose(seen[0].numpy(), [0.5, -0.25, 1.0], rtol=1e-14)


@settings(derandomize=True, deadline=None, max_examples=60)
@given(configs, patterns, patterns)
def test_state_dict_round_trip_equals_continued_run(cfg, first, second):
    sc, _, _, _ = run(cfg, first)
    state = sc.state_dict()
    # Mutating the returned dict must not reach the live scaler.
    state_copy = dict(state)
    state["scale"] = 12345.0
    assert sc.state_dict() == state_copy
    twin = ref.LossScaler()
    twin.load_state_dict(state_copy)
    assert twin.state_dict() == sc.state_dict()
    _, _, _, want = run(cfg, second, scaler=sc)
    _, _, _, got = run(cfg, second, scaler=twin)
    assert got == want


@settings(derandomize=True, deadline=None, max_examples=60)
@given(
    st.lists(st.floats(-8, 8, width=32), min_size=1, max_size=9),
    st.sampled_from([2.0**k for k in range(-3, 8)]),
    st.floats(1e-3, 50.0),
    st.booleans(),
)
def test_clip_never_exceeds_max_norm_and_unscale_then_step_does_not_divide_twice(
    vals, S, max_norm, manual
):
    true = np.array(vals, dtype=np.float64)
    p = torch.nn.Parameter(torch.zeros(len(vals), dtype=torch.float64))
    p.grad = torch.from_numpy(true * S)
    opt = Stub([p])
    sc = ref.LossScaler(init_scale=S, min_scale=2.0**-3, max_scale=2.0**8)
    if manual:
        sc.unscale_(opt)
    ok, norm = sc.step(opt, max_norm=max_norm)
    assert ok is True
    want_norm = math.sqrt(float((true**2).sum()))
    assert math.isclose(norm, want_norm, rel_tol=1e-12, abs_tol=1e-300)
    seen = opt.seen[0][0].numpy()
    after = math.sqrt(float((seen**2).sum()))
    assert after <= max_norm * (1 + 1e-12)
    if want_norm + 1e-6 <= max_norm:
        np.testing.assert_allclose(seen, true, rtol=1e-12, atol=1e-300)
