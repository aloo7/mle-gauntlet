"""Hypothesis: the reference step keeps its promises on rows and draws the grader never saw."""

import numpy as np
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("inf_spec_decode")


class Script:
    def __init__(self, values):
        self.values, self.used = list(values), 0

    def random(self):
        v = self.values[self.used]
        self.used += 1
        return float(v)


def rows_for(seed, v, n=16):
    g = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        w = g.random(v) + 0.02
        w[g.random(v) < 0.3] = 0.0
        if not w.any():
            w[0] = 1.0
        out.append(w / w.sum())
    return out


def row_of(pool, ctx):
    return pool[sum((t + 1) * (i + 3) for i, t in enumerate(ctx)) % len(pool)]


uniform = st.floats(0.0, 1.0, exclude_max=True)
cases = st.tuples(
    st.integers(2, 6),  # V
    st.integers(0, 4),  # gamma
    st.integers(0, 10_000),  # row seed
    st.lists(st.integers(0, 5), max_size=3),  # prefix
    st.lists(uniform, min_size=9, max_size=9),  # draws, more than a step can use
)


def run(case, same_rows=False, target_pool=None):
    v, gamma, seed, prefix, us = case
    prefix = [t % v for t in prefix]
    dpool = rows_for(seed, v)
    tpool = dpool if same_rows else (target_pool or rows_for(seed + 1, v))
    script = Script(us)
    out = ref.speculative_step(
        lambda ctxs: np.array([row_of(tpool, c) for c in ctxs]),
        lambda ctx: row_of(dpool, ctx).copy(),
        prefix,
        gamma,
        script,
    )
    return out, script.used, prefix, tpool, gamma


@given(cases)
@settings(deadline=None)
def test_tokens_are_ints_in_range_and_possible_under_the_target(case):
    out, _, prefix, tpool, gamma = run(case)
    v = case[0]
    assert type(out) is list
    assert 1 <= len(out) <= gamma + 1
    for j, tok in enumerate(out):
        assert type(tok) is int
        assert 0 <= tok < v
        # every emitted token, accepted draft, correction or bonus, has target probability > 0
        assert row_of(tpool, prefix + out[:j])[tok] > 0


@given(cases)
@settings(deadline=None)
def test_equal_models_accept_every_draft_token(case):
    out, used, _, _, gamma = run(case, same_rows=True)
    assert len(out) == gamma + 1
    assert used == 2 * gamma + 1


@given(cases)
@settings(deadline=None)
def test_draw_count_follows_the_length(case):
    out, used, _, _, gamma = run(case)
    # all accepted: gamma + gamma + 1 draws; rejected at position k: gamma + (k + 1) + 1
    assert used == (2 * gamma + 1 if len(out) == gamma + 1 else gamma + len(out) + 1)


@given(cases)
@settings(deadline=None)
def test_a_deterministic_target_gives_its_greedy_chain(case):
    v = case[0]
    chain = [np.eye(v)[(3 * i + 1) % v] for i in range(16)]
    out, _, prefix, _, _ = run(case, target_pool=chain)
    # one-hot rows indexed by the same context hash: every token must be the one-hot's token
    for j, tok in enumerate(out):
        assert row_of(chain, prefix + out[:j])[tok] == 1.0
