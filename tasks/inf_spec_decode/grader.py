"""Ground truth for one speculative decoding step.

Three independent kinds of evidence, none of which looks at the reference:

* Hand scenarios with a scripted `rng`: every uniform draw is chosen by hand, the expected tokens
  are worked out in a comment, and the number of draws the step consumes is checked exactly.
* A differential run against `oracle`, a plain Python transcription of the spec (lists, `bisect`,
  `itertools.accumulate`), on random rows that include zeros, equal rows and rows that differ by
  one unit in the last place, with boundary values among the draws.
* Two proofs that the output distribution is the target's: an exact enumeration over a grid of
  draws with Fractions (dyadic probabilities make every threshold land on the grid), and a
  chi-square on the joint of three consecutive tokens of a Markov target.
"""

import itertools
from bisect import bisect_right
from collections import Counter
from fractions import Fraction

import numpy as np

from gauntlet import Check, checker, exact_equal, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

BELOW_ONE = float(np.nextafter(1.0, 0.0))  # 1 - 2**-53, the largest value rng.random() can return


# ---------------------------------------------------------------- test doubles


class Script:
    """An rng that replays fixed values and fails on a call the spec does not allow."""

    def __init__(self, values):
        self.values = [float(v) for v in values]
        self.used = 0

    def random(self):
        if self.used >= len(self.values):
            raise AssertionError(
                f"rng.random() was called a {self.used + 1}th time, "
                f"the spec allows {len(self.values)}"
            )
        v = self.values[self.used]
        self.used += 1
        return v


def _plain(ctx, what, prefix):
    expect(type(ctx) is list, f"{what}: expected a list, got {type(ctx).__name__}")
    expect(all(type(t) is int for t in ctx), f"{what}: tokens must be Python ints")
    expect(ctx is not prefix, f"{what}: the caller's own prefix object was passed")


class Draft:
    """draft_fn that records the context it was given and can scribble on it afterwards."""

    def __init__(self, row_fn, prefix, mutate=False):
        self.row_fn, self.prefix, self.mutate, self.calls = row_fn, prefix, mutate, []

    def __call__(self, ctx):
        _plain(ctx, "draft_fn context", self.prefix)
        self.calls.append(list(ctx))
        row = np.array(self.row_fn(tuple(ctx)), dtype=np.float64)
        if self.mutate:
            ctx.append(99)
        return row


class Target:
    """target_fn that records every batch it was given and can scribble on the contexts."""

    def __init__(self, row_fn, prefix, mutate=False):
        self.row_fn, self.prefix, self.mutate, self.calls = row_fn, prefix, mutate, []

    def __call__(self, ctxs):
        expect(
            type(ctxs) is list, f"target_fn argument: expected a list, got {type(ctxs).__name__}"
        )
        for c in ctxs:
            _plain(c, "target_fn context", self.prefix)
        expect(len({id(c) for c in ctxs}) == len(ctxs), "target_fn contexts share a list object")
        self.calls.append([list(c) for c in ctxs])
        rows = np.array([self.row_fn(tuple(c)) for c in ctxs], dtype=np.float64)
        if self.mutate:
            for c in ctxs:
                c.append(98)
        return rows


def by_pos(n_prefix, rows):
    """Row for a context depends only on how many tokens were added after the prefix."""
    return lambda ctx: rows[len(ctx) - n_prefix]


def play(
    sol,
    draft_rows,
    target_rows,
    prefix,
    gamma,
    us,
    want,
    drafts,
    stop=None,
    mutate=False,
    label="",
):
    """Run one step with scripted draws and compare tokens, calls and the draw count."""
    given = list(prefix)
    n = len(prefix)
    draft = Draft(by_pos(n, draft_rows), given, mutate)
    target = Target(by_pos(n, target_rows), given, mutate)
    script = Script(us)
    kw = {} if stop is None else {"stop_token": stop}
    out = sol.speculative_step(target, draft, given, gamma, script, **kw)
    expect(type(out) is list, f"{label}: expected a list, got {type(out).__name__}")
    exact_equal(out, want, f"{label}: tokens")
    exact_equal(given, list(prefix), f"{label}: prefix was modified")
    exact_equal(
        draft.calls,
        [list(prefix) + drafts[:i] for i in range(gamma)],
        f"{label}: draft_fn contexts",
    )
    exact_equal(
        target.calls,
        [[list(prefix) + drafts[:i] for i in range(gamma + 1)]],
        f"{label}: target_fn must be called once with all gamma + 1 contexts",
    )
    expect(
        script.used == len(us),
        f"{label}: rng.random() was used {script.used} times, the spec says {len(us)}",
    )
    return out


# ---------------------------------------------------------------- the oracle


def _draw(w, t):
    c = []
    run = 0.0
    for x in w:
        run += x
        c.append(run)
    i = bisect_right(c, t)  # first index with c[i] > t
    if i >= len(c):
        i = max(j for j, x in enumerate(w) if x > 0)
    return i


def oracle(draft_row, target_row, prefix, gamma, script, stop):
    """The spec, line by line, on Python lists."""
    ctx = list(prefix)
    drafts, qs = [], []
    for _ in range(gamma):
        q = draft_row(tuple(ctx + drafts))
        qs.append(q)
        drafts.append(_draw(q, script.random()))
    ps = [target_row(tuple(ctx + drafts[:i])) for i in range(gamma + 1)]
    out = []
    for i, x in enumerate(drafts):
        u = script.random()
        if u * qs[i][x] < ps[i][x]:
            out.append(x)
            if x == stop:
                return out
            continue
        r = [max(a - b, 0.0) for a, b in zip(ps[i], qs[i], strict=True)]
        s = 0.0
        for a in r:
            s += a
        u2 = script.random()
        out.append(_draw(r, u2 * s) if s > 0 else _draw(ps[i], u2))
        return out
    out.append(_draw(ps[gamma], script.random()))
    return out


# ---------------------------------------------------------------- hand scenarios


@check(
    req="R1",
    proves="a plain two token step returns ints in order and calls target once",
    obvious=True,
)
def basic_step(sol):
    # prefix [7, 3], gamma 2, V 3.
    # q0 = [.5, .25, .25]  c = [.5, .75, 1]   u .1 -> token 0
    # q1 = [.25, .5, .25]  c = [.25, .75, 1]  u .6 -> token 1
    # accept 0: .9 * .5 = .45 < p0[0] = .75; accept 1: .9 * .5 = .45 < p1[1] = .75.
    # bonus from p2 = [.125, .75, .125]: c = [.125, .875, 1], u .5 -> token 1.
    play(
        sol,
        draft_rows=[[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]],
        target_rows=[[0.75, 0.125, 0.125], [0.125, 0.75, 0.125], [0.125, 0.75, 0.125]],
        prefix=[7, 3],
        gamma=2,
        us=[0.1, 0.6, 0.9, 0.9, 0.5],
        want=[0, 1, 1],
        drafts=[0, 1],
        label="all accepted",
    )


@check(req="R2", proves="draft tokens come from the inverse CDF rule, one draw each and in order")
def draft_inverse_cdf(sol):
    cases = [
        ([0.25, 0.25, 0.5], 0.25, 1, "a draw exactly on a boundary picks the next token"),
        ([0.0, 0.0, 0.5, 0.5], 0.0, 2, "u = 0 skips leading zero-probability tokens"),
        ([0.5, 0.0, 0.5, 0.0], 0.5, 2, "a zero-probability token on a boundary is not picked"),
        ([0.125, 0.0, 0.0, 0.875], 0.5, 3, "a run of zeros is skipped"),
        ([0.1] * 10 + [0.0], BELOW_ONE, 9, "rounded total <= u gives the last positive token"),
        # float64 cumulative sum c = [.1, .30000000000000004, 1] and u = .300000005 lies above
        # c[1], so the token is 2. A float32 sum puts c[1] at .30000001192 and gives 1.
        ([0.1, 0.2, 0.7], 0.300000005, 2, "the cumulative sum is float64, not float32"),
    ]
    for q, u, x, label in cases:
        # p0 == q0 so the draft token is always accepted; the bonus is token 0 from a one-hot row.
        play(
            sol,
            draft_rows=[q],
            target_rows=[q, [1.0] + [0.0] * (len(q) - 1)],
            prefix=[5],
            gamma=1,
            us=[u, 0.5, 0.5],
            want=[x, 0],
            drafts=[x],
            label=label,
        )
    # Order of draws: all three draft draws first (.1, .3, .6 -> tokens 0, 1, 2 of a uniform
    # row), then three acceptance draws, then the bonus (.8 -> token 3).
    uni = [0.25] * 4
    play(
        sol,
        draft_rows=[uni, uni, uni],
        target_rows=[uni, uni, uni, uni],
        prefix=[],
        gamma=3,
        us=[0.1, 0.3, 0.6, 0.9, 0.9, 0.9, 0.8],
        want=[0, 1, 2, 3],
        drafts=[0, 1, 2],
        label="draft draws come first, in order",
    )


@check(req="R4", proves="acceptance is the strict test u*q < p, including p = 0 at u = 0")
def acceptance_rule(sol):
    # Each case: gamma 1, prefix [], draft draw ux, acceptance draw ua, last draw u3.
    # name, q0, p0, p1, ux, ua, u3, drafted token, expected output
    cases = [
        # q0 c = [.5, 1, 1], ux .25 -> token 0, ratio p/q = .25/.5. u*q < p iff u < .5, so
        # ua = .5 is a rejection. r = [0, 0, .25], s = .25, u3 .5 -> threshold .125 -> token 2.
        ("u*q == p rejects", [0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 1, 0], 0.25, 0.5, 0.5, 0, [2]),
        # One ulp below the boundary accepts; the bonus from p1 = [0, 1, 0] is token 1.
        (
            "just below u*q == p accepts",
            [0.5, 0.5, 0],
            [0.25, 0.5, 0.25],
            [0, 1, 0],
            0.25,
            float(np.nextafter(0.5, 0.0)),
            0.5,
            0,
            [0, 1],
        ),
        # q > 0 and p = 0: u*q = 0 is not < 0, so u = 0 rejects. r = [0, 0, .5], s = .5,
        # u3 .3 -> threshold .15, c = [0, 0, .5] -> token 2.
        (
            "p = 0 rejects even at u = 0",
            [0.5, 0.5, 0],
            [0, 0.5, 0.5],
            [0, 1, 0],
            0.25,
            0.0,
            0.3,
            0,
            [2],
        ),
        # p == q accepts at the largest draw: (1 - 2**-53) * .25 < .25. Draft c = [.5, .75, 1]
        # takes token 2 at ux .9. Bonus from p1 = [.25, .25, .5], c = [.25, .5, 1], u3 .5 -> 2.
        (
            "p == q accepts at u = 1 - 2**-53",
            [0.5, 0.25, 0.25],
            [0.5, 0.25, 0.25],
            [0.25, 0.25, 0.5],
            0.9,
            BELOW_ONE,
            0.5,
            2,
            [2, 2],
        ),
        # p > q accepts for every u. q0 c = [.25, 1, 1], ux .1 -> token 0, p/q = 2.
        # Bonus from p1 = [.5, .5, 0], c = [.5, 1, 1], u3 .5 -> token 1 (the boundary).
        (
            "p > q always accepts",
            [0.25, 0.75, 0],
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 0],
            0.1,
            BELOW_ONE,
            0.5,
            0,
            [0, 1],
        ),
        # Rounding makes u*q < p differ from u < p/q. q = .3, p = .27, ua = .9: fl(.9 * .3) is
        # not below .27, so it rejects (the quotient form accepts). r = [0, .46, 0], s = .46,
        # u3 .5 -> threshold .23 -> token 1.
        (
            "u*q < p, not u < p/q (reject)",
            [0.3, 0.7, 0],
            [0.27, 0.73, 0],
            [0, 1, 0],
            0.1,
            0.9,
            0.5,
            0,
            [1],
        ),
        # q = .4, p = .23, ua = .575: .575 * .4 < .23 holds in floats (the quotient form says no),
        # so it accepts, and the bonus from p1 = [0, 1, 0] is token 1.
        (
            "u*q < p, not u < p/q (accept)",
            [0.4, 0.6, 0],
            [0.23, 0.77, 0],
            [0, 1, 0],
            0.2,
            0.575,
            0.5,
            0,
            [0, 1],
        ),
        # Token 1: q = .75, p = .25. u*q < p iff u < 1/3. ua .3 accepts (.225 < .25); the
        # bonus is token 1 again (p1 c = [.5, 1, 1], u3 .5).
        (
            "ratio 1/3, below",
            [0.25, 0.75, 0],
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 0],
            0.5,
            0.3,
            0.5,
            1,
            [1, 1],
        ),
        # ua .34 rejects (.255 >= .25). r = [.25, 0, .25], s = .5, u3 .5 -> threshold .25,
        # c = [.25, .25, .5] -> token 2.
        (
            "ratio 1/3, above",
            [0.25, 0.75, 0],
            [0.5, 0.25, 0.25],
            [0.5, 0.5, 0],
            0.5,
            0.34,
            0.5,
            1,
            [2],
        ),
    ]
    for name, q0, p0, p1, ux, ua, u3, x, want in cases:
        play(
            sol,
            draft_rows=[q0],
            target_rows=[p0, p1],
            prefix=[],
            gamma=1,
            us=[ux, ua, u3],
            want=want,
            drafts=[x],
            label=name,
        )


@check(req="R4", proves="equal draft and target rows accept every token, then a bonus follows")
def identical_models_accept_all(sol):
    # gamma 4, V 5, non-dyadic rows so that p == q is exact only because the numbers are the same.
    q = [
        [0.1, 0.2, 0.3, 0.15, 0.25],  # c = [.1, .3, .6, .75, 1]  u .5  -> 2
        [0.3, 0.1, 0.1, 0.2, 0.3],  # c = [.3, .4, .5, .7, 1]   u .45 -> 2
        [0.05, 0.45, 0.25, 0.2, 0.05],  # c = [.05, .5, .75, .95, 1] u .99 -> 4
        [0.2, 0.2, 0.2, 0.2, 0.2],  # u .7 -> 3
    ]
    p4 = [0.4, 0.1, 0.1, 0.1, 0.3]  # c = [.4, .5, .6, .7, 1], bonus u .55 -> 2
    play(
        sol,
        draft_rows=q,
        target_rows=[*q, p4],
        prefix=[1, 2],
        gamma=4,
        us=[0.5, 0.45, 0.99, 0.7, *[BELOW_ONE] * 4, 0.55],
        want=[2, 2, 4, 3, 2],
        drafts=[2, 2, 4, 3],
        label="p == q",
    )


@check(
    req="R6",
    proves="the bonus is one draw from the row after the last draft token; a rejection has none",
)
def bonus_row_and_no_bonus_after_rejection(sol):
    # V 4, gamma 2. q0 = [.25] * 4: u .6 -> c = [.25, .5, .75, 1] -> token 2.
    # q1 = [.5, .5, 0, 0]: u .7 -> c = [.5, 1, 1, 1] -> token 1. Drafts [2, 1].
    q0 = [0.25] * 4
    q1 = [0.5, 0.5, 0.0, 0.0]
    # p0 = q0 and p1 = q1: acceptance draws .9 accept both (.9 * .25 < .25, .9 * .5 < .5).
    # Bonus from p2 = [.125, .25, .25, .375]: c = [.125, .375, .625, 1], u .375 sits on a
    # boundary and picks the next token, 2. The row of the last draft position (q1) would give 0.
    p2 = [0.125, 0.25, 0.25, 0.375]
    play(
        sol,
        [q0, q1],
        [q0, q1, p2],
        [3],
        2,
        [0.6, 0.7, 0.9, 0.9, 0.375],
        [2, 1, 2],
        [2, 1],
        label="bonus row",
    )
    # Same drafts, but p1 = [.25] * 4 rejects token 1 (.9 * .5 >= .25). Residual
    # [0, 0, .25, .25], s .5, u' .5 -> threshold .25 -> c = [0, 0, .25, .5] -> token 3.
    # Five draws in all: no bonus after a rejection, and p2 is never used.
    play(
        sol,
        [q0, q1],
        [q0, q0, p2],
        [3],
        2,
        [0.6, 0.7, 0.9, 0.9, 0.5],
        [2, 3],
        [2, 1],
        label="rejected",
    )
    # Rejected at the first position: the second draft token is dropped and nothing follows.
    # p0 = [.5, .5, 0, 0] rejects token 2 (p = 0). Residual [.25, .25, 0, 0] -> s .5; u' .9 ->
    # threshold .45 -> c = [.25, .5, .5, .5] -> token 1. Four draws.
    play(
        sol,
        [q0, q1],
        [q1, q1, p2],
        [3],
        2,
        [0.6, 0.7, 0.0, 0.9],
        [1],
        [2, 1],
        label="first rejected",
    )


@check(
    req="R5",
    proves="the correction comes from max(p - q, 0) of the rejected position, scaled by its sum",
)
def residual_correction(sol):
    # A. gamma 3, V 4, reject at position 1.
    # q0 = [.5, .25, .125, .125], q1 = [.25] * 4, q2 = [.5, .5, 0, 0]; p0 == q0.
    # p1 = [1, 4, 6, 5] / 16, p2 = [.5, 0, .25, .25], p3 uniform.
    # Draft draws .1, .1, .3 -> tokens 0, 0, 0. Position 0: .9 * .5 = .45 < .5 accepts.
    # Position 1: .5 * .25 = .125 >= 1/16 rejects. r = [0, 0, 2/16, 1/16], s = 3/16,
    # c = [0, 0, .125, .1875]. u' .7 -> threshold .13125 -> 3; u' .5 -> .09375 -> 2;
    # u' .2 -> .0375 -> 2. Drawing from p1 would give 3, 2, 1; no scale (u' itself) gives 3, 3, 3.
    q = [[0.5, 0.25, 0.125, 0.125], [0.25] * 4, [0.5, 0.5, 0.0, 0.0]]
    p = [q[0], [1 / 16, 4 / 16, 6 / 16, 5 / 16], [0.5, 0.0, 0.25, 0.25], [0.25] * 4]
    for u2, tok in ((0.7, 3), (0.5, 2), (0.2, 2)):
        play(
            sol,
            draft_rows=q,
            target_rows=p,
            prefix=[2],
            gamma=3,
            us=[0.1, 0.1, 0.3, 0.9, 0.5, u2],
            want=[0, tok],
            drafts=[0, 0, 0],
            label=f"reject at position 1, u' = {u2}",
        )
    # B. reject at position 0 of gamma 2, V 3, prefix empty.
    # q0 = [.25, .5, .25], q1 = [.5, .25, .25]; p0 = [.5, .125, .375].
    # Draft draws .5, .1 -> tokens 1, 0. Position 0: .5 * .5 = .25 >= .125 rejects.
    # r = [.25, 0, .125], s = .375, c = [.25, .25, .375].
    # u' .9 -> .3375 -> 2; u' .1 -> .0375 -> 0; u' .7 -> .2625 -> 2.
    qb = [[0.25, 0.5, 0.25], [0.5, 0.25, 0.25]]
    pb = [[0.5, 0.125, 0.375], [0.25, 0.25, 0.5], [0.5, 0.5, 0.0]]
    for u2, tok in ((0.9, 2), (0.1, 0), (0.7, 2)):
        play(
            sol,
            draft_rows=qb,
            target_rows=pb,
            prefix=[],
            gamma=2,
            us=[0.5, 0.1, 0.5, u2],
            want=[tok],
            drafts=[1, 0],
            label=f"reject at position 0, u' = {u2}",
        )
    # D. the threshold is u' * s, the residual is not normalised. q0 = [.1, 0, .9],
    # p0 = [.4, .1, .5]. Draft draw .5 -> token 2, ua .9: .9 * .9 >= .5 rejects.
    # r = [.30000000000000004, .1, 0], c = [.30000000000000004, .4, .4], s = .4 and
    # u' * s = .75 * .4 = .30000000000000004 sits exactly on c[0], so the draw picks token 1.
    # Dividing r by s first gives .7500000000000001 > .75 and picks token 0.
    play(
        sol,
        draft_rows=[[0.1, 0.0, 0.9]],
        target_rows=[[0.4, 0.1, 0.5], [0.0, 1.0, 0.0]],
        prefix=[],
        gamma=1,
        us=[0.5, 0.9, 0.75],
        want=[1],
        drafts=[2],
        label="residual threshold is u' * s, not a normalised residual",
    )
    # C. reject at the last position (1) of gamma 2, V 2, prefix [1, 1].
    # q0 = p0 = [.5, .5]; q1 = [.25, .75], p1 = [.75, .25]. Draft draws .7, .5 -> tokens 1, 1.
    # Position 0 accepts (.9 * .5 < .5). Position 1: .5 * .75 = .375 >= .25 rejects.
    # r = [.5, 0], s = .5, c = [.5, .5], u' .9 -> .45 -> token 0.
    play(
        sol,
        draft_rows=[[0.5, 0.5], [0.25, 0.75]],
        target_rows=[[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]],
        prefix=[1, 1],
        gamma=2,
        us=[0.7, 0.5, 0.9, 0.5, 0.9],
        want=[1, 0],
        drafts=[1, 1],
        label="reject at the last position",
    )


@check(req="R5", proves="a residual that rounds to zero falls back to the target row, without NaN")
def zero_residual_falls_back(sol):
    below_half = float(np.nextafter(0.5, 0.0))  # 0.5 - 2**-54
    # A. V 2. q0 = [.5, .5], p0 = [.5, 0.5 - 2**-54]. Draft draw .75 -> token 1.
    # ua = 1 - 2**-53: ua * .5 = .5 - 2**-54 = p0[1], and the test is strict, so it rejects.
    # r = max(p0 - q0, 0) = [0, 0], s = 0 -> draw from p0 (c = [.5, 1]): u' .3 -> 0, u' .6 -> 1.
    for u2, tok in ((0.3, 0), (0.6, 1)):
        play(
            sol,
            draft_rows=[[0.5, 0.5]],
            target_rows=[[0.5, below_half], [1.0, 0.0]],
            prefix=[],
            gamma=1,
            us=[0.75, BELOW_ONE, u2],
            want=[tok],
            drafts=[1],
            label=f"zero residual at position 0, u' = {u2}",
        )
    # B. the same one level deeper. q0 = p0 = [.5, .25, .25] (accepts, .5 * .25 < .5).
    # q1 = [.5, .5, 0], p1 = [.5, 0.5 - 2**-54, 0]. Draft draws .1 -> 0, .75 -> 1.
    # Position 1 rejects as above, s = 0, draw from p1 (c = [.5, 1, 1]): u' .9 -> 1, u' .2 -> 0.
    for u2, tok in ((0.9, 1), (0.2, 0)):
        play(
            sol,
            draft_rows=[[0.5, 0.25, 0.25], [0.5, 0.5, 0.0]],
            target_rows=[[0.5, 0.25, 0.25], [0.5, below_half, 0.0], [1.0, 0.0, 0.0]],
            prefix=[4],
            gamma=2,
            us=[0.1, 0.75, 0.5, BELOW_ONE, u2],
            want=[0, tok],
            drafts=[0, 1],
            label=f"zero residual at position 1, u' = {u2}",
        )

    # C. the residual is zero because p <= q everywhere, with p = 0 where q is tiny and positive.
    # q0 = [2**-60, .5, .5] (sums to 1 in floats), p0 = [0, .5, .5]. Draft draw 0 -> token 0.
    # ua = 0 rejects (0 * q = 0 is not < 0). r = 0, s = 0, so draw from p0 (c = [0, .5, 1]):
    # u' 0 -> 1, u' .6 -> 2. Drawing from q0 would give token 0, which the target forbids.
    for u2, tok in ((0.0, 1), (0.6, 2)):
        play(
            sol,
            draft_rows=[[2.0**-60, 0.5, 0.5]],
            target_rows=[[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]],
            prefix=[],
            gamma=1,
            us=[0.0, 0.0, u2],
            want=[tok],
            drafts=[0],
            label=f"zero residual, p = 0 where q > 0, u' = {u2}",
        )


@check(req="R7", proves="an accepted stop token ends the step; a rejected one is ordinary")
def stop_token(sol):
    uni = [0.25] * 4
    rows = [uni, uni, uni]  # draft rows; p rows are the same, so every draft token is accepted
    # Draft draws .1, .3, .6 -> tokens 0, 1, 2. Acceptance draws .9 accept everything.
    play(  # stop 1 is drafted second and accepted: output ends there, no later draws.
        sol, rows, [*rows, uni], [3], 3, [0.1, 0.3, 0.6, 0.9, 0.9], [0, 1], [0, 1, 2], stop=1
    )
    play(  # stop 0 (falsy) is the first token: output is just [0]
        sol, rows, [*rows, uni], [3], 3, [0.1, 0.3, 0.6, 0.9], [0], [0, 1, 2], stop=0
    )
    play(  # stop 2 is the last draft token: accepted, and there is no bonus after it
        sol,
        rows,
        [*rows, uni],
        [3],
        3,
        [0.1, 0.3, 0.6, 0.9, 0.9, 0.9],
        [0, 1, 2],
        [0, 1, 2],
        stop=2,
    )
    # p0 = [0, .5, .25, .25]: token 0 is drafted and rejected (.5 * .25 >= 0). r = [0, .25, 0, 0],
    # s = .25, u' .3 -> threshold .075 -> token 1. Stop 0 was only drafted, so it is ignored.
    p0 = [0.0, 0.5, 0.25, 0.25]
    play(sol, rows, [p0, uni, uni, uni], [3], 3, [0.1, 0.3, 0.6, 0.5, 0.3], [1], [0, 1, 2], stop=0)
    # The correction itself is the stop token: it is just the last token.
    play(sol, rows, [p0, uni, uni, uni], [3], 3, [0.1, 0.3, 0.6, 0.5, 0.3], [1], [0, 1, 2], stop=1)
    # The bonus is the stop token: p3 = [0, 0, 0, 1] -> token 3.
    p3 = [0.0, 0.0, 0.0, 1.0]
    play(
        sol,
        rows,
        [*rows, p3],
        [3],
        3,
        [0.1, 0.3, 0.6, 0.9, 0.9, 0.9, 0.5],
        [0, 1, 2, 3],
        [0, 1, 2],
        stop=3,
    )
    # A stop token that never appears changes nothing.
    play(
        sol,
        rows,
        [*rows, uni],
        [3],
        3,
        [0.1, 0.3, 0.6, 0.9, 0.9, 0.9, 0.8],
        [0, 1, 2, 3],
        [0, 1, 2],
        stop=7,
    )


@check(req="R3", proves="target_fn is called once with all gamma + 1 contexts, whatever follows")
def target_called_once_with_all_contexts(sol):
    q = [0.5, 0.25, 0.25]
    # Rejected at position 0 of gamma 3: p0 = [0, .5, .5]. Draft draws .1 x3 -> tokens 0, 0, 0.
    # .3 * .5 >= 0 rejects; r = [0, .25, .25], s = .5, c = [0, .25, .5], u' .3 -> .15 -> token 1.
    play(
        sol,
        [q, q, q],
        [[0.0, 0.5, 0.5], q, q, q],
        [8],
        3,
        [0.1, 0.1, 0.1, 0.3, 0.3],
        [1],
        [0, 0, 0],
        label="rejected at once",
    )
    # A stop token drafted first and accepted: the step ends at once, still one full batch.
    play(
        sol, [q, q], [q, q, q], [], 2, [0.1, 0.1, 0.5], [0], [0, 0], stop=0, label="stopped at once"
    )
    # Everything accepted.
    play(
        sol,
        [q, q],
        [q, q, q],
        [4, 4],
        2,
        [0.1, 0.6, 0.5, 0.5, 0.5],
        [0, 1, 1],
        [0, 1],
        label="all accepted",
    )


@check(req="R1", proves="gamma = 0 is one draw from p0, gamma < 0 raises before anything is called")
def gamma_zero_and_errors(sol):
    # gamma 0: no draft call, one batch of one context, one draw. p0 = [.25, .5, .25]:
    # c = [.25, .75, 1], u .25 -> token 1 (boundary).
    p0 = [0.25, 0.5, 0.25]
    play(sol, [], [p0], [4, 5], 0, [0.25], [1], [], label="gamma 0")
    # Empty prefix, p0 = [0, .5, .5]: c = [0, .5, 1], u 0 -> token 1.
    play(sol, [], [[0.0, 0.5, 0.5]], [], 0, [0.0], [1], [], label="gamma 0, empty prefix, u = 0")
    # Tail: p0 = [.1] * 10 + [0], u = 1 - 2**-53 -> the last positive token, 9.
    tail = [0.1] * 10 + [0.0]
    play(sol, [], [tail], [], 0, [BELOW_ONE], [9], [], label="gamma 0, rounded total below u")
    prefix = [1]
    draft = Draft(by_pos(1, []), prefix)
    target = Target(by_pos(1, []), prefix)
    script = Script([])
    raises(ValueError, sol.speculative_step, target, draft, prefix, -1, script)
    expect(
        not draft.calls and not target.calls and script.used == 0,
        "gamma < 0 must raise before draft_fn, target_fn or rng is used",
    )


@check(
    req="R1", proves="callbacks may scribble on the lists they receive without changing the step"
)
def callbacks_may_mutate_arguments(sol):
    q = [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]]
    play(
        sol,
        q,
        [[0.75, 0.125, 0.125], [0.125, 0.75, 0.125], [0.125, 0.75, 0.125]],
        [7, 3],
        2,
        [0.1, 0.6, 0.9, 0.9, 0.5],
        [0, 1, 1],
        [0, 1],
        mutate=True,
        label="all accepted",
    )
    play(
        sol,
        [[0.25, 0.5, 0.25], [0.5, 0.25, 0.25]],
        [[0.5, 0.125, 0.375], [0.25, 0.25, 0.5], [0.5, 0.5, 0.0]],
        [],
        2,
        [0.5, 0.1, 0.5, 0.9],
        [2],
        [1, 0],
        mutate=True,
        label="rejected",
    )


# ---------------------------------------------------------------- differential run


def _pool(g, v, n, sparse):
    rows = []
    for _ in range(n):
        w = g.random(v) + 0.05
        if sparse:
            w[g.random(v) < 0.3] = 0.0
        if not w.any():
            w[0] = 1.0
        rows.append((w / w.sum()).tolist())
    return rows


def _ctx_hash(ctx):
    h = 0
    for t in ctx:
        h = (h * 7 + t + 1) % 997
    return h


@check(req="R8", proves="tokens and the exact number of draws match an oracle on 500 random steps")
def random_scripted_differential(sol):
    g = rng(11)
    pool_n = 32
    for trial in range(500):
        v = int(g.integers(2, 7))
        gamma = int(g.integers(0, 5))
        draft_pool = _pool(g, v, pool_n, sparse=True)
        target_pool = _pool(g, v, pool_n, sparse=True)
        for i in range(pool_n):
            if i % 4 == 0:  # p == q exactly
                target_pool[i] = list(draft_pool[i])
            elif i % 8 == 1:  # p == q except for one unit in the last place
                row = list(draft_pool[i])
                j = max(range(v), key=lambda k: row[k])
                row[j] = float(np.nextafter(row[j], 0.0))
                target_pool[i] = row

        def draft_row(ctx, dp=draft_pool):
            return dp[_ctx_hash(ctx) % pool_n]

        def target_row(ctx, tp=target_pool):
            return tp[_ctx_hash(ctx) % pool_n]

        prefix = [int(t) for t in g.integers(0, v, int(g.integers(0, 4)))]
        stop = int(g.integers(0, v)) if g.random() < 0.4 else None
        special = [0.0, BELOW_ONE, 0.5, 0.25, 0.75, 0.125]
        us = [
            special[int(g.integers(0, len(special)))] if g.random() < 0.25 else float(g.random())
            for _ in range(2 * gamma + 1)
        ]
        ref_script = Script(us)
        want = oracle(draft_row, target_row, prefix, gamma, ref_script, stop)
        given = list(prefix)
        draft = Draft(draft_row, given)
        target = Target(target_row, given)
        script = Script(us)
        kw = {} if stop is None else {"stop_token": stop}
        out = sol.speculative_step(target, draft, given, gamma, script, **kw)
        label = f"trial {trial} (V {v}, gamma {gamma}, stop {stop}, u {us})"
        expect(type(out) is list, f"{label}: expected a list")
        exact_equal(out, want, f"{label}: tokens")
        expect(
            script.used == ref_script.used,
            f"{label}: rng.random() used {script.used} times, expected {ref_script.used}",
        )
        expect(len(target.calls) == 1, f"{label}: target_fn called {len(target.calls)} times")
        expect(len(draft.calls) == gamma, f"{label}: draft_fn called {len(draft.calls)} times")


# ---------------------------------------------------------------- exact enumeration


def _state(ctx):
    return ctx[-1] if ctx else "S"


def _on_grid(x, g):
    return (Fraction(x) * g).denominator == 1


def _grid_ok(t, d, g, draft_states):
    """Every threshold the step compares a draw with must lie on the grid 0, 1/g, 2/g, ...

    Target rows are drawn from in every state (the bonus); draft rows, and the ratios and
    residuals built from them, only in the states a draft context can end in.
    """
    for st, p in t.items():
        run = Fraction(0)
        for w in p:
            run += w
            assert _on_grid(run, g), (st, p)
    for st in draft_states:
        p, q = t[st], d[st]
        run = Fraction(0)
        for w in q:
            run += w
            assert _on_grid(run, g), (st, q)
        r = [max(a - b, Fraction(0)) for a, b in zip(p, q, strict=True)]
        for a, b in zip(p, q, strict=True):
            if b > 0 and a < b:
                assert _on_grid(a / b, g), (st, a, b)
        s = sum(r)
        if s > 0:
            run = Fraction(0)
            for w in r:
                run += w
                assert _on_grid(run / s, g), (st, r)


def _tail_prob(t, seq, m):
    """Probability that the target alone continues seq[:m] with seq[m:]."""
    pr = Fraction(1)
    for j in range(m, len(seq)):
        pr *= t[_state(seq[:j])][seq[j]]
    return pr


def _enumerate(sol, v, g, gamma, t, d):
    """Run the step on every combination of grid draws and compare with the target exactly.

    A draw is one of the midpoints (j + .5) / g. All probabilities are multiples of 1/g and every
    threshold (cumulative sums, p/q, normalised residual sums) is too, so a midpoint never sits on
    a threshold and each run lands on the right side of every comparison. Giving the step 2*gamma+1
    values (the most it can use) and weighting every combination equally therefore makes the
    counts exactly proportional to the true output probabilities.

    Check: continue each output with the target alone to gamma + 1 tokens. The total probability
    of every full sequence must be exactly the target's, for any draft.
    """
    # A draft context is empty, or (from gamma 2 on) ends in some token.
    _grid_ok(t, d, g, ["S"] + (list(range(v)) if gamma >= 2 else []))
    tarr = {k: np.array([float(x) for x in row]) for k, row in t.items()}
    darr = {k: np.array([float(x) for x in row]) for k, row in d.items()}

    def target_fn(ctxs):
        return np.array([tarr[_state(c)] for c in ctxs])

    def draft_fn(ctx):
        return darr[_state(ctx)].copy()

    grid = [(j + 0.5) / g for j in range(g)]
    counts = Counter()
    for combo in itertools.product(grid, repeat=2 * gamma + 1):
        out = sol.speculative_step(target_fn, draft_fn, [], gamma, Script(combo))
        expect(type(out) is list, f"expected a list, got {type(out).__name__}")
        counts[tuple(out)] += 1
    total = g ** (2 * gamma + 1)
    expect(
        all(1 <= len(o) <= gamma + 1 for o in counts), "an output has length 0 or above gamma + 1"
    )
    for seq in itertools.product(range(v), repeat=gamma + 1):
        want = _tail_prob(t, seq, 0)
        got = sum(
            Fraction(counts.get(seq[:m], 0), total) * _tail_prob(t, seq, m)
            for m in range(1, gamma + 2)
        )
        expect(
            got == want,
            f"sequence {seq}: probability {float(got)} after completing with the target, "
            f"expected {float(want)}",
        )


F = Fraction


@check(
    req="R9",
    proves="exact enumeration over draw grids reproduces the target joint, to the last Fraction",
)
def exact_enumeration(sol):
    # Rows are keyed by the last token ("S" is the empty context) and written in units of 1/g.
    # V 2, gamma 2, grid 4: the target forbids token 0 after token 1; the draft is far off.
    _enumerate(
        sol, 2, 4, 2,
        {"S": [F(1, 4), F(3, 4)], 0: [F(3, 4), F(1, 4)], 1: [F(0), F(1)]},
        {"S": [F(1, 2), F(1, 2)], 0: [F(1, 2), F(1, 2)], 1: [F(1, 4), F(3, 4)]},
    )  # fmt: skip
    # V 3, gamma 1, grid 8: a rejection at S leaves two tokens to choose from (1/2 and 1/2).
    _enumerate(
        sol, 3, 8, 1,
        {
            "S": [F(3, 8), F(2, 8), F(3, 8)],
            0: [F(4, 8), F(4, 8), F(0)],
            1: [F(2, 8), F(3, 8), F(3, 8)],
            2: [F(1, 8), F(1, 8), F(6, 8)],
        },
        {
            "S": [F(2, 8), F(4, 8), F(2, 8)],
            0: [F(2, 8), F(3, 8), F(3, 8)],
            1: [F(4, 8), F(2, 8), F(2, 8)],
            2: [F(2, 8), F(2, 8), F(4, 8)],
        },
    )  # fmt: skip
    # V 3, gamma 2, grid 4: zero probabilities in the target where the draft has mass.
    _enumerate(
        sol, 3, 4, 2,
        {
            "S": [F(2, 4), F(1, 4), F(1, 4)],
            0: [F(1, 4), F(2, 4), F(1, 4)],
            1: [F(0), F(1, 4), F(3, 4)],
            2: [F(2, 4), F(0), F(2, 4)],
        },
        {
            "S": [F(1, 4), F(2, 4), F(1, 4)],
            0: [F(2, 4), F(1, 4), F(1, 4)],
            1: [F(1, 4), F(1, 4), F(2, 4)],
            2: [F(1, 4), F(2, 4), F(1, 4)],
        },
    )  # fmt: skip
    # V 2, gamma 3, grid 2: the draft always proposes token 0 first.
    _enumerate(
        sol, 2, 2, 3,
        {"S": [F(1, 2), F(1, 2)], 0: [F(1), F(0)], 1: [F(1, 2), F(1, 2)]},
        {"S": [F(1), F(0)], 0: [F(1, 2), F(1, 2)], 1: [F(0), F(1)]},
    )  # fmt: skip


# ---------------------------------------------------------------- chi-square on a Markov target

# Target: next token depends on the last token only ("S" is the empty context). Token 1 can
# never follow token 1, while the draft gives that pair probability .4: q > 0 and p = 0.
T_ROWS = {"S": [0.5, 0.3, 0.2], 0: [0.2, 0.5, 0.3], 1: [0.65, 0.0, 0.35], 2: [0.3, 0.3, 0.4]}
D_ROWS = {"S": [0.2, 0.3, 0.5], 0: [0.4, 0.2, 0.4], 1: [0.3, 0.4, 0.3], 2: [0.2, 0.5, 0.3]}
T_ARR = {k: np.array(v) for k, v in T_ROWS.items()}
D_ARR = {k: np.array(v) for k, v in D_ROWS.items()}

# Statistic: Pearson chi-square of the counts of the first three tokens of a sequence generated
# with repeated steps of gamma = 2 (continue until three tokens exist, keep the first three).
# 3 tokens over 3 symbols is 27 cells; 5 are impossible under the target (token 1 after token 1),
# which leaves 22 cells and 21 degrees of freedom. Every cell has probability >= 0.012, so the
# smallest expected count at N = 10000 is 120, far above the usual 5.
#
# Size. alpha = 1e-6: the 1 - alpha quantile of chi-square with 21 degrees of freedom is 67.1465.
# A correct step fails with probability 1e-6 per run, so across the 20 seed offsets about 2e-5.
# Impossible cells must stay empty (checked separately and exactly).
#
# Power. A step whose joint is p' instead of p gives a noncentral chi-square statistic with
# noncentrality N * sum((p' - p)^2 / p). The sum was measured from 60000 sample runs of each
# deviating step (minus the df / N sampling bias), the power from 4e6 noncentral draws, none of
# which fell below the critical value:
#
#   deviation of the step                       sum per sample   lambda at N = 10000   power
#   correction drawn from p, not the residual        0.147             1470             > 0.999999
#   bonus drawn from the previous row p[gamma-1]     0.140             1400             > 0.999999
#   residual threshold u' not scaled by s            0.099              990             > 0.999999
#   correction reuses the acceptance draw u          0.017              168             > 0.999999
#   every draft token accepted (no verification)     0.953             9500             > 0.999999
#
# Each of these is also caught by the scripted checks. This test is the independent proof that
# the rules in the spec, taken together, give the target distribution.
CHI_CRIT = 67.1465
CHI_N = 10000


@check(
    req="R9",
    proves="the joint of three tokens of a Markov target passes a chi-square at alpha 1e-6",
)
def markov_joint_chi_square(sol):
    def target_fn(ctxs):
        return np.stack([T_ARR[_state(c)] for c in ctxs])

    def draft_fn(ctx):
        return D_ARR[_state(ctx)].copy()

    g = rng(2024)
    counts = Counter()
    for _ in range(CHI_N):
        seq = []
        while len(seq) < 3:
            out = sol.speculative_step(target_fn, draft_fn, list(seq), 2, g)
            expect(type(out) is list, f"expected a list, got {type(out).__name__}")
            seq += out
        counts[tuple(seq[:3])] += 1
    cells = {}
    for s in itertools.product(range(3), repeat=3):
        pr = T_ROWS["S"][s[0]] * T_ROWS[s[0]][s[1]] * T_ROWS[s[1]][s[2]]
        cells[s] = pr
    live = {s: pr for s, pr in cells.items() if pr > 0}
    expect(len(live) == 22, "the chi-square constants assume 22 possible cells")
    impossible = sum(c for s, c in counts.items() if cells.get(s, 0.0) == 0.0)
    expect(impossible == 0, f"{impossible} sequences have probability 0 under the target")
    chi = sum((counts.get(s, 0) - CHI_N * pr) ** 2 / (CHI_N * pr) for s, pr in live.items())
    expect(
        chi < CHI_CRIT,
        f"chi-square {chi:.1f} on 21 degrees of freedom exceeds {CHI_CRIT} (alpha 1e-6): "
        "the output is not distributed as the target",
    )
