"""Ground truth: plain Python floats, one row at a time, written as loops with explicit sorts.

The reference is vectorised NumPy. Here every step is a list comprehension or a loop over
`sorted(range(v), key=(-p, index))`, so tie handling is spelled out instead of inherited from a
sort flag. Decisions (keep or drop) are made on float64 values exactly as the spec says, so the
only differences between the two are last-bit summation effects, far below the tolerance.
"""

import math

import numpy as np

from gauntlet import Check, checker, close, exact_equal, expect, is_array, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
INF = math.inf
NEG = -math.inf


def quiet(fn, *a, **k):
    """Call under errstate raise: overflow, divide and invalid become errors."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


def softmax(x):
    m = max(x)
    e = [0.0 if v == NEG else math.exp(v - m) for v in x]
    s = math.fsum(e)
    return [a / s for a in e]


def renorm(p):
    s = math.fsum(p)
    return [a / s for a in p]


def order_of(p):
    return sorted(range(len(p)), key=lambda i: (-p[i], i))


def oracle_row(x, temp=1.0, top_k=0, top_p=1.0, min_p=0.0, pen=1.0, prev=()):
    x = [float(a) for a in x]
    v = len(x)
    for t in set(prev):  # each distinct token once
        x[t] = x[t] / pen if x[t] > 0 else x[t] * pen
    if temp == 0:
        best = max(x)
        out = [0.0] * v
        out[x.index(best)] = 1.0  # list.index is the first, i.e. lowest, index
        return out
    p = softmax([a / temp for a in x])
    if 0 < top_k < v:
        keep = set(order_of(p)[:top_k])
        p = renorm([a if i in keep else 0.0 for i, a in enumerate(p)])
    if top_p < 1:
        keep, run = set(), 0.0
        for i in order_of(p):
            if run < top_p:
                keep.add(i)
            run += p[i]
        p = renorm([a if i in keep else 0.0 for i, a in enumerate(p)])
    if min_p > 0:
        thr = min_p * max(p)
        p = renorm([a if a >= thr else 0.0 for a in p])
    return p


def oracle(logits, temp=1.0, top_k=0, top_p=1.0, min_p=0.0, pen=1.0, prev=None):
    prev = prev if prev is not None else [()] * len(logits)
    return np.array(
        [oracle_row(r, temp, top_k, top_p, min_p, pen, prev[i]) for i, r in enumerate(logits)]
    )


def run(sol, logits, temp=1.0, top_k=0, top_p=1.0, min_p=0.0, pen=1.0, prev=None, name="probs"):
    """Call the solution and compare with the oracle. Returns the solution's array."""
    keep = np.array(logits, dtype=np.float64, copy=True)
    kw = {
        "temperature": temp,
        "top_k": top_k,
        "top_p": top_p,
        "min_p": min_p,
        "repetition_penalty": pen,
        "prev_tokens": prev,
    }
    got = quiet(sol.filtered_probs, np.asarray(logits, dtype=np.float64), **kw)
    got = is_array(got, keep.shape, np.float64, name)
    close(
        got, oracle(keep, temp, top_k, top_p, min_p, pen, prev), rtol=1e-12, atol=1e-15, name=name
    )
    return got


def logits_of(probs):
    """Logits whose softmax is `probs` (zeros become -inf)."""
    return np.array([[math.log(p) if p > 0 else NEG for p in row] for row in probs])


@check(req="R1", proves="the plain temperature softmax is right", obvious=True)
def plain_softmax(sol):
    g = rng(1)
    for t in (1.0, 0.7, 2.5):
        run(sol, g.normal(0, 3, (5, 9)), temp=t)


@check(req="R1", proves="-inf logits and spreads of 1e6 give exact zeros, no NaN and no overflow")
def extreme_logits(sol):
    x = np.array(
        [
            [1e6, 1e6 - 1.0, -1e6, NEG, 0.0],
            [NEG, NEG, NEG, 5.0, NEG],
            [-1e6, -1e6, -1e6, -1e6, -1e6],
            [NEG, 3.0, NEG, 3.0, NEG],
            [1e6, -1e6, 1e6, 1e6, 1e6],
        ]
    )
    for t in (1.0, 1e-3, 1e3):
        got = run(sol, x, temp=t)
        expect(bool((got[x == NEG] == 0.0).all()), "a -inf logit must have probability exactly 0")
    run(sol, x, temp=0.5, top_k=2, top_p=0.9, min_p=0.1)


@check(req="R2", proves="temperature 0 is a one-hot at the lowest index of the maximum")
def temperature_zero(sol):
    x = np.array(
        [
            [1.0, 5.0, 5.0, 2.0, 5.0],
            [NEG, 2.0, NEG, 2.0, 1.0],
            [-3.0, -3.0, -3.0, -3.0, -3.0],
            [0.0, 1e6, -1e6, 1e6, NEG],
        ]
    )
    got = run(sol, x, temp=0.0)
    exact_equal(got.argmax(axis=1), np.array([1, 1, 0, 1]), "argmax")
    # filters do not apply, and the penalty still does: it lowers token 1 below token 3
    got = run(sol, x[:1], temp=0.0, top_k=1, top_p=0.1, min_p=1.0, pen=1.0)
    prev = [[1, 1, 2]]
    got = run(sol, np.array([[1.0, 5.0, 5.0, 4.0, 4.0]]), temp=0.0, pen=2.0, prev=prev)
    exact_equal(got, np.array([[0.0, 0.0, 0.0, 1.0, 0.0]]), "one-hot after penalty")


@check(req="R3", proves="top-k keeps exactly k tokens even when several tie at the boundary")
def top_k_ties(sol):
    flat = np.zeros((2, 8))  # all tied: the first k indices survive
    flat[1, :] = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for k in (1, 2, 3, 5):
        got = run(sol, flat, top_k=k)
        expect(bool(((got > 0).sum(axis=1) == k).all()), f"exactly {k} survivors")
    x = np.array([[0.5, 2.0, 2.0, 2.0, 1.0, 2.0], [3.0, 3.0, 1.0, 3.0, 3.0, 3.0]])
    run(sol, x, top_k=2)
    run(sol, x, top_k=3)
    for k in (0, -4, 6, 10):  # disabled
        got = run(sol, x, top_k=k)
        expect(bool((got > 0).all()), f"top_k={k} keeps everything")


@check(req="R4", proves="top-p keeps the crossing token and treats ties by lower index")
def top_p_crossing_token(sol):
    p = [
        [0.5, 0.3, 0.2, 0.0],
        [0.1, 0.4, 0.25, 0.25],
        [0.25, 0.25, 0.25, 0.25],
        [0.6, 0.4, 0.0, 0.0],
    ]
    x = logits_of(p)
    for top_p in (0.41, 0.5000001, 0.75, 0.8000001, 0.95, 0.999):
        run(sol, x, top_p=top_p)
    # hand values for row 0, top_p 0.75: before-sums 0, 0.5, 0.8, so the 0.3 token is the crossing
    # token (kept) and the 0.2 token is dropped. Result [0.5, 0.3, 0] / 0.8.
    got = run(sol, x[:1], top_p=0.75)
    close(got, np.array([[0.625, 0.375, 0.0, 0.0]]), rtol=1e-12, atol=1e-15)
    # all four tied: before-sums 0, .25, .5, .75; top_p 0.6 keeps indices 0, 1, 2 and drops 3
    got = run(sol, x[2:3], top_p=0.6)
    close(got, np.array([[1 / 3, 1 / 3, 1 / 3, 0.0]]), rtol=1e-12, atol=1e-15)
    close(run(sol, x, top_p=1.0), np.array(oracle(x)), rtol=1e-12, atol=1e-15, name="top_p = 1")
    expect(bool((run(sol, x[:1], top_p=1.0)[0, :3] > 0).all()), "top_p = 1 disables the step")


@check(req="R4", proves="top_p = 1 keeps tokens too small to move the running sum")
def top_p_one_is_off(sol):
    # p = (1, e^-50, e^-60) up to 2e-22: the running sum before token 1 already rounds to 1.0, so
    # "keep while the sum before is < 1" would zero the tail that a disabled step must keep.
    got = run(sol, np.array([[0.0, -50.0, -60.0]]), top_p=1.0)
    want = np.exp(np.array([[0.0, -50.0, -60.0]]))
    close(got, want, rtol=1e-12, atol=0.0, name="tail with top_p = 1")


@check(req="R4", proves="top-p many-way ties are ordered by index on larger vocabularies")
def top_p_tie_order(sol):
    g = rng(5)
    x = g.integers(0, 3, (4, 40)).astype(np.float64)  # only three distinct values: heavy ties
    for top_p in (0.3, 0.55, 0.8):
        run(sol, x, top_p=top_p)
        run(sol, x, top_p=top_p, top_k=17)


@check(req="R4", proves="top-p uses the row renormalised after top-k, not the original mass")
def top_p_after_top_k(sol):
    # original probabilities 0.4, 0.3, 0.2, 0.1. After top-k 3 the row is 4/9, 3/9, 2/9.
    # top_p 0.75: on the unnormalised mass the before-sums are 0, .4, .7, so three tokens survive;
    # on the renormalised row they are 0, .444, .778, so the third token is dropped.
    x = logits_of([[0.4, 0.3, 0.2, 0.1]])
    got = run(sol, x, top_k=3, top_p=0.75)
    expect(int((got > 0).sum()) == 2, "two tokens survive on the renormalised row")
    close(got, np.array([[4 / 7, 3 / 7, 0.0, 0.0]]), rtol=1e-12, atol=1e-15)
    g = rng(6)
    run(sol, g.normal(0, 2, (6, 15)), top_k=7, top_p=0.6)


@check(
    req="R5",
    proves="min-p compares against the maximum with >=, and min_p = 1 keeps all tied maxima",
)
def min_p_threshold(sol):
    x = logits_of([[0.5, 0.25, 0.125, 0.125], [0.3, 0.3, 0.2, 0.2]])
    # 0.5 would be a knife edge: 0.25 against 0.5 * 0.5, decided by the last bit of exp(log(0.5)).
    for mp in (0.1, 0.2, 0.26, 0.49, 0.51, 0.9):
        run(sol, x, min_p=mp)
    got = run(sol, x, min_p=1.0)
    close(got, np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0, 0]]), rtol=1e-12, atol=1e-15)
    g = rng(7)
    run(sol, g.normal(0, 2, (6, 15)), min_p=0.15, top_p=0.9, top_k=9)
    # the maximum is the one after top-p: top-p removes nothing here, min-p still keeps 0.5 only
    run(sol, x[:1], top_p=0.9, min_p=0.9)


@check(
    req="R6",
    proves="penalty: sign rule, once per distinct token, before temperature, input untouched",
)
def repetition_penalty(sol):
    x = np.array([[2.0, -2.0, 0.0, 1.0, -1.0, NEG], [4.0, 3.0, -3.0, 0.5, 0.0, 1.0]])
    prev = [[0, 1, 5], [2, 2, 2, 2, 0]]
    keep = x.copy()
    for pen in (1.3, 4.0, 0.5):
        for t in (1.0, 0.6):
            run(sol, x, temp=t, pen=pen, prev=prev)
    exact_equal(x, keep, "caller logits")
    # hand check, penalty 2, temperature 1, row 0 of a three-token case: logits [2, -2, 0], previous
    # tokens 0, 0, 1 become [1, -4, 0] (one division, one multiplication, zero unchanged)
    got = run(sol, np.array([[2.0, -2.0, 0.0]]), pen=2.0, prev=[[0, 0, 1]])
    e = np.exp(np.array([1.0, -4.0, 0.0]))
    close(got, (e / e.sum())[None, :], rtol=1e-12, atol=1e-15)
    lst = [[0, 1]]
    run(sol, x[:1], pen=2.0, prev=lst)
    expect(lst == [[0, 1]], "prev_tokens untouched")
    # a penalty below one lifts the previous tokens
    lifted = run(sol, x[1:], pen=0.5, prev=[[2]])
    plain = run(sol, x[1:], pen=1.0, prev=[[2]])
    expect(bool(lifted[0, 2] > plain[0, 2]), "pen < 1 must raise the previous token")


@check(req="R1", proves="every stage together, random logits, many settings, against the oracle")
def full_pipeline_random(sol):
    g = rng(9)
    for i in range(12):
        b, v = int(g.integers(1, 5)), int(g.integers(2, 30))
        x = g.normal(0, 2.5, (b, v))
        x[g.random((b, v)) < 0.15] = NEG
        x[np.arange(b), g.integers(0, v, b)] = g.normal(0, 2)  # a finite entry in every row
        if i % 3 == 0:  # injected exact ties
            x[:, : v // 2] = np.round(x[:, : v // 2])
        prev = [[int(t) for t in g.integers(0, v, int(g.integers(0, 6)))] for _ in range(b)]
        run(
            sol,
            x,
            temp=float(g.choice([0.0, 0.3, 1.0, 1.7])),
            top_k=int(g.choice([0, 1, 3, v, v + 2])),
            top_p=float(g.choice([1.0, 0.95, 0.6, 0.2])),
            min_p=float(g.choice([0.0, 0.05, 0.3])),
            pen=float(g.choice([1.0, 1.2, 0.8])),
            prev=prev,
            name=f"case {i}",
        )


@check(req="R7", proves="bad arguments raise ValueError, and every row sums to one")
def validation(sol):
    x = np.array([[0.0, 1.0, 2.0], [1.0, NEG, 0.0]])
    f = sol.filtered_probs
    raises(ValueError, f, x[0])  # 1-D
    raises(ValueError, f, x, temperature=-0.5)
    raises(ValueError, f, x, top_p=0.0)
    raises(ValueError, f, x, top_p=1.5)
    raises(ValueError, f, x, min_p=-0.1)
    raises(ValueError, f, x, min_p=1.1)
    raises(ValueError, f, x, repetition_penalty=0.0)
    raises(ValueError, f, x, repetition_penalty=-2.0)
    raises(ValueError, f, x, prev_tokens=[[0]])  # one list for two rows
    raises(ValueError, f, x, prev_tokens=[[0], [3]])
    raises(ValueError, f, x, prev_tokens=[[-1], []])
    raises(ValueError, f, x, prev_tokens=[[-1, 2], []])  # a valid id does not excuse a bad one
    raises(ValueError, f, np.array([[1.0, 2.0], [NEG, NEG]]))
    raises(ValueError, f, np.array([[NEG]]))  # a vocabulary of one token is legal only if finite
    exact_equal(run(sol, np.array([[3.0], [-7.0]]), top_k=1, top_p=0.5, min_p=1.0), np.ones((2, 1)))
    raises(ValueError, f, np.array([[NEG, NEG]]), temperature=0.0)
    g = rng(10)
    got = run(sol, g.normal(0, 3, (7, 20)), top_k=5, top_p=0.8, min_p=0.1)
    close(got.sum(axis=1), np.ones(7), rtol=0, atol=1e-12, name="row sums")
    r = sol.sample
    p = np.array([[0.5, 0.5], [1.0, 0.0]])
    raises(ValueError, r, p, np.array([0.1]))
    raises(ValueError, r, p, np.array([[0.1], [0.2]]))
    raises(ValueError, r, p, np.array([0.1, 1.0]))
    raises(ValueError, r, p, np.array([-0.1, 0.5]))
    raises(ValueError, r, np.array([[0.0, 0.0], [0.5, 0.5]]), np.array([0.1, 0.2]))


def oracle_sample(row, u):
    acc, last = 0.0, None
    for i, a in enumerate(row):
        acc += a  # same left to right float64 sum as the spec's cumulative sum
        if a > 0:
            last = i
        if acc > u:
            return i
    return last


def draw(sol, probs, u):
    p = np.array(probs, dtype=np.float64)
    got = is_array(quiet(sol.sample, p, np.array(u, dtype=np.float64)), (len(p),), np.int64)
    want = [oracle_sample(r, x) for r, x in zip(p.tolist(), u, strict=True)]
    exact_equal(got.tolist(), want, "token ids")
    return got


@check(
    req="R8",
    proves="inverse CDF with strict boundaries: u at a cumulative value picks the next token",
)
def sample_boundaries(sol):
    p = [[0.5, 0.25, 0.25]] * 6
    got = draw(
        sol, p, [0.0, 0.49999999999999994, 0.5, 0.74999999999999989, 0.75, 0.99999999999999989]
    )
    exact_equal(got.tolist(), [0, 0, 1, 1, 2, 2], "hand values")
    g = rng(11)
    q = g.dirichlet(np.ones(12), 30)
    draw(sol, q, g.random(30))


@check(
    req="R8",
    proves="a zero-probability token is never drawn, at u = 0 or at the top of the cdf",
)
def sample_never_zero(sol):
    p = [
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 1.0, 0.0, 0.0],
        [0.25, 0.0, 0.75, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.1, 0.2, 0.3, 0.4, 0.0, 0.0],
    ]
    for u in (0.0, 1e-300, 0.5, 0.999999, 1 - 2.0**-53):
        got = draw(sol, [r[:4] for r in p[:4]], [u] * 4)
        for row, t in zip(p[:4], got, strict=True):
            expect(row[int(t)] > 0, f"returned a zero-probability token at u={u}")
    exact_equal(draw(sol, [p[0]], [0.0]).tolist(), [2], "u = 0 skips the leading zeros")
    # rows that sum to slightly less than 1 in float: u above the rounded total must not run off
    # the end, and the last token after the total is zero probability here
    short = [0.1] * 9 + [0.0]
    top = 1 - 2.0**-53
    expect(sum(short) < top, "test row must sum below the largest u")
    exact_equal(draw(sol, [short, short], [top, 0.95]).tolist(), [8, 8], "top of the cdf")
    exact_equal(draw(sol, [p[4]], [top]).tolist(), [3], "trailing zeros after the top")
    g = rng(12)
    sparse = g.dirichlet(np.ones(40) * 0.2, 200)
    sparse[sparse < 0.01] = 0.0
    sparse /= sparse.sum(axis=1, keepdims=True)
    got = draw(sol, sparse, g.random(200))
    expect(bool((sparse[np.arange(200), got] > 0).all()), "a zero-probability token was drawn")
