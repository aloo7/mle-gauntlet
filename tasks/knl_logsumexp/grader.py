"""Ground truth: 60-digit decimal arithmetic, independent of NumPy and of the reference."""

from decimal import Decimal, getcontext

import numpy as np

from gauntlet import Check, checker, close, exact_equal, expect, is_array, median_time, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
getcontext().prec = 60
getcontext().Emin = -(10**9)
getcontext().Emax = 10**9


def dec_lse(v):
    """Exact log(sum(exp)) as a Decimal, or None for the empty sum."""
    v = [a if isinstance(a, Decimal) else Decimal(float(a)) for a in v if a != -np.inf]
    if not v:
        return None
    m = max(v)
    v.remove(m)  # keep the tail apart: 1 + exp(-700) is exactly 1 at 60 digits
    t = sum(((a - m).exp() if a - m > -(10**6) else Decimal(0) for a in v), Decimal(0))
    return m + (t - t * t / 2 if t < Decimal("1e-30") else (1 + t).ln())


def dec_log_softmax(v):
    """Exact log probabilities: log p = -logsumexp(v - a), subtracted before any rounding."""
    d = [None if a == -np.inf else Decimal(float(a)) for a in v]
    out = []
    for a in d:
        out.append(None if a is None else -dec_lse([b - a for b in d if b is not None]))
    return out


def floats(values):
    return np.array([-np.inf if v is None else float(v) for v in values])


def within_ulps(got, exact, name, extra=0.0):
    """Error against exact Decimals of at most 0.75 ulp of the result's own dtype, plus extra."""
    for g, r in zip(np.ravel(got), exact, strict=True):
        ulp = Decimal(float(np.spacing(np.abs(got.dtype.type(float(r))))))
        err = abs(Decimal(float(g)) - r) if np.isfinite(g) else Decimal("inf")
        bound = Decimal("0.75") * ulp + Decimal(extra)
        expect(err <= bound, f"{name}: got {g!r}, exact {r:.20e}, error {err / ulp:.2f} ulp")


def quiet(fn, *a, **k):
    """Call under errstate raise: any overflow, divide or invalid warning becomes an error."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


@check(req="R1", proves="ordinary values agree with decimal arithmetic", obvious=True)
def matches_decimal_on_ordinary_values(sol):
    x = rng(1).normal(0, 3, size=(6, 9))
    got = is_array(quiet(sol.logsumexp, x, axis=1), (6,), np.float64)
    close(got, np.array([float(dec_lse(r)) for r in x]), rtol=1e-12, atol=1e-15)
    got = is_array(quiet(sol.log_softmax, x), (6, 9), np.float64)
    close(got, np.stack([floats(dec_log_softmax(r)) for r in x]), rtol=1e-12, atol=1e-300)


@check(req="R2", proves="large positive and negative logits neither overflow nor underflow")
def survives_large_magnitudes(sol):
    for big in (1e3, -1e3, 1e5, 1e300, -1e300):
        x = np.array([big, big, big])
        close(quiet(sol.logsumexp, x, axis=0), np.array(big + np.log(3.0)), rtol=1e-12)
        close(quiet(sol.log_softmax, x), np.full(3, -np.log(3.0)), rtol=1e-12)
    x = np.array([-1e3, -1e3 - 1.0, -2e3])
    close(quiet(sol.logsumexp, x), np.array(float(dec_lse(x))), rtol=1e-12)


@check(req="R2", proves="gaps wider than the float range stay finite in log space")
def survives_huge_gaps(sol):
    x = np.array([1e300, 0.0, -1e300 / 2])
    close(quiet(sol.logsumexp, x), np.array(1e300), rtol=1e-12)
    got = is_array(quiet(sol.log_softmax, x), (3,), np.float64)
    close(got, np.array([0.0, -1e300, -1.5e300]), rtol=1e-12)


@check(req="R3", proves="axis tuples, negative axes, None and keepdims follow np.sum")
def axis_and_keepdims(sol):
    x = rng(2).normal(size=(3, 1, 4, 2))
    for axis in (0, 1, -1, (0, 2), (-1, 1), (1,), None):
        for keep in (False, True):
            want = np.sum(x, axis=axis, keepdims=keep)
            got = quiet(sol.logsumexp, x, axis=axis, keepdims=keep)
            is_array(got, np.shape(want), np.float64, f"axis={axis} keepdims={keep}")
            close(got, np.log(np.sum(np.exp(x), axis=axis, keepdims=keep)), rtol=1e-12, atol=1e-13)
    y = quiet(sol.log_softmax, x, axis=2)
    close(np.exp(y).sum(axis=2), np.ones((3, 1, 2)), rtol=1e-12)
    close(quiet(sol.log_softmax, x), quiet(sol.log_softmax, x, axis=3), name="default axis")


@check(req="R1", proves="a single entry has probability one, whatever its value")
def single_entry(sol):
    for v in (5.0, 0.0, -3.0):
        close(quiet(sol.log_softmax, np.array([v])), np.array([0.0]))
        close(quiet(sol.logsumexp, np.array([v])), np.array(v))
    close(quiet(sol.log_softmax, np.array([[2.0], [9.0]])), np.zeros((2, 1)))


@check(req="R3", proves="float32 stays float32 and is accurate where float32 exp underflows")
def float32_contract(sol):
    x = np.array([[0.0, -20.0, -100.0], [5.0, 4.0, 3.0]], dtype=np.float32)
    got = is_array(quiet(sol.logsumexp, x, axis=-1), (2,), np.float32)
    close(got, np.array([float(dec_lse(r)) for r in x]), rtol=1e-6, atol=1e-37)
    got = is_array(quiet(sol.log_softmax, x), (2, 3), np.float32)
    close(got, np.stack([floats(dec_log_softmax(r)) for r in x]), rtol=1e-6, atol=1e-37)
    y = rng(4).normal(0, 4, size=(8, 7)).astype(np.float32)
    got = is_array(quiet(sol.logsumexp, y, axis=1), (8,), np.float32)
    for k, r in enumerate(y):
        extra = 1e-26 * (1 + abs(float(max(r))))  # the R4 allowance, per slice
        within_ulps(got[k : k + 1], [dec_lse(r)], "float32 logsumexp", extra)
    within_ulps(
        quiet(sol.log_softmax, y), [e for r in y for e in dec_log_softmax(r)], "float32 log_softmax"
    )
    # R4 holds in float32 as well: a dominant entry leaves a tail of exp(-gap) that a float64
    # "textbook" shift (1 + tail, then log) rounds away. In float64 that costs 1e-16 absolute, which
    # is invisible next to a float32 ulp of an O(1) result but is 1e-3 relative here. Results stay
    # above the 1e-37 float32 floor up to gap 80 (exp(-80) = 1.8e-35).
    for gap in (10.0, 17.0, 30.0, 50.0, 80.0):
        z = np.array([0.0, -gap, -gap - 1.5, -gap], dtype=np.float32)
        got = is_array(quiet(sol.logsumexp, z), (), np.float32, f"float32 gap {gap}")
        within_ulps(got, [dec_lse(z)], f"float32 logsumexp gap {gap}", 1e-26)
        got = is_array(quiet(sol.log_softmax, z), (4,), np.float32, f"float32 gap {gap}")
        within_ulps(got, dec_log_softmax(z), f"float32 log_softmax gap {gap}")
    many = np.zeros(4096, dtype=np.float32) + np.float32(-30.0)
    many[0] = 0.0
    close(quiet(sol.logsumexp, many), np.array(float(dec_lse(many))), rtol=1e-6)


@check(req="R3", proves="the caller's array is not written to")
def input_not_modified(sol):
    x = rng(3).normal(size=(4, 5))
    x[0, 0] = -np.inf
    keep = x.copy()
    quiet(sol.logsumexp, x, axis=0)
    quiet(sol.log_softmax, x, axis=0)
    exact_equal(x, keep, "input")


@check(req="R4", proves="the log probability of a dominant class keeps its relative accuracy")
def dominant_entry_relative_accuracy(sol):
    for gap in (10.0, 20.0, 37.0, 40.0, 100.0, 700.0):
        x = np.array([0.0, -gap, -gap - 1.5, -gap])
        close(quiet(sol.log_softmax, x), floats(dec_log_softmax(x)), rtol=1e-10, name=f"gap {gap}")
        close(quiet(sol.logsumexp, x), np.array(float(dec_lse(x))), rtol=1e-10, name=f"gap {gap}")
        shifted = x + 64.0  # exactly representable shift
        close(quiet(sol.log_softmax, shifted), floats(dec_log_softmax(shifted)), rtol=1e-10)


@check(req="R4", proves="the dominant entry is found per slice, not once per array")
def dominant_entry_moves_between_slices(sol):
    x = np.full((4, 4), -45.0)
    x[np.arange(4), [2, 0, 3, 1]] = [0.0, 8.0, -3.0, 16.0]
    want = np.stack([floats(dec_log_softmax(r)) for r in x])
    close(quiet(sol.log_softmax, x, axis=1), want, rtol=1e-10)
    close(quiet(sol.log_softmax, x.T, axis=0), want.T, rtol=1e-10)


@check(req="R5", proves="ties at the maximum are all counted")
def ties_at_the_maximum(sol):
    x = np.array([7.0, 7.0, -50.0, 7.0])
    close(quiet(sol.logsumexp, x), np.array(float(dec_lse(x))), rtol=1e-12)
    close(quiet(sol.log_softmax, x), floats(dec_log_softmax(x)), rtol=1e-12)


@check(req="R5", proves="all -inf slices give -inf and no NaN")
def all_negative_infinity(sol):
    x = np.array([[-np.inf, -np.inf], [0.0, -np.inf]])
    close(quiet(sol.logsumexp, x, axis=1), np.array([-np.inf, 0.0]))
    close(quiet(sol.log_softmax, x), np.array([[-np.inf, -np.inf], [0.0, -np.inf]]))


@check(req="R5", proves="+inf entries share the mass equally and the rest get none")
def positive_infinity(sol):
    x = np.array([[np.inf, 1.0, np.inf, -np.inf], [np.inf, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    close(
        quiet(sol.logsumexp, x, axis=1), np.array([np.inf, np.inf, 1.0 + np.log(4.0)]), rtol=1e-12
    )
    h, n = -np.log(2.0), -np.inf
    want = np.array([[h, n, h, n], [0.0, n, n, n], [-np.log(4.0)] * 4])
    close(quiet(sol.log_softmax, x), want, rtol=1e-12)
    # On its own, so that no other slice can trigger the special case for it.
    close(quiet(sol.log_softmax, np.array([np.inf, 0.0])), np.array([0.0, n]))


@check(req="R6", proves="empty reductions return the empty-sum value instead of raising")
def empty_inputs(sol):
    got = is_array(quiet(sol.logsumexp, np.empty((3, 0)), axis=1), (3,), np.float64)
    close(got, np.full(3, -np.inf))
    is_array(quiet(sol.logsumexp, np.empty((3, 0)), axis=0), (0,), np.float64)
    is_array(quiet(sol.log_softmax, np.empty((3, 0))), (3, 0), np.float64)


@check(req="R4", proves="log_softmax is within 0.75 ulp over many scales and offsets")
def log_softmax_within_ulp(sol):
    g = rng(5)
    for scale, shift in (
        (0.01, 0.0),
        (1.0, 3.7),
        (8.0, -41.3),
        (8.0, 1e4),
        (60.0, 0.1),
        (0.3, 1e9),
    ):
        x = g.normal(0, scale, size=(5, 6)) + shift
        want = [e for r in x for e in dec_log_softmax(r)]
        within_ulps(is_array(quiet(sol.log_softmax, x), (5, 6), np.float64), want, f"scale {scale}")
    # 1 + tail just above 1.0: a pair for 1 + tail is accurate, but a log that starts from a rounded
    # 1 + tail cancels almost everything.
    for k in range(120):
        x = np.array([0.0, -36.5 - 0.004 * k])
        want = dec_log_softmax(x)
        within_ulps(quiet(sol.log_softmax, x), want, f"gap {-x[1]}")
    # A dominant class: the result is the tail itself, from 1e-9 down to 1e-270.
    for gap in (20.3, 33.1, 35.2, 35.9, 71.9, 75.1, 200.7, 620.2):
        x = 2.3 + np.array([0.0, -gap, -gap - 0.4, -2 * gap])
        want = dec_log_softmax(x)
        within_ulps(quiet(sol.log_softmax, x), want, f"gap {gap}")


@check(req="R4", proves="logsumexp is within 0.75 ulp over many scales, offsets and lengths")
def logsumexp_within_ulp(sol):
    g = rng(6)
    for scale, shift in (
        (0.01, 0.0),
        (1.0, 3.7),
        (8.0, -41.3),
        (8.0, 1e4),
        (60.0, 0.1),
        (0.3, 1e9),
    ):
        x = g.normal(0, scale, size=(8, 5)) + shift
        got = is_array(quiet(sol.logsumexp, x, axis=1), (8,), np.float64)
        for k, r in enumerate(x):
            within_ulps(got[k : k + 1], [dec_lse(r)], f"scale {scale}", 1e-26 * (1 + abs(max(r))))
    for n in (2, 3, 17, 1000):
        x = np.concatenate([[0.0], g.uniform(-30, -2, size=n - 1)])
        within_ulps(quiet(sol.logsumexp, x[None], axis=1), [dec_lse(x)], f"maximum 0, {n} entries")


@check(req="R4", proves="results that come from cancellation keep their digits")
def logsumexp_under_cancellation(sol):
    g = rng(7)
    for scale in (0.5, 3.0, 12.0):
        z = g.normal(0, scale, size=(6, 9))
        # Build the normalised log probabilities here, so a wrong log_softmax cannot hide.
        x = np.stack([floats(dec_log_softmax(r)) for r in z])
        got = is_array(quiet(sol.logsumexp, x, axis=1), (6,), np.float64)
        for k, r in enumerate(x):
            extra = 1e-26 * (1 + abs(max(r)))
            within_ulps(got[k : k + 1], [dec_lse(r)], f"normalised, scale {scale}", extra)
    half = np.full(2, np.log(0.5))
    within_ulps(quiet(sol.logsumexp, half[None], axis=1), [dec_lse(half)], "two halves", 1.6e-26)


@check(req="R7", proves="the accurate version is array code, not a loop with arbitrary precision")
def speed(sol):
    x = rng(8).normal(0, 5, size=(10, 4000))

    def naive():
        m = x.max(axis=1, keepdims=True)
        return m[:, 0] + np.log(np.exp(x - m).sum(axis=1))

    base = median_time(naive, repeats=9, warmup=2)
    for fn in (sol.logsumexp, sol.log_softmax):
        took = median_time(lambda fn=fn: quiet(fn, x, axis=1), repeats=3)
        expect(
            took <= 1000 * base, f"{fn.__name__} takes {took / base:.0f} times the naive version"
        )
