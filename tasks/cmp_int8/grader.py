"""Ground truth: Fractions and Python integers. Independent of the reference."""

import math
from fractions import Fraction

import numpy as np

from gauntlet import Check, checker, close, exact_equal, expect, is_array, is_number, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
I32_MIN, I32_MAX = -(2**31), 2**31 - 1


def quiet(fn, *a, **k):
    """Any floating point warning (invalid cast, divide, overflow) becomes an error."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


# ----------------------------------------------------------------------------- ground truth


def gt_weight(w, axis):
    """Per-channel codes and scales. Python's round() on a Fraction is round half to even."""
    ax = axis % w.ndim
    moved = np.moveaxis(np.asarray(w, dtype=np.float64), ax, 0)
    codes, scales = [], []
    for ch in moved:
        vals = [Fraction(float(v)) for v in ch.ravel()]
        amax = max(abs(v) for v in vals)
        s = float(amax) / 127.0 if amax > 0 else 1.0
        scales.append(s)
        q = [max(-127, min(127, round(v / Fraction(s)))) for v in vals]
        codes.append(np.array(q, dtype=np.int8).reshape(ch.shape))
    return np.moveaxis(np.stack(codes), 0, ax), np.array(scales, dtype=np.float64)


def gt_act(x, s):
    vals = np.asarray(x, dtype=np.float64).ravel()
    q = [max(-127, min(127, round(Fraction(float(v)) / Fraction(s)))) for v in vals]
    return np.array(q, dtype=np.int8).reshape(np.shape(x))


def gt_fpm(m):
    """(mult, shift) from the definition in the spec, with exact rational rounding."""
    mant, e = math.frexp(m)
    mult = round(Fraction(mant) * 2**31)  # half to even
    if mult == 2**31:
        mult, e = mult // 2, e + 1
    return mult, 31 - e


def gt_requant(acc, mult, shift):
    v = acc * mult
    r = (abs(v) + (1 << (shift - 1))) >> shift  # half away from zero on the magnitude
    return max(-127, min(127, -r if v < 0 else r))


def gt_qlinear(xq, sx, wq, sw, bias, sy):
    """Python-int evaluation of the integer pipeline. The dot product uses int64, which is exact."""
    n, m = xq.shape[0], wq.shape[0]
    out = np.zeros((n, m), dtype=np.int8)
    for j in range(m):
        unit = sx * float(sw[j])  # the accumulator unit, float64
        mult, shift = gt_fpm(unit / sy)
        bq = 0
        if bias is not None:
            bq = max(I32_MIN, min(I32_MAX, round(Fraction(float(bias[j])) / Fraction(unit))))
        for i in range(n):
            dot = int(xq[i].astype(np.int64) @ wq[j].astype(np.int64))
            acc = max(I32_MIN, min(I32_MAX, dot + bq))
            out[i, j] = gt_requant(acc, mult, shift)
    return out


def codes(gen, shape, lim=127):
    return gen.integers(-lim, lim + 1, size=shape).astype(np.int8)


# ----------------------------------------------------------------------------- R1 weights


@check(req="R1", proves="ordinary weights match exact rational rounding", obvious=True)
def weights_match_exact_rationals(sol):
    w = rng(1).normal(0, 0.5, size=(6, 10))
    got_codes, got_scales = quiet(sol.quantize_weight, w, 0)
    is_array(got_codes, (6, 10), np.int8, "codes")
    is_array(got_scales, (6,), np.float64, "scales")
    want_codes, want_scales = gt_weight(w, 0)
    exact_equal(got_codes, want_codes)
    exact_equal(got_scales, want_scales)
    assert int(got_codes.min()) >= -127


@check(req="R1", proves="exact halves round to even, for both signs and at the extremes")
def weight_ties_round_half_even(sol):
    # Channel 0 has amax = 127, so scale = 1 and every half-integer is an exact tie.
    c0 = [127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5, 126.5, -126.5, 125.5]
    # Channel 1 has amax = 15.875 = 127 / 8, so scale = 0.125 and odd multiples of 1/16 are ties.
    c1 = [15.875, -15.875, 0.0625, 0.1875, 0.3125, -0.0625, -0.1875, -0.3125, 0.4375, 15.8125]
    c1 += [-15.8125, 15.6875]
    w = np.array([c0, c1])
    for arr, ax in ((w, 0), (w.T.copy(), 1), (w.astype(np.float32), 0)):
        got, scales = quiet(sol.quantize_weight, arr, ax)
        want, want_scales = gt_weight(arr, ax)
        exact_equal(scales, want_scales)
        exact_equal(got, want, f"axis {ax} dtype {arr.dtype}")
    got, _ = quiet(sol.quantize_weight, w, 0)
    assert got[0, 2] == 0
    assert got[0, 3] == 2
    assert got[0, 4] == 2
    assert got[0, 9] == 126


@check(req="R1", proves="every axis of an n-d array, negative axes, float32 and float64")
def weight_axes_and_dtypes(sol):
    base = rng(2).normal(0, 1.0, size=(3, 4, 2, 5))
    for dtype in (np.float64, np.float32):
        w = base.astype(dtype)
        for axis in (0, 1, 2, 3, -1, -2, -3, -4):
            got, scales = quiet(sol.quantize_weight, w, axis)
            want, want_scales = gt_weight(w, axis)
            is_array(got, w.shape, np.int8, f"codes axis {axis}")
            is_array(scales, (w.shape[axis],), np.float64, f"scales axis {axis}")
            exact_equal(got, want, f"{dtype.__name__} axis {axis}")
            exact_equal(scales, want_scales, f"{dtype.__name__} scales axis {axis}")
    # Channels of very different magnitude: a per-tensor scale would zero the small ones.
    w = rng(3).normal(size=(4, 7)) * np.array([[1e-3], [1.0], [50.0], [1e4]])
    got, _ = quiet(sol.quantize_weight, w, 0)
    exact_equal(got, gt_weight(w, 0)[0])
    assert (np.abs(got).max(axis=1) == 127).all()


@check(
    req="R2", proves="zero channels get scale 1, tiny channels keep their own scale, no warnings"
)
def zero_and_tiny_channels(sol):
    w = rng(4).normal(size=(5, 6))
    w[1] = 0.0
    w[3] = -0.0
    w[4] *= 1e-12  # tiny but not zero
    w[2] *= 1e-300
    for arr, ax in ((w, 0), (w.T.copy(), 1)):
        got, scales = quiet(sol.quantize_weight, arr, ax)
        want, want_scales = gt_weight(arr, ax)
        exact_equal(scales, want_scales)
        exact_equal(got, want)
    got, scales = quiet(sol.quantize_weight, w, 0)
    assert scales[1] == 1.0
    assert scales[3] == 1.0
    assert not got[1].any()
    assert not got[3].any()
    assert np.abs(got[4]).max() == 127
    assert np.abs(got[2]).max() == 127
    got, scales = quiet(sol.quantize_weight, np.zeros((3, 4), dtype=np.float32), 1)
    exact_equal(scales, np.ones(4))
    exact_equal(got, np.zeros((3, 4), dtype=np.int8))


# ----------------------------------------------------------------------------- R3 activations


@check(req="R3", proves="a given scale saturates at +-127 and rounds half to even")
def activation_codes_and_saturation(sol):
    x = np.array([0.5, 1.5, 2.5, -0.5, -2.5, 126.5, 127.0, 127.5, -127.5, -128.0, 300.0, -1e6])
    x = np.concatenate([x, [0.0, -0.0, 3.4999999]])
    for arr in (x, x.astype(np.float32), x.reshape(1, 3, 1, 5)):
        got, s = quiet(sol.quantize_activation, arr, 1.0)
        is_array(got, arr.shape, np.int8, "codes")
        assert is_number(s, "scale") == 1.0
        assert type(s) is float
        exact_equal(got, gt_act(arr, 1.0))
    assert got.min() == -127
    assert got.max() == 127
    y = np.array([0.125, 0.375, -0.375, 1.0, -40.0, 31.75, 31.875, 32.0])
    got, s = quiet(sol.quantize_activation, y, 0.25)
    assert type(s) is float
    assert s == 0.25
    exact_equal(got, gt_act(y, 0.25))


@check(req="R3", proves="dynamic scale is amax/127 (1.0 for zeros), and bad scales raise")
def activation_dynamic_scale(sol):
    x = rng(5).normal(0, 2.0, size=(4, 9))
    for arr in (x, x.astype(np.float32), -np.abs(x)):
        got, s = quiet(sol.quantize_activation, arr)
        want_s = float(np.abs(arr.astype(np.float64)).max()) / 127.0
        assert type(s) is float
        assert s == want_s, f"scale {s!r} != {want_s!r}"
        exact_equal(got, gt_act(arr, want_s))
        assert np.abs(got).max() == 127
    for zeros in (np.zeros((3, 3)), np.zeros(0), np.zeros((2, 0))):
        got, s = quiet(sol.quantize_activation, zeros)
        is_array(got, zeros.shape, np.int8)
        assert type(s) is float
        assert s == 1.0
    for bad in (0.0, -0.5, float("nan"), float("inf")):
        raises(ValueError, sol.quantize_activation, x, bad)


# ----------------------------------------------------------------------------- R4 multiplier


@check(req="R4", proves="multiplier decomposition: frexp, round half even, renormalise on carry")
def multiplier_decomposition(sol):
    cases = [0.5, 1.0, 0.75, 1 / 3, 100.0, 2.0**-24, 2.0**-10, 3.3e-4, 1 - 2.0**-40]
    cases += [0.5 + 2.0**-32]  # mant * 2**31 = 2**30 + 0.5: a tie, goes to the even 2**30
    cases += [0.5 + 3 * 2.0**-32]  # 2**30 + 1.5: goes to the even 2**30 + 2
    cases += [2.0**-24 * (1 + 2.0**-52), 127.99999999999999, 1 - 2.0**-53]
    gen = rng(6)
    cases += list(np.exp(gen.uniform(math.log(2.0**-24), math.log(127.9), size=60)))
    for m in cases:
        got = quiet(sol.fixed_point_multiplier, float(m))
        want = gt_fpm(float(m))
        exact_equal(got, want, f"m={m!r}")
        assert 2**30 <= want[0] < 2**31
    assert gt_fpm(1 - 2.0**-40) == (2**30, 30)
    assert gt_fpm(0.5 + 2.0**-32) == (2**30, 31)
    for bad in (
        2.0**-25,
        2.0**-24 * (1 - 2.0**-53),
        128.0,
        1e9,
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    ):
        raises(ValueError, sol.fixed_point_multiplier, bad)


# ----------------------------------------------------------------------------- R5 accumulator


@check(req="R5", proves="the int32 dot product is exact for 65536 terms of +-127")
def accumulator_is_exact(sol):
    k = 65536
    gen = rng(7)
    xq = np.full((2, k), 127, dtype=np.int8)
    xq[1, ::2] = -127  # a second row that mixes signs
    wq = np.stack([np.full(k, 127), np.full(k, -127), gen.integers(100, 128, k)]).astype(np.int8)
    # dot = 16129 * 65536 = 1.057e9 for the first pair. M = 2**-23 keeps the output in range.
    sx, sw, sy = 1.0, np.array([1.0, 1.0, 1.0]), 2.0**23
    got = quiet(sol.qlinear_forward, xq, sx, wq, sw, None, sy)
    exact_equal(got, gt_qlinear(xq, sx, wq, sw, None, sy))
    assert got[0, 0] == 126
    assert got[0, 1] == -126
    # A dot product just above 2**24 that float32 cannot hold, cancelled by a bias so that the exact
    # accumulator is a small odd number: at m = 0.5 it sits on a tie, and any rounding is visible.
    for total in (2**24 + 1, 2**25 + 1, 5 * 2**24 + 3):
        n, rest = divmod(total, 127 * 127)
        q, t = divmod(rest, 127)  # total = n * 127 * 127 + q * 127 + t, with q and t at most 126
        row = np.array([127] * n + [127, t], dtype=np.int8)
        col = np.array([127] * n + [q, 1], dtype=np.int8)
        assert int(row.astype(np.int64) @ col.astype(np.int64)) == total
        bias = np.array([-float(total - 1)])
        args = (row[None, :], 1.0, col[None, :], np.array([1.0]), bias, 2.0)
        got = quiet(sol.qlinear_forward, *args)
        exact_equal(got, np.array([[1]], dtype=np.int8), f"total {total}")
    # Small-code operands where int8 and int16 accumulators already wrap.
    xs, ws = codes(gen, (5, 300), 127), codes(gen, (4, 300), 127)
    sw2 = np.array([0.5, 0.25, 0.125, 0.0625])
    got = quiet(sol.qlinear_forward, xs, 1.0, ws, sw2, None, 2.0**10)
    exact_equal(got, gt_qlinear(xs, 1.0, ws, sw2, None, 2.0**10))


@check(req="R5", proves="bias is rounded half to even into accumulator units and clipped to int32")
def bias_is_quantised_to_int32(sol):
    gen = rng(8)
    xq, wq = codes(gen, (6, 5), 9), codes(gen, (4, 5), 9)
    sx, sw, sy = 0.5, np.array([0.25, 0.125, 0.0625, 0.5]), 0.25
    unit = sx * sw  # 0.125, 0.0625, 0.03125, 0.25: powers of two, so quotients are exact
    # Exact ties in accumulator units (+-0.5, +-1.5, +-2.5), plus whole units and zero.
    steps = np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 7.5, 0.0, 3.0, -3.0])
    for step in steps:
        bias = step * unit
        got = quiet(sol.qlinear_forward, xq, sx, wq, sw, bias, sy)
        exact_equal(got, gt_qlinear(xq, sx, wq, sw, bias, sy), f"bias step {step}")
    # Fractional bias that is not a tie, and no bias at all.
    bias = gen.normal(0, 1.0, size=4)
    exact_equal(
        quiet(sol.qlinear_forward, xq, sx, wq, sw, bias, sy), gt_qlinear(xq, sx, wq, sw, bias, sy)
    )
    exact_equal(
        quiet(sol.qlinear_forward, xq, sx, wq, sw, None, sy), gt_qlinear(xq, sx, wq, sw, None, sy)
    )
    # Out-of-range bias must clip to the int32 limits instead of failing or wrapping.
    sw1, one = np.array([1.0, 1.0]), np.zeros((1, 2), dtype=np.int8)
    wz = np.zeros((2, 2), dtype=np.int8)
    for b in (1e12, -1e12, 2.0**31, 2.0**31 - 1.0, -(2.0**31), 4e9):
        bias = np.array([b, -b])
        got = quiet(sol.qlinear_forward, one, 1.0, wz, sw1, bias, 2.0**24)
        exact_equal(got, gt_qlinear(one, 1.0, wz, sw1, bias, 2.0**24), f"bias {b}")


# ----------------------------------------------------------------------------- R6 requantisation


@check(req="R6", proves="exact ties after the multiplier round away from zero, not even and not up")
def requant_ties_round_away(sol):
    gen = rng(9)
    for _ in range(100):  # redraw until odd accumulators of both signs exist for m = 0.5
        xq, wq = codes(gen, (12, 4), 6), codes(gen, (5, 4), 6)
        first = xq.astype(np.int64) @ wq[0].astype(np.int64)
        if ((first % 2 == 1) & (first < 0)).any() and ((first % 2 == 1) & (first > 0)).any():
            break
    else:
        raise RuntimeError("grader could not draw tie accumulators of both signs")
    # m_j are exact powers of two (0.5, 0.25, 0.125, 2**-4, 1.0), so mult is 2**30 and v / 2**shift
    # is a half-integer whenever acc is odd (m = 0.5), 2 mod 4 (m = 0.25), and so on.
    sw = np.array([0.5, 0.25, 0.125, 2.0**-4, 1.0])
    got = quiet(sol.qlinear_forward, xq, 1.0, wq, sw, None, 1.0)
    want = gt_qlinear(xq, 1.0, wq, sw, None, 1.0)
    exact_equal(got, want)
    # Hand values: acc = +-1, +-3, +-5 at m = 0.5 give +-1, +-2, +-3.
    one = np.array([[1], [-1], [3], [-3], [5], [-5], [0]], dtype=np.int8)
    hand = quiet(
        sol.qlinear_forward, one, 0.5, np.array([[1]], dtype=np.int8), np.array([1.0]), None, 1.0
    )
    exact_equal(hand, np.array([[1], [-1], [2], [-2], [3], [-3], [0]], dtype=np.int8))


def needles(m, limit=3):
    """Accumulators where rounding with the real multiplier m differs from the fixed-point result.

    The fixed-point multiplier is only accurate to about 2**-32, so near a half-integer there are
    integers on which the two disagree. Found with exact rational arithmetic, at grading time.
    """
    mult, shift = gt_fpm(m)
    real, fixed = Fraction(m), Fraction(mult, 2**shift)
    found = []
    for k in range(1, 127):
        edge = Fraction(2 * k - 1, 2)
        for acc in (math.ceil(edge / real), math.ceil(edge / fixed)):
            if acc > I32_MAX:
                continue
            exact = math.floor(acc * real + Fraction(1, 2))
            if exact != gt_requant(acc, mult, shift) and min(
                abs(acc * real - edge), abs(acc * fixed - edge)
            ) > Fraction(1, 10**9):
                found.append(acc)
    return found[:limit]


@check(req="R6", proves="requantisation is the fixed-point recipe, not float multiplication")
def requant_is_fixed_point_not_float(sol):
    cases = []
    for i in range(80):
        # Multipliers near 1e-7 to 1e-6 keep acc near 1e8 for outputs in range, where the 2**-32
        # error of the 31-bit multiplier moves the rounding edge by a fraction of an integer.
        m0 = 1.1e-7 * 1.037**i
        m = 1.0 / (1.0 / m0)  # exactly what x_scale = w_scale = 1 and y_scale = 1 / m0 give
        cases += [(m, acc, 1.0 / m0) for acc in needles(m, 2)]
        if len(cases) >= 12:
            break
    assert len(cases) >= 8, f"only {len(cases)} needle cases found"
    zero = np.zeros((1, 1), dtype=np.int8)
    for m, acc, sy in cases:
        for a in (acc, -acc):
            # One accumulator value carried by the bias: x = 0, w = 0, unit = 1, so bq = a.
            got = quiet(
                sol.qlinear_forward, zero, 1.0, zero, np.array([1.0]), np.array([float(a)]), sy
            )
            want = gt_requant(a, *gt_fpm(m))
            assert int(got[0, 0]) == want, f"m={m} acc={a}: got {int(got[0, 0])}, want {want}"


# (acc, mult, shift): v = acc * mult is a few units below the half-integer edge
# (2k - 1) * 2**(shift - 1), with k between 33 and 127, so the exact integer recipe rounds down to
# k - 1. v needs 55 to 62 bits, and float64 rounds it up onto the edge, where the float result is k.
# Found offline by scanning mult over [2**30, 2**31) for acc = ceil((edge - w) / mult) with
# acc * mult <= edge - 1, where w is half the float64 spacing at the edge. The check below
# re-verifies every entry at grading time, so a wrong constant cannot go unnoticed.
FLOAT_NEEDLES = [
    (2095963859, 1087242703, 54),
    (1649031596, 1086960769, 54),
    (1042066575, 1097736299, 54),
    (516850404, 1102263534, 52),
    (369987753, 1089420294, 52),
    (129212601, 1102263534, 50),
]


def float_requant(acc, mult, shift):
    """What an engineer gets by running the recipe in float64 with the QUANTISED multiplier."""
    v = acc * (mult * 2.0**-shift)
    return max(-127, min(127, int(math.copysign(math.floor(abs(v) + 0.5), v))))


@check(
    req="R6", proves="the quantised multiplier applied in float64 differs from the integer recipe"
)
def requant_float64_with_quantised_multiplier(sol):
    zero = np.zeros((1, 1), dtype=np.int8)
    for acc, mult, shift in FLOAT_NEEDLES:
        m = mult * 2.0**-shift  # exact in float64, and its (mult, shift) is the pair itself
        want = gt_requant(acc, mult, shift)
        if gt_fpm(m) != (mult, shift) or float_requant(acc, mult, shift) == want:
            raise RuntimeError(
                f"grader: needle {(acc, mult, shift)} no longer separates the models"
            )
        for a in (acc, -acc):
            # x = 0 and w = 0, so the accumulator is the bias in units of x_scale * w_scale = m.
            bias = np.array([a * m])
            assert round(Fraction(float(bias[0])) / Fraction(m)) == a, (
                "grader: bias is off by units"
            )
            got = quiet(sol.qlinear_forward, zero, 1.0, zero, np.array([m]), bias, 1.0)
            is_array(got, (1, 1), np.int8)
            want_a = gt_requant(a, mult, shift)
            expect(
                int(got[0, 0]) == want_a,
                f"acc={a} mult={mult} shift={shift}: got {int(got[0, 0])}, want {want_a}",
            )


# ----------------------------------------------------------------------------- R7 saturation


@check(req="R7", proves="outputs and the int32 accumulator saturate symmetrically, nothing wraps")
def output_saturates_symmetrically(sol):
    gen = rng(10)
    xq, wq = codes(gen, (8, 6), 127), codes(gen, (5, 6), 127)
    sw = np.array([1.0, 0.5, 2.0, 0.25, 1.5])
    # M is 0.025 to 0.1: acc * M is far outside the int8 range for many entries.
    got = quiet(sol.qlinear_forward, xq, 1.0, wq, sw, None, 20.0)
    want = gt_qlinear(xq, 1.0, wq, sw, None, 20.0)
    exact_equal(got, want)
    assert (want == 127).any()
    assert (want == -127).any()
    assert not (want == -128).any()
    # Larger scale gap: everything is saturated.
    xs = np.full((1, 4), 127, dtype=np.int8)
    ws = np.array([[127, 127, 127, 127], [-127, -127, -127, -127]], dtype=np.int8)
    got = quiet(sol.qlinear_forward, xs, 1.0, ws, np.array([1.0, 1.0]), None, 100.0)
    exact_equal(got, np.array([[127, -127]], dtype=np.int8))
    # dot + bias leaves int32: it saturates, it does not wrap to the other sign.
    k = 65536
    xb = np.full((1, k), 127, dtype=np.int8)
    wb = np.stack([np.full(k, 127), np.full(k, -127)]).astype(np.int8)
    for b in (2.0**31 - 1, 2.0**30, 1e10):
        bias = np.array([b, -b])
        got = quiet(sol.qlinear_forward, xb, 1.0, wb, np.array([1.0, 1.0]), bias, 2.0**22)
        exact_equal(got, gt_qlinear(xb, 1.0, wb, np.array([1.0, 1.0]), bias, 2.0**22), f"bias {b}")
        assert got[0, 0] == 127
        assert got[0, 1] == -127
    # The bias saturates to int32 BEFORE the dot product is added: opposite signs tell the order.
    # 2**31 - 1 - 1.057e9 is in range and gives 65 at m = 2**-24; an unclipped bias gives 127.
    for b in (1e10, 2.0**32 + 2.0**31):
        bias = np.array([-b, b])
        got = quiet(sol.qlinear_forward, xb, 1.0, wb, np.array([1.0, 1.0]), bias, 2.0**24)
        exact_equal(got, np.array([[-65, 65]], dtype=np.int8), f"opposite bias {b}")
    # The smallest and the largest legal multipliers.
    for sy in (2.0**24, 1.0 / 127.99999999999999):
        sw1 = np.array([1.0])
        x1, w1 = codes(gen, (6, 3), 127), codes(gen, (1, 3), 127)
        exact_equal(
            quiet(sol.qlinear_forward, x1, 1.0, w1, sw1, None, sy),
            gt_qlinear(x1, 1.0, w1, sw1, None, sy),
        )
    assert gt_fpm(1.0 / (1.0 / 127.99999999999999))[1] == 23


# ----------------------------------------------------------------------------- R8 validation


@check(req="R8", proves="wrong dtypes, shapes and scales are rejected with the specified errors")
def bad_inputs_raise(sol):
    xq = np.ones((2, 3), dtype=np.int8)
    wq = np.ones((4, 3), dtype=np.int8)
    sw = np.ones(4)
    call = sol.qlinear_forward
    ok = quiet(call, xq, 1.0, wq, sw, None, 1.0)
    is_array(ok, (2, 4), np.int8)
    raises(TypeError, call, xq.astype(np.int32), 1.0, wq, sw, None, 1.0)
    raises(TypeError, call, xq, 1.0, wq.astype(np.float32), sw, None, 1.0)
    raises(TypeError, call, xq.astype(np.uint8), 1.0, wq, sw, None, 1.0)
    raises(ValueError, call, xq[0], 1.0, wq, sw, None, 1.0)
    raises(ValueError, call, xq, 1.0, wq[:, :2], sw, None, 1.0)
    raises(ValueError, call, xq, 1.0, wq, sw[:3], None, 1.0)
    raises(ValueError, call, xq, 1.0, wq, sw, np.zeros(3), 1.0)
    raises(ValueError, call, xq, 1.0, wq, sw[:1], None, 1.0)  # would broadcast silently
    raises(ValueError, call, xq, 1.0, wq, sw, np.zeros(1), 1.0)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        raises(ValueError, call, xq, bad, wq, sw, None, 1.0)
        raises(ValueError, call, xq, 1.0, wq, sw, None, bad)
        raises(ValueError, call, xq, 1.0, wq, np.array([1.0, 1.0, bad, 1.0]), None, 1.0)
    raises(ValueError, call, xq, 1.0, wq, sw, None, 2.0**25)  # m = 2**-25
    raises(ValueError, call, xq, 1.0, wq, sw, None, 2.0**-7)  # m = 128
    raises(ValueError, call, xq, 1.0, wq, np.array([1.0, 1.0, 1.0, 1e-9]), None, 1.0)
    # Inputs are left alone.
    gen = rng(11)
    x2, w2 = codes(gen, (3, 5)), codes(gen, (4, 5))
    sw2, b2 = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.5, -0.5, 0.25, 0.0])
    keep = [a.copy() for a in (x2, w2, sw2, b2)]
    quiet(call, x2, 0.01, w2, sw2, b2, 0.05)
    for before, after, name in zip(
        keep, (x2, w2, sw2, b2), ("xq", "wq", "w_scales", "bias"), strict=True
    ):
        exact_equal(after, before, name)
    wf = gen.normal(size=(3, 4))
    xf = gen.normal(size=(2, 4))
    wk, xk = wf.copy(), xf.copy()
    quiet(sol.quantize_weight, wf, 1)
    quiet(sol.quantize_activation, xf)
    exact_equal(wf, wk, "w")
    exact_equal(xf, xk, "x")
    empty = quiet(call, np.zeros((0, 3), dtype=np.int8), 1.0, wq, sw, None, 1.0)
    is_array(empty, (0, 4), np.int8)


# ----------------------------------------------------------------------------- R9 scales


@check(
    req="R9",
    proves="dequantised output tracks the float layer within the stated bound",
    obvious=True,
)
def dequantised_output_tracks_float(sol):
    gen = rng(12)
    w = gen.normal(0, 0.4, size=(12, 64))
    x = gen.normal(0, 1.5, size=(16, 64))
    bias = gen.normal(0, 0.5, size=12)
    wq, sw = quiet(sol.quantize_weight, w, 0)
    xq, sx = quiet(sol.quantize_activation, x)
    ref = (xq * sx) @ (wq * sw[:, None]).T + bias
    sy = float(np.abs(ref).max()) / 120.0  # leaves headroom, nothing saturates
    got = quiet(sol.qlinear_forward, xq, sx, wq, sw, bias, sy)
    is_array(got, (16, 12), np.int8)
    bound = 0.5 * sy + 0.5 * sx * sw[None, :] + 1e-6 * sy
    err = np.abs(got.astype(np.float64) * sy - ref)
    assert (err <= bound).all(), f"worst excess {float((err - bound).max()):.3e}"
    close(got.astype(np.float64) * sy, ref, atol=float(bound.max()) * 1.01)
    exact_equal(got, gt_qlinear(xq, sx, wq, sw, bias, sy))
