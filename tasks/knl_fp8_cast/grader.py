"""Ground truth: exact Fractions over the 256 E4M3 values, float64 candidate distances for bfloat16.

Neither truth uses integer rounding tricks, so a solution built on them is checked, not echoed.
torch's float8_e4m3fn and bfloat16 casts are a second oracle, used only where conventions match
(in range values; NaN inputs are never compared with torch, whose NaN bits depend on the CPU path).
"""

import math
import time
from bisect import bisect_right
from fractions import Fraction

import numpy as np
import torch

from gauntlet import Check, checker, close, exact_equal, expect, is_array, median_time, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

# Magnitude of E4M3 code c for c in 0..0x7F. Code 0x7F is NaN in the format; its would-be value,
# 480, is kept in the table because it is the upper neighbour of 448 in every rounding decision.
MAGS = [
    Fraction(8 + (c & 7)) * Fraction(2) ** ((c >> 3) - 10) if c >> 3 else Fraction(c & 7, 512)
    for c in range(0x80)
]


def f32(bits):
    """float32 array from uint32 bit patterns."""
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def bits32(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def fp8_truth(v, saturate):
    """The E4M3 code for one float32 value: nearest, ties to even code, NaN code 0x7F unsigned."""
    v = float(v)
    if v != v:
        return 0x7F
    sign = 0x80 if np.signbit(v) else 0
    if v in (float("inf"), float("-inf")):
        over = True
    else:
        a = abs(Fraction(v))
        if a >= MAGS[0x7F]:
            over = True
        else:
            i = bisect_right(MAGS, a) - 1  # MAGS[i] <= a < MAGS[i + 1]
            lo, hi = a - MAGS[i], MAGS[i + 1] - a
            code = i if lo < hi or (lo == hi and i % 2 == 0) else i + 1
            over = code == 0x7F
    if over:
        return (0x7E | sign) if saturate else 0x7F
    return code | sign


def fp8_value(c):
    """float of code c (not NaN), exact."""
    return math.copysign(float(MAGS[c & 0x7F]), -1.0 if c & 0x80 else 1.0)


def bf16_truth(u):
    """bfloat16 bit patterns for uint32 float32 patterns, by nearest of two float64 candidates."""
    u = np.asarray(u, dtype=np.uint32)
    exp = (u >> 23) & 0xFF
    nan = (exp == 255) & ((u & 0x7FFFFF) != 0)
    up = (u >> 16).astype(np.int64)
    # lo: truncate toward zero. hi: the next bfloat16 away from zero (0x7F80 = inf, handled below).
    lo_bits, hi_bits = (up << 16).astype(np.uint32), ((up + 1) << 16).astype(np.uint32)
    x = u.view(np.float32).astype(np.float64)
    lo = lo_bits.view(np.float32).astype(np.float64)
    hi = hi_bits.view(np.float32).astype(np.float64)
    # The first value above the float32 maximum is 2^128: the overflow rule rounds against it.
    hi = np.where(np.isinf(hi), np.copysign(2.0**128, x), hi)
    with np.errstate(invalid="ignore"):
        d_lo, d_hi = np.abs(x - lo), np.abs(hi - x)
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (up & 1 == 1))
    out = np.where(pick_hi, up + 1, up)
    out = np.where(exp == 255, up, out)  # inf keeps its pattern; NaN is replaced next
    return np.where(nan, 0x7FC0, out).astype(np.uint16)


def edge_floats():
    """Midpoints and neighbours of every pair of adjacent finite E4M3 codes, both signs."""
    out = []
    for c in range(0x7E):
        mid = (MAGS[c] + MAGS[c + 1]) / 2
        m = np.float32(float(mid))
        assert Fraction(float(m)) == mid, "midpoints are exact in float32"
        out += [m, np.nextafter(m, np.float32(np.inf)), np.nextafter(m, np.float32(0))]
    exact = [np.float32(float(MAGS[c])) for c in range(0x7F)]
    out += exact + [np.nextafter(v, np.float32(np.inf)) for v in exact]
    out += [np.nextafter(v, np.float32(0)) for v in exact[1:]]
    arr = np.array(out, dtype=np.float32)
    return np.concatenate([arr, -arr])


def encode_all(sol, x, saturate=False):
    out = sol.float32_to_fp8_e4m3(x, saturate)
    return is_array(out, x.shape, np.uint8, "fp8 codes")


@check(req="R2", proves="ordinary values round correctly, and exact values survive", obvious=True)
def typical_values(sol):
    g = rng(1)
    x = (g.normal(size=2500) * g.choice([0.01, 1.0, 30.0], size=2500)).astype(np.float32)
    for sat in (False, True):
        want = np.array([fp8_truth(v, sat) for v in x], dtype=np.uint8)
        exact_equal(encode_all(sol, x, sat), want, f"saturate={sat}")
    # -0.0 (code 0x80) is left to signed_zero: the obvious check is the one people pass
    codes = np.array([c for c in range(256) if c & 0x7F != 0x7F and c != 0x80], dtype=np.uint8)
    vals = np.array([fp8_value(c) for c in codes], dtype=np.float32)
    exact_equal(encode_all(sol, vals), codes, "round trip of every finite code")
    # ordinary finite values for bfloat16 as well: NaN and extremes belong to the careful checks
    y = (g.normal(size=3000) * g.choice([1e-3, 1.0, 1e5], size=3000)).astype(np.float32)
    got = is_array(sol.float32_to_bfloat16_bits(y), (3000,), np.uint16, "bf16")
    exact_equal(got, bf16_truth(bits32(y)), "bf16 on ordinary values")


@check(req="R1", proves="all 256 FP8 codes and all 65536 bfloat16 patterns decode exactly")
def decode_exhaustive(sol):
    got = is_array(sol.fp8_e4m3_to_float32(np.arange(256, dtype=np.uint8)), (256,), np.float32)
    nan = np.isnan(got)
    expect(bool(nan[[0x7F, 0xFF]].all()) and int(nan.sum()) == 2, "only 0x7F and 0xFF are NaN")
    want = np.array([fp8_value(c) for c in range(256) if c & 0x7F != 0x7F], dtype=np.float32)
    exact_equal(got[~nan].view(np.uint32), want.view(np.uint32), "FP8 decode (bitwise)")
    expect(bool(np.signbit(got[0x80])) and got[0x80] == 0.0, "0x80 must decode to -0.0")
    grid = np.arange(256, dtype=np.uint8).reshape(16, 16)
    exact_equal(
        np.isnan(is_array(sol.fp8_e4m3_to_float32(grid), (16, 16), np.float32)),
        np.isnan(got).reshape(16, 16),
        "2-D decode",
    )

    b = np.arange(65536, dtype=np.uint32)
    ex, man = (b >> 7) & 0xFF, b & 0x7F
    # normal: (128 + man) * 2^(ex - 134); subnormal: man * 2^-133; ex = 255: inf or NaN
    mag = np.where(
        ex == 0, np.ldexp(man.astype(np.float64), -133), np.ldexp(128.0 + man, ex.astype(int) - 134)
    )
    want = np.where(b >> 15, -1.0, 1.0) * mag
    want = np.where(ex == 255, np.where(man == 0, want * np.inf, np.nan), want)
    got = is_array(sol.bfloat16_bits_to_float32(b.astype(np.uint16)), (65536,), np.float32)
    nan = np.isnan(want)
    expect(bool((np.isnan(got) == nan).all()), "bfloat16 NaN positions")
    exact_equal(
        got[~nan].view(np.uint32), want[~nan].astype(np.float32).view(np.uint32), "bf16 bitwise"
    )


@check(req="R2", proves="every tie and its two float32 neighbours round as exact arithmetic says")
def fp8_ties_and_neighbours(sol):
    # Hand values anchor the truth table itself: the arithmetic is in the comments.
    hand = {
        1.0625: 0x38,  # tie between 1.0 (0x38, even) and 1.125 (0x39): down
        1.1875: 0x3A,  # tie between 1.125 (0x39) and 1.25 (0x3A, even): up
        1.9375: 0x40,  # tie between 1.875 (0x3F) and 2.0 (0x40): mantissa carries into the exponent
        7.5
        * 2**-9: 0x08,  # tie between 7 * 2^-9 (0x07) and 2^-6 (0x08): subnormal carries to normal
        2**-10: 0x00,  # tie between 0 and 2^-9: down to zero
        1.5 * 2**-9: 0x02,  # tie between 2^-9 (0x01) and 2^-8 (0x02): up
        464.0: 0x7E,  # tie between 448 (0x7E, even) and the missing 480: stays 448
        240.0: 0x77,  # 1.875 * 2^7, exact
    }
    for v, c in hand.items():
        expect(fp8_truth(v, False) == c, f"grader truth wrong for {v}")
    x = np.array(list(hand), dtype=np.float32)
    exact_equal(encode_all(sol, x), np.array(list(hand.values()), dtype=np.uint8), "hand values")
    edges = edge_floats()
    for sat in (False, True):
        want = np.array([fp8_truth(v, sat) for v in edges], dtype=np.uint8)
        got = encode_all(sol, edges, sat)
        bad = np.flatnonzero(got != want)
        expect(
            bad.size == 0,
            f"{bad.size} of {edges.size} wrong, first: x={edges[bad[0]]!r} "
            f"got {int(got[bad[0]]):#04x} want {int(want[bad[0]]):#04x}"
            if bad.size
            else "",
        )


@check(req="R2", proves="random values and near-ties at every exponent, both signs, round exactly")
def fp8_random_with_near_ties(sol):
    g = rng(4)
    n = 4000
    expo = g.integers(-14, 10, size=n)  # covers float32 values from deep below 2^-10 to above 464
    low = g.choice([0, 0x80000, 0x7FFFF, 0x80001, 0xFFFFF, 1], size=n)
    low = np.where(g.random(n) < 0.4, g.integers(0, 1 << 20, size=n), low)
    mant = (g.integers(0, 8, size=n) << 20) | low
    bits = ((expo + 127) << 23 | mant | (g.integers(0, 2, size=n) << 31)).astype(np.uint32)
    x = f32(bits)
    want = np.array([fp8_truth(v, False) for v in x], dtype=np.uint8)
    got = encode_all(sol, x)
    bad = np.flatnonzero(got != want)
    expect(
        bad.size == 0,
        f"{bad.size} of {n} wrong, first x={x[bad[0]]!r} got {int(got[bad[0]]):#04x} "
        f"want {int(want[bad[0]]):#04x}"
        if bad.size
        else "",
    )


@check(req="R3", proves="overflow gives NaN or 448 by the flag, and the 464 tie stays finite")
def fp8_overflow_and_saturate(sol):
    top = np.float32(464.0)
    vals = [
        447.0,
        448.0,
        449.0,
        np.nextafter(top, np.float32(0)),
        top,
        np.nextafter(top, np.float32(1e9)),
    ]
    vals += [480.0, 1000.0, 65504.0, 3.4028235e38, np.inf]
    x = np.array(vals, dtype=np.float32)
    x = np.concatenate([x, -x])
    keep = x.copy()
    for sat in (False, True, np.True_, np.False_):
        s = bool(sat)
        want = np.array([fp8_truth(v, s) for v in x], dtype=np.uint8)
        exact_equal(encode_all(sol, x, sat), want, f"saturate={sat!r}")
    exact_equal(x, keep, "the input array was modified")
    expect(fp8_truth(464.0, False) == 0x7E and fp8_truth(-480.0, False) == 0x7F, "truth sanity")
    expect(fp8_truth(-480.0, True) == 0xFE and fp8_truth(-np.inf, True) == 0xFE, "truth sanity")
    for bad in (1, 0, None, "yes", 1.0):
        raises(TypeError, sol.float32_to_fp8_e4m3, x, bad)
    exact_equal(sol.float32_to_fp8_e4m3(x), encode_all(sol, x, False), "default saturate is False")


@check(req="R4", proves="every NaN, whatever its sign or payload, has one canonical code")
def nan_handling(sol):
    g = rng(6)
    payload = g.integers(1, 1 << 23, size=64).astype(np.uint32)
    bits = np.concatenate(
        [
            np.array(
                [
                    0x7FC00000,
                    0xFFC00000,
                    0x7F800001,
                    0xFF800001,
                    0x7FFFFFFF,
                    0xFFFFFFFF,
                    0x7FA00000,
                ],
                dtype=np.uint32,
            ),
            payload | np.uint32(0x7F800000),
            payload | np.uint32(0xFF800000),
        ]
    )
    x = np.concatenate([f32(bits), np.array([1.0, -2.5, np.inf], dtype=np.float32)])
    expect(bool(np.isnan(x[: len(bits)]).all()), "grader built a non-NaN")
    for sat in (False, True):
        got = encode_all(sol, x, sat)
        exact_equal(got[: len(bits)], np.full(len(bits), 0x7F, np.uint8), f"fp8 NaN saturate={sat}")
        exact_equal(got[len(bits) :][:2], np.array([0x38, 0xC2], np.uint8), "neighbours unharmed")
    got = is_array(sol.float32_to_bfloat16_bits(x), x.shape, np.uint16)
    exact_equal(got[: len(bits)], np.full(len(bits), 0x7FC0, np.uint16), "bf16 NaN")
    exact_equal(got[len(bits) :], np.array([0x3F80, 0xC020, 0x7F80], np.uint16), "bf16 neighbours")
    # an overflow NaN of either sign is the same unsigned code
    exact_equal(
        encode_all(sol, np.array([-1e4, 1e4, -np.inf, np.inf], np.float32)),
        np.full(4, 0x7F, np.uint8),
    )


@check(req="R4", proves="signed zeros and negative values that round to zero keep their sign")
def signed_zero(sol):
    tiny = [-1e-30, -(2.0**-11), -(2.0**-10), np.float32(-1.4e-45), -(2.0**-25)]
    x = np.array([0.0, -0.0, 1e-30, 2.0**-11, 2.0**-10, *tiny], dtype=np.float32)
    want = np.array([0, 0x80, 0, 0, 0, 0x80, 0x80, 0x80, 0x80, 0x80], dtype=np.uint8)
    exact_equal(encode_all(sol, x), want, "fp8 zeros")
    exact_equal(encode_all(sol, x, True), want, "fp8 zeros saturate")
    b = is_array(sol.float32_to_bfloat16_bits(x[:2]), (2,), np.uint16)
    exact_equal(b, np.array([0, 0x8000], np.uint16), "bf16 signed zero")
    # a negative float32 subnormal is below half a bfloat16 subnormal step... it rounds to -0.0
    sub = f32([0x80000001, 0x00000001])
    exact_equal(
        sol.float32_to_bfloat16_bits(sub), np.array([0x8000, 0], np.uint16), "bf16 subnormal"
    )
    dec = sol.fp8_e4m3_to_float32(np.array([0x80, 0x00], dtype=np.uint8))
    expect(bool(np.signbit(dec[0])) and not bool(np.signbit(dec[1])), "decoded zero signs")
    dec = sol.bfloat16_bits_to_float32(np.array([0x8000, 0], dtype=np.uint16))
    expect(bool(np.signbit(dec[0])) and not bool(np.signbit(dec[1])), "decoded bf16 zero signs")


@check(req="R5", proves="bfloat16 rounds ties to even and carries into the exponent and infinity")
def bf16_rounding(sol):
    hand = {
        0x3F808000: 0x3F80,  # 1 + 2^-8: tie between 0x3F80 (even) and 0x3F81: down
        0x3F818000: 0x3F82,  # tie between 0x3F81 (odd) and 0x3F82: up
        0x3F807FFF: 0x3F80,  # just below the tie
        0x3F808001: 0x3F81,  # just above the tie
        0x7F7FFFFF: 0x7F80,  # float32 max: nearer to 2^128 than to the bfloat16 max, so infinity
        0x7F7F8000: 0x7F80,  # tie between 0x7F7F (odd) and 0x7F80 (even): infinity
        0x7F7F7FFF: 0x7F7F,
        0xFF7F8000: 0xFF80,
        0x00008000: 0x0000,  # subnormal tie: down to zero (even)
        0x00018000: 0x0002,  # subnormal tie between 1 and 2: up
        0x007FFFFF: 0x0080,  # largest float32 subnormal carries into the smallest normal
        0x7F800000: 0x7F80,
        0xFF800000: 0xFF80,
    }
    bits = np.array(list(hand), dtype=np.uint32)
    exact_equal(
        sol.float32_to_bfloat16_bits(f32(bits)), np.array(list(hand.values()), np.uint16), "hand"
    )
    expect(bool((bf16_truth(bits) == np.array(list(hand.values()), np.uint16)).all()), "truth")
    top = np.arange(65536, dtype=np.uint32) << 16
    for low in (0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF):
        u = top | np.uint32(low)
        got = is_array(sol.float32_to_bfloat16_bits(f32(u)), (65536,), np.uint16, f"low={low:#06x}")
        bad = np.flatnonzero(got != bf16_truth(u))
        expect(
            bad.size == 0,
            f"low={low:#06x}: {bad.size} wrong, first bits={int(u[bad[0]]):#010x} "
            f"got {int(got[bad[0]]):#06x}"
            if bad.size
            else "",
        )


@check(req="R2", proves="FP8 encoding agrees with torch float8_e4m3fn on in-range values")
def torch_oracle_fp8(sol):
    if not hasattr(torch, "float8_e4m3fn"):
        return
    g = rng(8)
    n = 40000
    expo = g.integers(-16, 9, size=n)
    mant = g.integers(0, 1 << 23, size=n)
    mant = np.where(g.random(n) < 0.3, (mant >> 20 << 20) | 0x80000, mant)  # a third are ties
    bits = ((expo + 127) << 23 | mant | (g.integers(0, 2, size=n) << 31)).astype(np.uint32)
    x = f32(bits)
    x = x[np.abs(x) <= 464.0]  # beyond that torch versions disagree on saturate or NaN
    t = torch.from_numpy(x.copy()).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    for sat in (False, True):
        exact_equal(encode_all(sol, x, sat), t, f"vs torch, saturate={sat}")
    ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    got = sol.fp8_e4m3_to_float32(np.arange(256, dtype=np.uint8))
    keep = ~np.isnan(ref)
    exact_equal(got[keep].view(np.uint32), ref[keep].view(np.uint32), "decode vs torch")
    expect(bool(np.isnan(got[~keep]).all()), "NaN codes agree with torch")


@check(req="R5", proves="bfloat16 encoding and decoding agree with torch bfloat16 on all inputs")
def torch_oracle_bf16(sol):
    g = rng(9)
    bits = g.integers(0, 2**32, size=60000, dtype=np.uint64).astype(np.uint32)
    ties = (g.integers(0, 2**16, size=20000).astype(np.uint32) << 16) | np.uint32(0x8000)
    bits = np.concatenate([bits, ties, ties - np.uint32(1), ties + np.uint32(1)])
    x = f32(bits)
    t = torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    # Torch's NaN output depends on the CPU path: the scalar cast gives 0x7FC0, the AVX2 vector
    # cast gives 0xFFFF, AVX512-BF16 keeps sign and payload. R4 fixes our NaN code at 0x7FC0, so
    # NaN inputs are checked against the spec constant and only the other inputs against torch.
    got_bits = is_array(sol.float32_to_bfloat16_bits(x), x.shape, np.uint16, "bf16 oracle batch")
    nan = np.isnan(x)
    expect(int(nan.sum()) > 100, "grader batch lost its NaN patterns")
    exact_equal(got_bits[~nan], t[~nan], "vs torch")
    exact_equal(got_bits[nan], np.full(int(nan.sum()), 0x7FC0, np.uint16), "NaN code (R4)")
    back = torch.from_numpy(t.view(np.int16).copy()).view(torch.bfloat16).to(torch.float32).numpy()
    got = sol.bfloat16_bits_to_float32(t.copy())
    keep = ~np.isnan(back)
    exact_equal(got[keep].view(np.uint32), back[keep].view(np.uint32), "decode vs torch")


@check(req="R6", proves="any rank, any memory layout, new outputs, inputs untouched, typed errors")
def layouts_and_types(sol):
    g = rng(10)
    base = (g.normal(size=(6, 8, 5)) * 20).astype(np.float32)
    ro = base.copy()
    ro.setflags(write=False)
    ro_big = (base * 100).astype(np.float32)  # many values beyond 448, so saturate has work to do
    ro_big.setflags(write=False)
    views = {
        "0-d": np.array(3.3, dtype=np.float32),
        "empty": np.empty((0,), np.float32),
        "empty 2-d": np.empty((0, 3), np.float32),
        "3-d": base,
        "transposed": base.transpose(2, 0, 1),
        "strided": base[::2, ::-1, 1::2],
        "fortran": np.asfortranarray(base),
        "read-only": ro,
        "broadcast": np.broadcast_to(base[0, 0], (4, 5)),
        "read-only, overflowing": ro_big,
    }
    for name, x in views.items():
        before = x.copy()
        flat = np.ascontiguousarray(x).reshape(-1)  # truth is computed on a contiguous copy
        want8 = np.array([fp8_truth(v, False) for v in flat], dtype=np.uint8).reshape(x.shape)
        want16 = bf16_truth(bits32(flat)).reshape(x.shape)
        c8 = is_array(sol.float32_to_fp8_e4m3(x), x.shape, np.uint8, name)
        exact_equal(
            is_array(sol.float32_to_fp8_e4m3(x, True), x.shape, np.uint8, name),
            np.array([fp8_truth(v, True) for v in flat], dtype=np.uint8).reshape(x.shape),
            f"{name} fp8 saturate",
        )
        c16 = is_array(sol.float32_to_bfloat16_bits(x), x.shape, np.uint16, name)
        exact_equal(c8, want8, f"{name} fp8")
        exact_equal(c16, want16, f"{name} bf16")
        d8 = is_array(sol.fp8_e4m3_to_float32(c8), x.shape, np.float32, name)
        d16 = is_array(sol.bfloat16_bits_to_float32(c16), x.shape, np.float32, name)
        for a in (c8, c16, d8, d16):
            expect(not np.shares_memory(a, x), f"{name}: output shares memory with the input")
        exact_equal(x, before, f"{name}: input modified")
        # decoding a non-contiguous or read-only code array works as well
        for codes, dec in ((c8, sol.fp8_e4m3_to_float32), (c16, sol.bfloat16_bits_to_float32)):
            rev = codes[::-1] if codes.ndim else codes
            # the same function on a layout-free copy must give the same bits
            got = np.atleast_1d(is_array(dec(rev), rev.shape, np.float32, name))
            same = np.atleast_1d(dec(np.ascontiguousarray(rev)))
            exact_equal(got.view(np.uint32), same.view(np.uint32), f"{name} reversed decode")
    ro_codes = np.arange(256, dtype=np.uint8)
    ro_codes.setflags(write=False)
    is_array(sol.fp8_e4m3_to_float32(ro_codes), (256,), np.float32)
    for bad in (base.astype(np.float64), base.astype(np.int32), [1.0, 2.0], 1.5, np.float32(1.5)):
        raises(TypeError, sol.float32_to_fp8_e4m3, bad)
        raises(TypeError, sol.float32_to_bfloat16_bits, bad)
    for bad in (np.arange(4, dtype=np.int64), np.arange(4, dtype=np.uint16), [1, 2], 3):
        raises(TypeError, sol.fp8_e4m3_to_float32, bad)
    for bad in (
        np.arange(4, dtype=np.uint8),
        np.arange(4, dtype=np.int16),
        np.zeros(2, np.float32),
    ):
        raises(TypeError, sol.bfloat16_bits_to_float32, bad)


@check(
    req="R7",
    proves="three million elements go through each function in half a second",
    timeout_s=40.0,
)
def speed_floor(sol):
    N = 3 * 10**6
    g = rng(11)
    x = (g.normal(size=N) * 30).astype(np.float32)
    codes = g.integers(0, 256, size=N).astype(np.uint8)
    bits = g.integers(0, 2**16, size=N).astype(np.uint16)
    jobs = {
        "float32_to_fp8_e4m3": lambda: sol.float32_to_fp8_e4m3(x),
        "float32_to_fp8_e4m3(saturate)": lambda: sol.float32_to_fp8_e4m3(x, True),
        "fp8_e4m3_to_float32": lambda: sol.fp8_e4m3_to_float32(codes),
        "float32_to_bfloat16_bits": lambda: sol.float32_to_bfloat16_bits(x),
        "bfloat16_bits_to_float32": lambda: sol.bfloat16_bits_to_float32(bits),
    }
    for name, fn in jobs.items():
        # one untimed pass first: a per-element Python loop takes seconds, so stop it early
        t0 = time.perf_counter()
        fn()
        expect(time.perf_counter() - t0 <= 3.0, f"{name}: over 3 s for 3e6 elements, floor 0.5 s")
        t = median_time(fn, repeats=3, warmup=0)
        expect(t <= 0.5, f"{name}: {t:.3f} s for 3e6 elements, the floor is 0.5 s")
    close(sol.fp8_e4m3_to_float32(np.array([0x38], np.uint8)), np.array([1.0]), atol=0.0)
