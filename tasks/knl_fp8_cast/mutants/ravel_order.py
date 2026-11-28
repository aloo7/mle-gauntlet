# MUTANT: Flattens with order K (memory order) and reshapes to the logical shape.
# WHY: On the C-contiguous arrays everybody tests with, memory order and logical order are the same.
"""Reference: integer arithmetic on the float32 bit pattern. No float rounding is ever involved."""

import numpy as np


def _build_decode_table():
    """Exact value of every E4M3 code, from the format definition."""
    codes = np.arange(256, dtype=np.int64)
    sign = np.where(codes >> 7, -1.0, 1.0)
    exp, man = (codes >> 3) & 15, codes & 7
    # normal: (8 + man) * 2^(exp - 10); subnormal: man * 2^-9 = man * 2^(1 - 10)
    mag = np.ldexp((man + 8 * (exp > 0)).astype(np.float64), np.maximum(exp, 1) - 10)
    table = (sign * mag).astype(np.float32)
    table[(exp == 15) & (man == 7)] = np.nan
    return table


_TABLE = _build_decode_table()


def _need(x, dtype, what):
    if type(x) is not np.ndarray or x.dtype != dtype:
        raise TypeError(f"{what} must be a numpy array of dtype {np.dtype(dtype)}")


def fp8_e4m3_to_float32(codes):
    _need(codes, np.uint8, "codes")
    # fancy indexing: new array, any layout, any shape; asarray keeps a 0-d result an array
    return np.asarray(_TABLE[codes])


def float32_to_fp8_e4m3(x, saturate=False):
    _need(x, np.float32, "x")
    if type(saturate) not in (bool, np.bool_):
        raise TypeError("saturate must be a bool")
    u = x.view(np.uint32).astype(np.int64)  # view keeps the layout, astype makes the copy
    neg = (u >> 31) == 1
    mag = u & 0x7FFFFFFF
    is_nan = mag > 0x7F800000

    # Significand m (24 bits with the implicit one, none for float32 subnormals) and the unbiased
    # exponent e, so that |x| = m * 2^(e - 23).
    biased = mag >> 23
    m = np.where(biased > 0, (mag & 0x7FFFFF) | 0x800000, mag & 0x7FFFFF)
    e = np.where(biased > 0, biased - 127, -126)

    # E4M3 keeps 3 fraction bits for e >= -6 (drop 20 bits of m). Below that the grid is the fixed
    # subnormal spacing 2^-9, so one more bit is dropped for every step down.
    shift = np.minimum(20 + np.maximum(-6 - e, 0), 40)
    q = m >> shift
    rem = m & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) == 1)))  # round to nearest, ties to even

    # q counts steps within the binade (8..16 for normals; a carry to 16 lands on the next
    # exponent's mantissa 0 by plain addition). Subnormals: the code is q itself.
    code = q + 8 * np.maximum(e + 6, 0)
    over = (
        code >= 0x7F
    )  # 0x7F is the NaN code: the rounding went past 448. Infinities land here too.
    overflow_nan = over & (not saturate)  # the NaN code is canonical: it never carries a sign
    code = np.where(over, 0x7E if saturate else 0x7F, code)
    code = code | np.where(neg & ~overflow_nan, 0x80, 0)
    return np.asarray(np.where(is_nan, 0x7F, code)).astype(np.uint8)


def float32_to_bfloat16_bits(x):
    _need(x, np.float32, "x")
    u = x.view(np.uint32).astype(np.uint64)  # 64 bits: the rounding add cannot wrap
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    # Add 0x7FFF, plus one more when the kept part is odd: that rounds ties to even and carries
    # into the exponent (up to infinity) by itself.
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return np.asarray(np.where(is_nan, 0x7FC0, r)).astype(np.uint16)


def bfloat16_bits_to_float32(bits):
    _need(bits, np.uint16, "bits")
    return np.asarray(bits.astype(np.uint32) << 16).view(np.float32)


_encode8, _encode16 = float32_to_fp8_e4m3, float32_to_bfloat16_bits


def float32_to_fp8_e4m3(x, saturate=False):
    _need(x, np.float32, "x")
    return _encode8(x.ravel(order="K"), saturate).reshape(x.shape)


def float32_to_bfloat16_bits(x):
    _need(x, np.float32, "x")
    return _encode16(x.ravel(order="K")).reshape(x.shape)
