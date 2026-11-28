"""Alternate: scale |x| onto the integer grid of its binade and let np.rint round it.

For |x| in [2^e, 2^(e+1)) the E4M3 grid is the integers q * 2^(e-3), so
q = rint(|x| / 2^(e-3)) is the rounded significand. np.rint rounds half to even, and for normals
the parity of q is the parity of the code. The exponent is clamped at -6 so the subnormal range
uses the fixed grid 2^-9. Decoding uses ldexp. bfloat16 is rounded with the add-and-shift trick
in 64 bits.
"""

import numpy as np


def _need(x, dtype):
    if type(x) is not np.ndarray or x.dtype != dtype:
        raise TypeError(f"expected a numpy array of dtype {np.dtype(dtype)}")


def float32_to_fp8_e4m3(x, saturate=False):
    _need(x, np.float32)
    if not isinstance(saturate, (bool, np.bool_)):
        raise TypeError("saturate must be a bool")
    a = np.abs(x).astype(np.float64)
    finite = np.where(np.isfinite(a), a, 1e30)  # infinities overflow below; keep frexp tame
    _, ex = np.frexp(np.where(finite == 0, 1.0, finite))  # finite = m * 2^ex with m in [0.5, 1)
    e = np.where(finite == 0, -6, np.maximum(ex - 1, -6))
    q = np.rint(finite / np.ldexp(1.0, e - 3))  # integer in 0..16; 16 means a carry
    # normals: q in 8..16 lands on code (e + 6) * 8 + q; subnormals: q is the code itself
    code = np.where(e > -6, (e + 6) * 8 + q, q).astype(np.int64)
    over = (a > 464.0) | ~np.isfinite(a) | (code >= 0x7F)
    code = np.where(over, 0x7E if saturate else 0x7F, code)
    negative = np.signbit(x) & ~(over & (not saturate))
    out = np.where(np.isnan(x), 0x7F, code | np.where(negative, 0x80, 0))
    return np.asarray(out).astype(np.uint8)


def fp8_e4m3_to_float32(codes):
    _need(codes, np.uint8)
    c = codes.astype(np.int64)
    exp, man = (c >> 3) & 15, c & 7
    mag = np.where(exp == 0, man * 2.0**-9, np.ldexp(8.0 + man, exp - 10))
    value = np.where(c & 0x80, -mag, mag).astype(np.float32)
    return np.asarray(np.where((c & 0x7F) == 0x7F, np.nan, value)).astype(np.float32)


def float32_to_bfloat16_bits(x):
    _need(x, np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return np.asarray(np.where(np.isnan(x), 0x7FC0, r)).astype(np.uint16)


def bfloat16_bits_to_float32(bits):
    _need(bits, np.uint16)
    return np.asarray(bits.astype(np.uint32) << 16).view(np.float32)
