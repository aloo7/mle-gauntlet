"""Alternate: a table of rounding boundaries and np.searchsorted instead of bit surgery.

Encoding finds the interval of |x| among the midpoints between neighbouring E4M3 values, and settles
the ties by hand. bfloat16 compares the dropped half instead of adding and shifting.
"""

import numpy as np


def _need(x, dtype):
    if type(x) is not np.ndarray or x.dtype != dtype:
        raise TypeError(f"expected a numpy array of dtype {np.dtype(dtype)}")


# Values of the codes 0..0x7F as float64. Code 0x7F is NaN in the format, but 480 is its natural
# value, and it is what makes 464 a midpoint: the tie 448 / 480 is decided by evenness.
_MAG = np.array(
    [c / 512.0 if c < 8 else (8 + (c & 7)) * 2.0 ** ((c >> 3) - 10) for c in range(0x80)]
)
_MID = (_MAG[:-1] + _MAG[1:]) / 2  # _MID[i] separates code i from code i + 1
_DECODE = np.concatenate([_MAG, -_MAG]).astype(np.float32)
_DECODE[0x7F] = _DECODE[0xFF] = np.nan


def fp8_e4m3_to_float32(codes):
    _need(codes, np.uint8)
    return np.asarray(np.take(_DECODE, codes.astype(np.intp)))  # 0-d input must give a 0-d array


def float32_to_fp8_e4m3(x, saturate=False):
    _need(x, np.float32)
    if not isinstance(saturate, (bool, np.bool_)):
        raise TypeError("saturate must be a bool")
    a = np.abs(x).astype(np.float64)
    nan = np.isnan(x)
    a = np.where(nan, 0.0, a)
    # number of midpoints strictly below a: the lower neighbour's code
    idx = np.searchsorted(_MID, a, side="left")
    tie = (idx < len(_MID)) & (a == _MID[np.minimum(idx, len(_MID) - 1)])
    idx = idx + (tie & (idx % 2 == 1))  # a tie between an odd code and the next even one goes up
    over = idx >= 0x7F
    idx = np.where(over, 0x7E if saturate else 0x7F, idx)
    negative = np.signbit(x) & ~(over & (not saturate))
    out = idx | np.where(negative, 0x80, 0)
    return np.where(nan, 0x7F, out).astype(np.uint8)


def float32_to_bfloat16_bits(x):
    _need(x, np.float32)
    u = x.view(np.uint32)
    head = (u >> 16).astype(np.uint32)
    low = u & 0xFFFF
    up = (low > 0x8000) | ((low == 0x8000) & ((head & 1) == 1))
    out = head + up  # a carry out of the mantissa bumps the exponent, up to infinity
    nan = np.isnan(x)
    return np.where(nan, 0x7FC0, out).astype(np.uint16)


def bfloat16_bits_to_float32(bits):
    _need(bits, np.uint16)
    return np.asarray(np.left_shift(bits.astype(np.uint32), 16)).view(np.float32)
