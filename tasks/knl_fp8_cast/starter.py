"""Starter: floating point arithmetic per element. It looks right on typical data and is wrong in several
places (NaN handling, subnormals, overflow, ties, bfloat16 rounding, speed)."""

import math

import numpy as np


def _encode_one(v, saturate):
    v = float(v)
    if math.isnan(v):
        return 0xFF if math.copysign(1.0, v) < 0 else 0x7F
    sign = 0x80 if v < 0 else 0
    a = abs(v)
    if a >= 448.0:
        return sign | 0x7E  # clips instead of producing NaN, ignores `saturate`
    if a < 2.0**-6:
        return sign  # subnormals flushed to zero
    e = math.floor(math.log2(a))
    mant = round(a / 2.0**e * 8) - 8  # Python's round: ties to even on the mantissa
    if mant == 8:
        e, mant = e + 1, 0
    return sign | ((e + 7) << 3) | mant


def float32_to_fp8_e4m3(x, saturate=False):
    codes = [_encode_one(v, saturate) for v in x.ravel()]
    return np.array(codes, dtype=np.uint8).reshape(x.shape)


def fp8_e4m3_to_float32(codes):
    sign = np.where(codes >> 7, -1.0, 1.0)
    exp = ((codes >> 3) & 15).astype(np.int32)
    man = (codes & 7).astype(np.float64)
    mag = np.where(exp == 0, man / 512.0, (1 + man / 8) * 2.0 ** (exp - 7.0))
    return (sign * mag).astype(np.float32)  # 0x7F decodes to 480 instead of NaN


def float32_to_bfloat16_bits(x):
    return (x.view(np.uint32) >> 16).astype(np.uint16)  # truncation, not rounding


def bfloat16_bits_to_float32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)
