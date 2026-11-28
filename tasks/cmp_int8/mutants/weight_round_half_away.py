# MUTANT: quantize_weight rounds ties away from zero (floor(|x| + 0.5)) instead of to even.
# WHY: Round half away is what most people picture, and ties are rare in random weights.
import math

import numpy as np

QMAX = 127
I32_MIN, I32_MAX = -(2**31), 2**31 - 1
M_MIN, M_MAX = 2.0**-24, 2.0**7


def _positive(value, name):
    v = float(value)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return v


def _codes(x64, scale):
    """Round half to even in float64, then saturate symmetrically. Never -128."""
    return np.clip(np.rint(x64 / scale), -QMAX, QMAX).astype(np.int8)


def quantize_weight(w, axis):
    w64 = np.asarray(w).astype(np.float64)
    ax = axis % w64.ndim
    moved = np.moveaxis(w64, ax, 0)  # channel first, so every other axis is "the rest"
    flat = moved.reshape(moved.shape[0], -1)
    amax = np.abs(flat).max(axis=1)
    # Zeros would divide by zero; any other channel, however small, keeps its own scale.
    scales = np.where(amax > 0.0, amax / QMAX, 1.0)
    q = flat / scales[:, None]
    codes = (
        (np.sign(q) * np.floor(np.abs(q) + 0.5))
        .clip(-QMAX, QMAX)
        .astype(np.int8)
        .reshape(moved.shape)
    )
    return np.moveaxis(codes, 0, ax), scales


def quantize_activation(x, scale=None):
    x64 = np.asarray(x).astype(np.float64)
    if scale is None:
        amax = float(np.abs(x64).max()) if x64.size else 0.0
        s = amax / QMAX if amax > 0.0 else 1.0
    else:
        s = _positive(scale, "scale")
    return _codes(x64, s), s


def fixed_point_multiplier(m):
    m = float(m)
    if not (M_MIN <= m < M_MAX):  # also false for nan
        raise ValueError(f"multiplier {m!r} is outside [2**-24, 2**7)")
    mant, e = math.frexp(m)  # m = mant * 2**e with mant in [0.5, 1)
    # mant * 2**31 is exact in float64, and rint rounds half to even.
    mult = int(np.rint(mant * 2.0**31))
    if mult == 2**31:  # rounded up to the next power of two: renormalise
        mult //= 2
        e += 1
    return mult, 31 - e


def qlinear_forward(xq, x_scale, wq, w_scales, bias, y_scale):
    for name, a in (("xq", xq), ("wq", wq)):
        if type(a) is not np.ndarray or a.dtype != np.int8:
            raise TypeError(f"{name} must be an int8 numpy array")
    if xq.ndim != 2 or wq.ndim != 2 or xq.shape[1] != wq.shape[1]:
        raise ValueError(f"shapes {xq.shape} and {wq.shape} do not form (N, K) x (M, K)")
    n_out = wq.shape[0]
    sx, sy = _positive(x_scale, "x_scale"), _positive(y_scale, "y_scale")
    sw = np.asarray(w_scales, dtype=np.float64)
    if sw.shape != (n_out,) or not (np.isfinite(sw).all() and (sw > 0).all()):
        raise ValueError("w_scales must be positive and finite with shape (M,)")
    if bias is not None and np.shape(bias) != (n_out,):
        raise ValueError("bias must have shape (M,)")

    acc_scale = sx * sw  # float64, the scale of one unit of the int32 accumulator
    mult_shift = [fixed_point_multiplier(m) for m in acc_scale / sy]  # ValueError when out of range
    mult = np.array([m for m, _ in mult_shift], dtype=np.int64)
    shift = np.array([s for _, s in mult_shift], dtype=np.int64)

    # int32 operands, int32 dot product: |acc| <= 127 * 127 * K < 2**31 for K <= 65536.
    # int64 here is only a wider box for the same exact integers.
    dot = xq.astype(np.int64) @ wq.astype(np.int64).T
    acc = dot
    if bias is not None:
        b = np.rint(np.asarray(bias, dtype=np.float64) / acc_scale)
        acc = dot + np.clip(b, I32_MIN, I32_MAX).astype(np.int64)
    acc = np.clip(acc, I32_MIN, I32_MAX)  # the int32 accumulator saturates, it does not wrap

    v = acc * mult  # |acc| < 2**31 and mult < 2**31, so |v| < 2**62: fits int64, overflows int32
    half = np.left_shift(np.int64(1), shift - 1)
    # Round half away from zero: shift the magnitude, restore the sign.
    r = np.sign(v) * ((np.abs(v) + half) >> shift)
    return np.clip(r, -QMAX, QMAX).astype(np.int8)
