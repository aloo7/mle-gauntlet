"""Correct, written as explicit Python-integer loops: no vectorised rounding anywhere."""

import math

import numpy as np

QMAX = 127


def _round_half_even_div(num, den):
    """round(num / den) for a positive integer den, ties to even, using only integers."""
    q, r = divmod(num, den)
    twice = 2 * r
    if twice > den or (twice == den and q % 2 == 1):
        q += 1
    return q


def _ratio(x, s):
    """x / s as an exact integer ratio (float.as_integer_ratio is exact)."""
    n1, d1 = float(x).as_integer_ratio()
    n2, d2 = float(s).as_integer_ratio()
    return n1 * d2, d1 * n2  # numerator, denominator of x / s (denominator may be negative)


def _code(x, s):
    num, den = _ratio(x, s)
    if den < 0:
        num, den = -num, -den
    q = _round_half_even_div(num, den) if num >= 0 else -_round_half_even_div(-num, den)
    return max(-QMAX, min(QMAX, q))


def quantize_weight(w, axis):
    w = np.asarray(w)
    ax = axis % w.ndim
    scales = np.empty(w.shape[ax], dtype=np.float64)
    out = np.empty(w.shape, dtype=np.int8)
    for c in range(w.shape[ax]):
        sel = tuple(c if i == ax else slice(None) for i in range(w.ndim))
        chan = w[sel]
        amax = max(abs(float(v)) for v in chan.ravel())
        s = amax / 127.0 if amax > 0 else 1.0
        scales[c] = s
        out[sel] = np.array([_code(v, s) for v in chan.ravel()], dtype=np.int8).reshape(chan.shape)
    return out, scales


def quantize_activation(x, scale=None):
    x = np.asarray(x)
    if scale is None:
        amax = max((abs(float(v)) for v in x.ravel()), default=0.0)
        s = amax / 127.0 if amax > 0 else 1.0
    else:
        s = float(scale)
        if not (math.isfinite(s) and s > 0):
            raise ValueError("scale")
    return np.array([_code(v, s) for v in x.ravel()], dtype=np.int8).reshape(x.shape), s


def fixed_point_multiplier(m):
    m = float(m)
    if not (2.0**-24 <= m < 2.0**7):
        raise ValueError("multiplier out of range")
    # Integer route: m = n / d exactly. Find e with 2**(e-1) <= m < 2**e (the frexp convention),
    # then mult = round(m * 2**(31 - e)) is a ratio of integers and rounds half to even exactly.
    n, d = m.as_integer_ratio()
    e = -30
    while n >= d * 2**e if e >= 0 else n * 2 ** (-e) >= d:  # m >= 2**e
        e += 1
    mult = _round_half_even_div(n << (31 - e), d)
    if mult == 2**31:
        mult //= 2
        e += 1
    return int(mult), 31 - e


def qlinear_forward(xq, x_scale, wq, w_scales, bias, y_scale):
    if not all(type(a) is np.ndarray and a.dtype == np.int8 for a in (xq, wq)):
        raise TypeError("int8 arrays required")
    if xq.ndim != 2 or wq.ndim != 2 or xq.shape[1] != wq.shape[1]:
        raise ValueError("shapes")
    n, m_out = xq.shape[0], wq.shape[0]
    for s in (x_scale, y_scale, *np.asarray(w_scales, dtype=np.float64).ravel()):
        if not (math.isfinite(float(s)) and float(s) > 0):
            raise ValueError("scale")
    if len(w_scales) != m_out or np.ndim(w_scales) != 1:
        raise ValueError("w_scales")
    if bias is not None and np.shape(bias) != (m_out,):
        raise ValueError("bias")
    out = np.zeros((n, m_out), dtype=np.int8)
    for j in range(m_out):
        unit = float(x_scale) * float(w_scales[j])
        mult, shift = fixed_point_multiplier(unit / float(y_scale))
        bq = 0
        if bias is not None:
            nn, dd = float(bias[j]).as_integer_ratio()
            un, ud = unit.as_integer_ratio()
            q = _round_half_even_div(abs(nn) * ud, dd * un)
            bq = max(-(2**31), min(2**31 - 1, q if nn >= 0 else -q))
        wrow = [int(v) for v in wq[j]]
        for i in range(n):
            dot = sum(int(a) * b for a, b in zip(xq[i], wrow, strict=True))
            acc = max(-(2**31), min(2**31 - 1, dot + bq))
            v = abs(acc) * mult
            r = (v + (1 << (shift - 1))) >> shift
            out[i, j] = max(-QMAX, min(QMAX, -r if acc < 0 else r))
    return out
