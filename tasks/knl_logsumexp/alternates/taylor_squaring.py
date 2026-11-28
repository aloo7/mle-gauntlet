"""Correct, with a different exp (Taylor plus repeated squaring), a recursive-doubling sum
over sorted terms, and a log from the atanh series."""

from decimal import Decimal, localcontext

import numpy as np


def _ts(a, b):
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _qs(a, b):
    s = a + b
    return s, b - (s - a)


def _tp(a, b):
    p = a * b
    c = 134217729.0 * a
    ah = c - (c - a)
    al = a - ah
    c = 134217729.0 * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def add(x, y):
    s, e = _ts(x[0], y[0])
    t, f = _ts(x[1], y[1])
    s, e = _qs(s, e + t)
    return _qs(s, e + f)


def mul(x, y):
    p, e = _tp(x[0], y[0])
    return _qs(p, e + (x[0] * y[1] + x[1] * y[0]))


def div(x, y):
    q = x[0] / y[0]
    r = add(x, mul((-q, 0.0 * q), y))
    q2 = r[0] / y[0]
    r = add(r, mul((-q2, 0.0 * q), y))
    return add(_qs(q, q2), (r[0] / y[0], 0.0))


def pair(v):
    hi = float(v)
    return hi, float(v - Decimal(hi))


with localcontext() as ctx:
    ctx.prec = 60
    L = Decimal(2).ln()
    L1 = float(np.floor(float(L) * 2.0**32) * 2.0**-32)
    L2, L3 = pair(L - Decimal(L1))
    INV = [None, *(pair(Decimal(1) / k) for k in range(1, 40))]

HALVINGS = 9


def expm1_small(r):
    """exp(r) - 1 for |r| <= ln2 / 2."""
    r = (r[0] / 2.0**HALVINGS, r[1] / 2.0**HALVINGS)
    acc = (0.0, 0.0)
    for k in range(8, 0, -1):  # ((r/8 + 1) r/7 + 1) ... without ever adding the final 1
        one_plus = add(acc, (np.ones_like(r[0]), np.zeros_like(r[0])))
        acc = mul(mul(one_plus, r), INV[k])
    for _ in range(HALVINGS):
        acc = add((2 * acc[0], 2 * acc[1]), mul(acc, acc))
    return acc


def exp(x):
    dead = x[0] < -746
    h, lo = np.where(dead, 0.0, x[0]), np.where(dead, 0.0, x[1])
    k = np.rint(h / float(L))
    p = mul((k, 0.0 * k), (L2, L3))
    r = add((h - k * L1, lo), (-p[0], -p[1]))
    e = add((np.ones_like(h), 0.0 * h), expm1_small(r))
    n = k.astype(np.int32)
    live = np.where(dead, 0.0, 1.0)
    return live * np.ldexp(e[0], n), live * np.ldexp(e[1], n)


def log1p(t):
    """Via log(v) = 2 atanh((v - 1) / (v + 1)), after dividing v = 1 + t by a power of two."""
    v = add(t, (np.ones_like(t[0]), 0.0 * t[0]))
    k = np.where(t[0] < 0.4, 0, np.rint(np.log2(v[0]))).astype(np.int32)
    w = (np.ldexp(v[0], -k), np.ldexp(v[1], -k))
    minus_one = (-np.ones_like(t[0]), 0.0 * t[0])
    num = add(w, minus_one)
    num = (np.where(k == 0, t[0], num[0]), np.where(k == 0, t[1], num[1]))
    z = div(num, add(num, (2 * np.ones_like(t[0]), 0.0 * t[0])))
    z2 = mul(z, z)
    acc = (np.full_like(t[0], INV[39][0]), np.full_like(t[0], INV[39][1]))
    for j in range(37, 0, -2):
        acc = add(mul(acc, z2), INV[j])
    acc = mul(acc, z)
    kl = add(mul((k.astype(float), 0.0 * t[0]), (L2, L3)), _qs(k * L1, 0.0 * t[0]))
    return add(kl, (2 * acc[0], 2 * acc[1]))


def core(y):
    """y: (n, rows), sorted descending on axis 0 and free of +inf maxima. log1p of the tail."""
    top = y[0]
    th = np.zeros_like(top)
    tl = np.zeros_like(top)
    fin = np.where(np.isfinite(y), y, top)
    g = _ts(fin, -top)
    eh, el = exp(g)
    eh, el = np.where(np.isfinite(y), eh, 0.0), np.where(np.isfinite(y), el, 0.0)
    n = y.shape[0]
    # Recursive doubling over the rows, smallest terms last in the array and added first.
    eh, el = eh[1:], el[1:]
    while eh.shape[0] > 1:
        half = eh.shape[0] // 2
        s = add((eh[:half], el[:half]), (eh[half : 2 * half], el[half : 2 * half]))
        eh = np.concatenate([s[0], eh[2 * half :]])
        el = np.concatenate([s[1], el[2 * half :]])
    if n > 1:
        th, tl = eh[0], el[0]
    return log1p((th, tl))


def _flat(x, axes):
    kept = [i for i in range(x.ndim) if i not in axes]
    width = int(np.prod([x.shape[i] for i in axes]))
    lead = [x.shape[i] for i in kept]
    f = np.transpose(x, [*kept, *axes]).reshape(int(np.prod(lead)), width)
    return f.astype(np.float64).T, lead


def logsumexp(x, axis=None, keepdims=False):
    axes = tuple(range(x.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    axes = tuple(a % x.ndim for a in axes)
    f, lead = _flat(x, axes)
    out = np.full(f.shape[1], -np.inf)
    if f.shape[0]:
        f = -np.sort(-f, axis=0)
        ok = np.isfinite(f[0])
        out[~ok] = f[0][~ok]
        if ok.any():
            with np.errstate(under="ignore"):
                t = core(f[:, ok])
                r = add((f[0][ok], 0.0 * f[0][ok]), t)
                out[ok] = r[0] + r[1]
    out = out.reshape(lead)
    if keepdims:
        out = out.reshape([1 if i in axes else n for i, n in enumerate(x.shape)])
    return out.astype(x.dtype)


def log_softmax(x, axis=-1):
    if x.size == 0:
        return x.copy()
    y = np.moveaxis(x, axis, -1)
    f = y.reshape(-1, y.shape[-1]).astype(np.float64).T
    out = np.full(f.shape, -np.inf)
    top = f.max(axis=0)
    inf = top == np.inf
    out[:, inf] = np.where(f[:, inf] == np.inf, -np.log((f[:, inf] == np.inf).sum(0)), -np.inf)
    ok = np.isfinite(top)
    if ok.any():
        v, m = f[:, ok], top[ok]
        with np.errstate(under="ignore", over="ignore"):
            t = core(-np.sort(-v, axis=0))
            fin = np.isfinite(v)
            g = _ts(np.where(fin, v, m), -m)
            r = add(g, (-t[0], -t[1]))
            out[:, ok] = np.where(fin, r[0] + r[1], -np.inf)
    with np.errstate(over="ignore", under="ignore"):
        return np.moveaxis(out.T.reshape(y.shape), -1, axis).astype(x.dtype)
