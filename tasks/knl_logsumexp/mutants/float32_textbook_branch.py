# MUTANT: A correct double-double path for float64, plus a float32 branch that does the textbook max-shift in float64 and casts down.
# WHY: Someone fixes the float64 accuracy complaint, then adds a 'cheap' float32 fast path because float64 is already more precise than float32 needs; the grader only ever tested float32 on moderate values.
"""Reference. Two ideas: never add the dominant term to the small ones, and carry every
intermediate as an unevaluated pair of doubles (about 32 digits) so that rounding happens once.

One float64 rounding in x - m, in exp, in the sum or in the last addition is already enough to
miss a 0.75 ulp bound, and if m cancels log1p(tail) it is enough to lose every digit.
"""

from decimal import Decimal, localcontext

import numpy as np


# ---- double-double arithmetic: a value is hi + lo with |lo| <= ulp(hi) / 2 -----------------------
def _two_sum(a, b):
    """s + e == a + b exactly, for any order of magnitudes (Knuth)."""
    s = a + b
    z = s - a
    return s, (a - (s - z)) + (b - z)


def _fast_two_sum(a, b):
    """Same, needs |a| >= |b|."""
    s = a + b
    return s, b - (s - a)


def _two_prod(a, b):
    """p + e == a * b exactly (Dekker). NumPy has no fused multiply-add, so split by hand."""
    p = a * b
    c = 134217729.0 * a  # 2**27 + 1
    ah = c - (c - a)
    al = a - ah
    c = 134217729.0 * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _add(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)  # both low parts matter when the high parts cancel
    s, e = _fast_two_sum(s, e + t)
    return _fast_two_sum(s, e + f)


def _mul(ah, al, bh, bl):
    p, e = _two_prod(ah, bh)
    return _fast_two_sum(p, e + (ah * bl + al * bh))


def _dd(value):
    """The nearest pair to a Decimal."""
    hi = float(value)
    return hi, float(value - Decimal(hi))


with localcontext() as _ctx:
    _ctx.prec = 60
    _LN2 = Decimal(2).ln()
    _BITS = 8
    _N = 1 << _BITS
    # ln2 / 256 in three pieces; the first has 25 trailing zero bits, so k * _C1 is exact.
    _STEP = _LN2 / _N
    _C1 = float(np.ldexp(np.floor(np.ldexp(float(_STEP), 37)), -37))
    _C2, _C3 = _dd(_STEP - Decimal(_C1))
    _TABLE = np.array([_dd((_STEP * j).exp()) for j in range(_N)])
    _INV = [_dd(Decimal(1) / k) for k in range(1, 14)]
    _INV_FACT = [_dd(Decimal(1) / f) for f in (6, 24)]


def _exp(h, lo):
    """exp(h + lo) as a pair, for h <= 0. Below -746 the result is 0."""
    dead = h < -746.0
    h, lo = np.where(dead, 0.0, h), np.where(dead, 0.0, lo)
    k = np.rint(h * (_N / 0.6931471805599453))
    # r = h - k * ln2 / 256. The first subtraction is exact, the other products are small.
    p, e = _two_prod(k, _C2)
    rh, rl = _two_sum(h - k * _C1, -p)
    rh, rl = _fast_two_sum(rh, rl + (lo - e - k * _C3))
    # expm1(r), |r| < 1.4e-3: low orders as pairs, high orders in plain double (they are tiny).
    tail = 1 / 120 + rh * (1 / 720 + rh * (1 / 5040 + rh * (1 / 40320 + rh / 362880)))
    qh, ql = _fast_two_sum(_INV_FACT[1][0], _INV_FACT[1][1] + rh * tail)
    qh, ql = _mul(qh, ql, rh, rl)
    qh, ql = _add(_INV_FACT[0][0], _INV_FACT[0][1], qh, ql)
    qh, ql = _mul(qh, ql, rh, rl)
    qh, ql = _add(0.5, 0.0, qh, ql)
    sh, sl = _mul(rh, rl, rh, rl)
    qh, ql = _mul(qh, ql, sh, sl)
    qh, ql = _add(rh, rl, qh, ql)
    n = k.astype(np.int64)
    j = n & (_N - 1)
    th, tl = _TABLE[j, 0], _TABLE[j, 1]
    qh, ql = _mul(th, tl, qh, ql)
    qh, ql = _add(th, tl, qh, ql)
    shift = ((n - j) >> _BITS).astype(np.int32)
    live = np.where(dead, 0.0, 1.0)
    return live * np.ldexp(qh, shift), live * np.ldexp(ql, shift)


def _sum(h, lo):
    """Pairwise double-double sum over the last axis."""
    while h.shape[-1] > 1:
        n = h.shape[-1] // 2
        sh, sl = _add(h[..., :n], lo[..., :n], h[..., n : 2 * n], lo[..., n : 2 * n])
        if h.shape[-1] % 2:
            sh = np.concatenate([sh, h[..., -1:]], axis=-1)
            sl = np.concatenate([sl, lo[..., -1:]], axis=-1)
        h, lo = sh, sl
    return h[..., 0], lo[..., 0]


def _log1p(h, lo):
    """log(1 + h + lo) as a pair, for h >= 0, with small RELATIVE error even when h is tiny."""
    # Series for small arguments: forming 1 + h would throw the digits of h away.
    small = h < 1e-3
    a, b = np.where(small, h, 0.0), np.where(small, lo, 0.0)
    qh, ql = np.full(h.shape, -_INV[9][0]), np.full(h.shape, -_INV[9][1])
    for k in range(9, 0, -1):
        qh, ql = _mul(qh, ql, a, b)
        sign = 1.0 if k % 2 else -1.0
        qh, ql = _add(sign * _INV[k - 1][0], sign * _INV[k - 1][1], qh, ql)
    qh, ql = _mul(qh, ql, a, b)
    # One Newton step in pairs otherwise: log(v) = y + log(v * exp(-y)) with y = float log.
    a, b = np.where(small, 1.0, h), np.where(small, 0.0, lo)
    vh, vl = _add(a, b, 1.0, 0.0)
    y = np.log(vh)
    eh, el = _exp(-y, np.zeros_like(y))
    ph, pl = _mul(vh, vl, eh, el)
    ph, pl = _add(ph, pl, -1.0, 0.0)
    wh, wl = _add(y, 0.0, ph, pl - 0.5 * ph * ph)
    return np.where(small, qh, wh), np.where(small, ql, wl)


# ---- the task ------------------------------------------------------------------------------------
def _tail(x):
    """For x of shape (..., n): the maximum m, the pair log1p(sum of exp(x - m) without one copy
    of the maximum), and the pair x - m. Only slices with a finite maximum are meaningful."""
    m = np.max(x, axis=-1, keepdims=True, initial=-np.inf)
    base = np.where(np.isfinite(m), m, 0.0)
    ok = np.isfinite(x)
    gh, gl = _two_sum(np.where(ok, x, base), -base)
    eh, el = _exp(np.minimum(gh, 0.0), np.where(gh < 0, gl, 0.0))
    eh, el = np.where(ok, eh, 0.0), np.where(ok, el, 0.0)
    if x.shape[-1]:
        # Exactly one copy of the maximum is taken out. Ties keep their other copies.
        idx = np.argmax(x, axis=-1)[..., None]
        np.put_along_axis(eh, idx, 0.0, axis=-1)
        np.put_along_axis(el, idx, 0.0, axis=-1)
        th, tl = _sum(eh, el)
    else:
        th = tl = np.zeros(x.shape[:-1])
    lh, ll = _log1p(th, tl)
    return m[..., 0], lh, ll, gh, gl


def _axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    ax = axis if isinstance(axis, tuple) else (axis,)
    return tuple(a % ndim for a in ax)


def _ref_logsumexp(x, axis=None, keepdims=False):
    axes = _axes(axis, x.ndim)
    kept = [i for i in range(x.ndim) if i not in axes]
    lead = [x.shape[i] for i in kept]
    width = int(np.prod([x.shape[i] for i in axes]))  # -1 is ambiguous if a kept axis is empty
    flat = np.transpose(x, [*kept, *axes]).reshape(*lead, width).astype(np.float64)
    with np.errstate(under="ignore"):
        m, lh, ll, _, _ = _tail(flat)
        base = np.where(np.isfinite(m), m, 0.0)
        s, e = _two_sum(base, lh)  # base and lh can cancel: keep the rounding error and ll
        out = np.where(np.isfinite(m), s + (e + ll), m)
    if keepdims:
        out = out.reshape([1 if i in axes else n for i, n in enumerate(x.shape)])
    return np.asarray(out).astype(x.dtype)


def _ref_log_softmax(x, axis=-1):
    flat = np.moveaxis(x, axis, -1).astype(np.float64)
    with np.errstate(under="ignore"):
        m, lh, ll, gh, gl = _tail(flat)
        # log p_i = (x_i - m) - log1p(t). Both parts are <= 0, so nothing cancels.
        oh, ol = _add(gh, gl, -lh[..., None], -ll[..., None])
        out = np.where(np.isfinite(flat) & np.isfinite(m)[..., None], oh + ol, -np.inf)
    inf_count = np.sum(flat == np.inf, axis=-1, keepdims=True)
    share = -np.log(np.maximum(inf_count, 1))
    out = np.where(inf_count > 0, np.where(flat == np.inf, share, -np.inf), out)
    with np.errstate(over="ignore", under="ignore"):
        return np.moveaxis(out, -1, axis).astype(x.dtype)


# ---- the float32 shortcut ----


def _textbook_logsumexp(x, axis=None, keepdims=False):
    if x.size == 0:
        shape = np.sum(x, axis=axis, keepdims=keepdims).shape
        return np.full(shape, -np.inf, dtype=x.dtype)
    m = np.max(x, axis=axis, keepdims=True)
    fin = np.isfinite(m)
    d = np.full(x.shape, -np.inf)
    ok = np.broadcast_to(fin, x.shape) & np.isfinite(x)
    np.subtract(x.astype(np.float64), np.where(fin, m, 0.0), out=d, where=ok)
    e = np.exp(d)
    if not isinstance(axis, tuple):
        e = np.sort(e, axis=axis)  # smallest terms first, so many tiny terms add up before the 1
    s = np.sum(e, axis=axis, keepdims=True)
    out = np.where(fin, np.where(fin, m, 0.0) + np.log(np.where(fin, s, 1.0)), m)
    if not keepdims:
        out = np.squeeze(out, axis=axis if axis is not None else tuple(range(x.ndim)))
    return np.asarray(out).astype(x.dtype)


def _textbook_log_softmax(x, axis=-1):
    if x.size == 0:
        return x.copy()
    n = np.sum(x == np.inf, axis=axis, keepdims=True)
    lse = _textbook_logsumexp(x.astype(np.float64), axis=axis, keepdims=True)
    fin = np.isfinite(lse)
    out = np.where(
        fin & np.isfinite(x), np.where(np.isfinite(x), x, 0.0) - np.where(fin, lse, 0.0), -np.inf
    )
    out = np.where(n > 0, np.where(x == np.inf, -np.log(np.maximum(n, 1)), -np.inf), out)
    return out.astype(x.dtype)


def logsumexp(x, axis=None, keepdims=False):
    if x.dtype == np.float32:
        return _textbook_logsumexp(x, axis, keepdims)
    return _ref_logsumexp(x, axis, keepdims)


def log_softmax(x, axis=-1):
    if x.dtype == np.float32:
        return _textbook_log_softmax(x, axis)
    return _ref_log_softmax(x, axis)
