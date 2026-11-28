"""Ground truth: per-row attention over an explicit list of allowed keys, in float64.

The truth never builds an Nq x Nk matrix and never touches a masked key, so it works on
the memory-sized case and on garbage padding. One tiny case is also checked against 60-digit
Decimal arithmetic, so the float64 truth itself is anchored to exact numbers.
"""

import itertools
from decimal import Decimal, getcontext

import numpy as np

from gauntlet import Check, checker, close, exact_equal, expect, is_array, peak_bytes, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
getcontext().prec = 60

F64_TOL = {"atol": 1e-12, "rtol": 1e-10}
F32_TOL = {"atol": 1e-6, "rtol": 1e-6}


def quiet(fn, *a, **k):
    """Call under errstate raise: any overflow, divide or invalid warning becomes an error."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


def truth(q, k, v, *, scale=None, causal=False, mask=None, sample=None):
    """Exact-ish attention in float64. `sample` is an optional list of (b, h, i) rows to fill."""
    q, k, v = (np.asarray(a, dtype=np.float64) for a in (q, k, v))
    nb, nh, nq, d = q.shape
    nk, dv = k.shape[2], v.shape[3]
    sc = d**-0.5 if scale is None else scale
    out = np.zeros((nb, nh, nq, dv))
    for b, h, i in sample or itertools.product(range(nb), range(nh), range(nq)):
        allowed = np.ones(nk, dtype=bool)
        if causal:
            allowed &= np.arange(nk) <= i + (nk - nq)
        if mask is not None:
            allowed &= mask[b]
        idx = np.flatnonzero(allowed)
        if idx.size == 0:
            continue  # nothing to attend to: the row stays exactly 0
        s = (k[b, h, idx] @ q[b, h, i]) * sc
        w = np.exp(s - s.max())
        out[b, h, i] = (w / w.sum()) @ v[b, h, idx]
    return out


def make(seed, nb, nh, nq, nk, d, dv, dtype=np.float64, qk_std=1.0, shift=0.0):
    """Random inputs. `shift` puts the same constant in coordinate 0 of q and k, which adds
    shift**2 / sqrt(d) to every score: large scores that are still close to each other."""
    g = rng(seed)
    q = g.normal(size=(nb, nh, nq, d)) * qk_std
    k = g.normal(size=(nb, nh, nk, d)) * qk_std
    q[..., 0] = k[..., 0] = shift
    q, k = q.astype(dtype), k.astype(dtype)
    v = g.normal(size=(nb, nh, nk, dv)).astype(dtype)
    return q, k, v


def run(sol, q, k, v, bq, bk, mask=None, **kw):
    return quiet(sol.tiled_attention, q, k, v, bq, bk, key_padding_mask=mask, **kw)


def agree(sol, q, k, v, bq, bk, *, tol=F64_TOL, name="out", **kw):
    got = is_array(run(sol, q, k, v, bq, bk, **kw), (*q.shape[:3], v.shape[3]), q.dtype, name)
    close(got, truth(q, k, v, **kw), name=name, **tol)


@check(req="R1", proves="ordinary float64 inputs match softmax attention", obvious=True)
def matches_full_attention(sol):
    q, k, v = make(1, 2, 3, 19, 23, 8, 5)
    for bq, bk in ((7, 5), (16, 16), (4, 9)):
        agree(sol, q, k, v, bq, bk, name=f"tiles {bq}x{bk}")


@check(req="R1", proves="the float64 truth and the solution agree with exact decimal arithmetic")
def decimal_hand_case(sol):
    # Two queries, three keys, D = Dv = 1, scale 1, causal. Offset Nk - Nq = 1, so query 0 sees
    # keys 0 and 1 and query 1 sees keys 0, 1 and 2.
    q = np.array([[[[0.5], [-1.25]]]])
    k = np.array([[[[1.0], [2.0], [-0.75]]]])
    v = np.array([[[[3.0], [-1.0], [10.0]]]])
    allowed = [[0, 1], [0, 1, 2]]
    want = []
    for i, keys in enumerate(allowed):
        e = [(Decimal(float(q[0, 0, i, 0])) * Decimal(float(k[0, 0, j, 0]))).exp() for j in keys]
        num = sum(x * Decimal(float(v[0, 0, j, 0])) for x, j in zip(e, keys, strict=True))
        want.append(float(num / sum(e)))
    close(truth(q, k, v, scale=1.0, causal=True), np.array(want).reshape(1, 1, 2, 1), rtol=1e-15)
    for bq, bk in ((1, 1), (2, 2), (1, 3), (5, 5)):
        got = run(sol, q, k, v, bq, bk, scale=1.0, causal=True)
        close(
            is_array(got, (1, 1, 2, 1), np.float64), np.array(want).reshape(1, 1, 2, 1), **F64_TOL
        )


@check(req="R2", proves="every pair of tile sizes gives the same answer, with causal and a mask")
def every_tile_size(sol):
    q, k, v = make(2, 2, 2, 11, 17, 4, 3)
    mask = rng(22).random((2, 17)) > 0.3
    sizes = (1, 2, 5, 8, 11, 17, 18, 1000)
    for bq, bk in itertools.product(sizes, sizes):
        agree(sol, q, k, v, bq, bk, causal=True, mask=None, name=f"causal {bq}x{bk}")
        agree(sol, q, k, v, bq, bk, causal=False, mask=mask, name=f"mask {bq}x{bk}")
    for bq, bk in ((3, 7), (1000, 1), (1, 1000)):
        agree(sol, q, k, v, bq, bk, causal=True, mask=mask, name=f"both {bq}x{bk}")


@check(req="R3", proves="logits near 1e4 neither overflow nor lose the row maximum across tiles")
def extreme_and_late_maximum(sol):
    # score standard deviation about 1600, largest of 2400 below 1e4: exp() of them overflows
    # without a running maximum, and the stated 1e4 limit of R3 is respected
    q, k, v = make(3, 2, 2, 20, 30, 8, 4, qk_std=40.0)
    for bq, bk in ((6, 7), (20, 30), (3, 4)):
        agree(sol, q, k, v, bq, bk, name=f"random {bq}x{bk}")
    # D = 1, scale 1: scores rise with the key index (the maximum moves to a later tile every
    # time, so the old state is rescaled at every step) and then fall (it never moves).
    for direction in (1.0, -1.0):
        q1 = np.ones((1, 1, 5, 1))
        k1 = (direction * 7.5 * np.arange(40.0)).reshape(1, 1, 40, 1)
        v1 = rng(33).normal(size=(1, 1, 40, 3))
        for bk in (1, 3, 8, 40):
            agree(sol, q1, k1, v1, 2, bk, scale=1.0, name=f"ramp {direction} bk={bk}")
    big = np.full((1, 1, 4, 1), 100.0)
    agree(sol, big, big[:, :, :3], big[:, :, :3] * 0.5, 2, 2, scale=1.0, name="1e4 logits")


@check(req="R4", proves="causal alignment is bottom right for Nq < Nk, Nq = Nk and Nq > Nk")
def causal_rectangular(sol):
    for nq, nk in ((5, 13), (13, 13), (13, 5), (1, 9), (9, 1)):
        q, k, v = make(4 + nq, 1, 2, nq, nk, 4, 3)
        for bq, bk in ((1, 1), (2, 3), (4, 4), (50, 2)):
            agree(sol, q, k, v, bq, bk, causal=True, name=f"{nq}x{nk} tiles {bq}x{bk}")


@check(req="R5", proves="padding masks, including masked leading and middle tiles, are honoured")
def padding_mask(sol):
    q, k, v = make(5, 3, 2, 9, 24, 4, 4)
    mask = np.ones((3, 24), dtype=bool)
    mask[0, :16] = False  # batch row 0: the first two 8-key tiles are fully masked
    mask[1, 8:16] = False  # batch row 1: a fully masked tile in the middle
    mask[2] = rng(55).random(24) > 0.5  # batch row 2: ragged
    for bq, bk in ((4, 8), (9, 5), (2, 24)):
        for causal in (False, True):
            agree(sol, q, k, v, bq, bk, causal=causal, mask=mask, name=f"{bq}x{bk} c={causal}")


@check(req="R5", proves="rows with no allowed key are exactly 0.0 without NaN or warnings")
def empty_rows_are_zero(sol):
    q, k, v = make(6, 3, 2, 10, 6, 4, 3)
    mask = np.ones((3, 6), dtype=bool)
    mask[1] = False  # every key of batch row 1 is masked
    for bq, bk in ((3, 2), (10, 6), (1, 1)):
        got = is_array(run(sol, q, k, v, bq, bk, causal=True, mask=mask), (3, 2, 10, 3), np.float64)
        expect(not np.isnan(got).any(), "NaN in the output")
        # Nq - Nk = 4 leading queries see nothing under causal, and batch row 1 sees nothing at all
        expect(bool((got[:, :, :4] == 0.0).all()), "causal rows with no key must be exactly 0")
        expect(bool((got[1] == 0.0).all()), "fully masked batch row must be exactly 0")
        close(got, truth(q, k, v, causal=True, mask=mask), **F64_TOL)
    got = is_array(run(sol, q[:, :, :4], k[:, :, :0], v[:, :, :0], 2, 2), (3, 2, 4, 3), np.float64)
    expect(bool((got == 0.0).all()), "Nk == 0 must give exact zeros")
    is_array(run(sol, q[:, :, :0], k, v, 2, 2), (3, 2, 0, 3), np.float64)
    is_array(run(sol, q[:, :, :0], k[:, :, :0], v[:, :, :0], 2, 2, causal=True), (3, 2, 0, 3))


@check(req="R5", proves="garbage at masked key positions never reaches the output")
def masked_garbage_is_ignored(sol):
    q, k, v = make(7, 2, 2, 7, 16, 4, 3)
    mask = np.ones((2, 16), dtype=bool)
    mask[0, 10:] = False
    mask[1, :12] = False
    k2, v2 = k.copy(), v.copy()
    for b in range(2):
        dead = ~mask[b]
        k2[b][:, dead] = np.nan
        v2[b][:, dead] = np.where(np.arange(dead.sum()) % 2 == 0, np.nan, np.inf)[:, None]
    k2[0][:, 11] = np.inf
    for bq, bk in ((3, 4), (7, 16), (1, 5)):
        for causal in (False, True):
            got = is_array(run(sol, q, k2, v2, bq, bk, causal=causal, mask=mask), (2, 2, 7, 3))
            close(got, truth(q, k, v, causal=causal, mask=mask), name=f"{bq}x{bk}", **F64_TOL)


@check(req="R6", proves="peak memory is O(output + tile): masks and scores are built per tile")
def peak_memory(sol):
    nb, nh, nq, nk, d, dv, blk = 1, 1, 1024, 8192, 8, 8, 128
    q, k, v = make(8, nb, nh, nq, nk, d, dv)
    mask = rng(88).random((nb, nk)) > 0.1
    peak, got = peak_bytes(lambda: run(sol, q, k, v, blk, blk, causal=True, mask=mask))
    budget = 4 * (nb * nh * nq * dv * 8) + 16 * (nb * nh * blk * blk * 8) + 256 * 1024
    expect(
        peak <= budget, f"peak {peak / 2**20:.2f} MiB exceeds the {budget / 2**20:.2f} MiB budget"
    )
    got = is_array(got, (nb, nh, nq, dv), np.float64)
    rows = [(0, 0, i) for i in (0, 1, 127, 128, 500, 1023)]
    want = truth(q, k, v, causal=True, mask=mask, sample=rows)
    sel = [i for _, _, i in rows]
    close(got[:, :, sel], want[:, :, sel], **F64_TOL)


@check(
    req="R7", proves="float32 in gives float32 out, accurate to 1e-6 even when scores are near 600"
)
def float32_contract(sol):
    # shift = 40 puts every score near 566 with spread about 1, so several keys share the weight.
    # A float32 dot product errs by ~3e-5 at that size, which moves the weights, and the output,
    # by far more than the 1e-6 bound; float64 arithmetic inside moves them by ~1e-13.
    q, k, v = make(9, 2, 2, 21, 37, 8, 4, dtype=np.float32, shift=40.0)
    for bq, bk in ((8, 8), (21, 37), (5, 11)):
        agree(sol, q, k, v, bq, bk, tol=F32_TOL, name=f"{bq}x{bk}")
        agree(sol, q, k, v, bq, bk, tol=F32_TOL, causal=True, name=f"causal {bq}x{bk}")
    q, k, v = make(9, 2, 2, 21, 37, 8, 4, dtype=np.float32, qk_std=4.5)
    agree(sol, q, k, v, 8, 8, tol=F32_TOL, name="wide scores")
    q, k, v = make(10, 1, 1, 8, 600, 4, 2, dtype=np.float32)
    agree(sol, q, k, v, 4, 16, tol=F32_TOL, name="600 keys")


@check(req="R7", proves="inputs are not modified and the output is a new array")
def inputs_untouched(sol):
    q, k, v = make(11, 2, 2, 6, 9, 4, 3)
    mask = rng(111).random((2, 9)) > 0.3
    keep = [a.copy() for a in (q, k, v, mask)]
    got = run(sol, q, k, v, 2, 4, causal=True, mask=mask)
    for a, b, name in zip((q, k, v, mask), keep, "qkvm", strict=True):
        exact_equal(a, b, f"input {name}")
        expect(not np.shares_memory(got, a), f"output shares memory with {name}")
    # the same call twice must not leak state through a cached or reused output buffer
    again = run(sol, q, k, v, 2, 4, causal=True, mask=mask)
    expect(not np.shares_memory(got, again), "two calls returned views of one buffer")
    exact_equal(got, again, "repeat call")


@check(
    req="R8",
    proves="scale defaults to 1/sqrt(D), explicit values including 0 and negatives are used",
)
def explicit_scale(sol):
    q, k, v = make(12, 1, 2, 7, 10, 16, 3)
    agree(sol, q, k, v, 3, 4, name="default")
    agree(sol, q, k, v, 3, 4, scale=1.0, name="scale 1")
    agree(sol, q, k, v, 3, 4, scale=-0.7, name="negative")
    agree(sol, q, k, v, 3, 4, scale=0.0, name="zero")
    got = run(sol, q, k, v, 3, 4, scale=0.0, causal=True)
    close(got[0, 0, 2], v[0, 0, : 2 + 10 - 7 + 1].mean(axis=0), **F64_TOL)
    agree(sol, q, k, v, 3, 4, scale=2**-3, name="power of two")


@check(req="R8", proves="bad blocks, shapes, mask types and dtypes raise the stated errors")
def rejects_bad_arguments(sol):
    q, k, v = make(13, 2, 2, 4, 6, 4, 3)
    f = sol.tiled_attention
    for bad in (0, -1, 2.5, True):
        raises(ValueError, f, q, k, v, bad, 2)
        raises(ValueError, f, q, k, v, 2, bad)
    raises(ValueError, f, q[0], k, v, 2, 2)
    raises(ValueError, f, q.tolist(), k, v, 2, 2)
    raises(ValueError, f, q, k, v.tolist(), 2, 2)
    raises(ValueError, f, q, k[:1], v, 2, 2)
    raises(ValueError, f, q, k, v[:, :1], 2, 2)
    raises(ValueError, f, q[..., :3], k, v, 2, 2)
    raises(ValueError, f, q, k, v[:, :, :5], 2, 2)
    raises(ValueError, f, q, k, v, 2, 2, key_padding_mask=np.ones((2, 5), dtype=bool))
    raises(ValueError, f, q, k, v, 2, 2, key_padding_mask=np.ones((2, 6), dtype=np.int64))
    raises(ValueError, f, q, k, v, 2, 2, key_padding_mask=np.ones((6,), dtype=bool))
    raises(TypeError, f, q.astype(np.float32), k, v, 2, 2)
    raises(TypeError, f, q.astype(np.int64), k.astype(np.int64), v.astype(np.int64), 2, 2)
