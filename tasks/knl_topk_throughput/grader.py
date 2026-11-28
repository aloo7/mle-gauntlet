"""Ground truth: Python's own sort of (-score, index) pairs over scores from a BLAS-free einsum.

Exact ties are only ever tested on integer-valued data, where every summation order gives the same
bits. Random real data is re-drawn until the scores around the rank boundary are separated by more
than 1e-9 of their absolute scale, so no tolerance question arises there. The truth never calls
argpartition, lexsort or any other numpy ranking, so it shares no code with the reference.
"""

import time

import numpy as np

from gauntlet import Check, checker, expect, is_array, median_time, peak_bytes, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)

MiB = 2**20


def quiet(fn, *a, **k):
    """Call under errstate raise: any overflow, divide or invalid warning becomes an error."""
    with np.errstate(all="raise", under="ignore"):
        return fn(*a, **k)


# ---------------------------------------------------------------- the truth


def scores_of(q, c):
    """Float64 scores, summed by einsum (no BLAS), with IEEE semantics for NaN and inf."""
    with np.errstate(all="ignore"):
        return np.einsum("id,jd->ij", q.astype(np.float64), c.astype(np.float64))


def truth(q, c, k, exclude=None):
    """Exact ranking by Python sort of (-score, index); NaN and excluded candidates are dropped."""
    s = scores_of(q, c).tolist()
    n_q, n = len(q), len(c)
    kk = min(k, n)
    skip = (
        [set() for _ in range(n_q)] if exclude is None else [{int(x) for x in e} for e in exclude]
    )
    idx = np.full((n_q, kk), -1, np.int64)
    sc = np.full((n_q, kk), -np.inf)
    for i in range(n_q):
        cand = [(-v, j) for j, v in enumerate(s[i]) if v == v and j not in skip[i]]
        cand.sort()  # -0.0 and 0.0 compare equal, so the index decides, as the spec says
        for r, (neg, j) in enumerate(cand[:kk]):
            idx[i, r], sc[i, r] = j, -neg
    return idx, sc


def fast_truth(q, c, k):
    """The same ranking for large finite integer data (no NaN, no exclusions), via lexsort."""
    q64, c64 = q.astype(np.float64), c.astype(np.float64)
    kk = min(k, len(c))
    idx = np.empty((len(q), kk), np.int64)
    sc = np.empty((len(q), kk))
    cols = np.arange(len(c))
    for lo in range(0, len(q), 16):
        s = q64[lo : lo + 16] @ c64.T  # exact: integer entries, sums far below 2**53
        order = np.lexsort((np.broadcast_to(cols, s.shape), -s), axis=1)[:, :kk]
        idx[lo : lo + 16] = order
        sc[lo : lo + 16] = np.take_along_axis(s, order, axis=1)
    return idx, sc


def naive_loop(q, c, k):
    """The loop R8 compares against: one np.dot per pair, then a Python sort."""
    out = []
    for x in q:
        pairs = [(float(np.dot(x, y)), j) for j, y in enumerate(c)]
        pairs.sort(key=lambda p: (-p[0], p[1]))
        out.append([j for _, j in pairs[:k]])
    return np.array(out, np.int64).reshape(len(q), min(k, len(c)))


# ---------------------------------------------------------------- data


def ints(seed, n_q, n, d, qlo, qhi, clo, chi, dtype=np.float64):
    g = rng(seed)
    q = g.integers(qlo, qhi + 1, size=(n_q, d)).astype(dtype)
    c = g.integers(clo, chi + 1, size=(n, d)).astype(dtype)
    return q, c


def gaps_ok(q, c, k):
    """True when the k + 1 best scores of every query are separated by more than 1e-9 of scale."""
    q64, c64 = q.astype(np.float64), c.astype(np.float64)
    s, a = q64 @ c64.T, np.abs(q64) @ np.abs(c64).T
    m = min(k + 1, len(c))
    if m < 2:
        return True
    order = np.argsort(-s, axis=1)[:, :m]
    top, scale = np.take_along_axis(s, order, 1), np.take_along_axis(a, order, 1)
    return bool(((top[:, :-1] - top[:, 1:]) > 1e-9 * scale[:, :-1]).all())


def real(seed, n_q, n, d, k, dtype=np.float64):
    for attempt in range(40):
        g = rng(seed + 1000 * attempt)
        q = g.normal(size=(n_q, d)).astype(dtype)
        c = g.normal(size=(n, d)).astype(dtype)
        if gaps_ok(q, c, k):
            return q, c
    raise AssertionError("grader bug: no well separated random data")


# ---------------------------------------------------------------- running and comparing


def run(sol, q, c, k, block, exclude=None):
    """Call the solution and validate the shape, dtype and type of what it returns."""
    if exclude is None:
        out = sol.topk_inner_product(q, c, k, block)
    else:
        out = sol.topk_inner_product(q, c, k, block, exclude)
    expect(type(out) is tuple and len(out) == 2, "must return the tuple (indices, scores)")
    kk = min(k, len(c))
    idx = is_array(out[0], (len(q), kk), np.int64, "indices")
    sc = is_array(out[1], (len(q), kk), q.dtype, "scores")
    return idx, sc


def same(got, want, q, c, name, tol=1e-12):
    """Indices identical; scores within tol * sum|q c|; padding and infinities exact."""
    gi, gs = got
    wi, ws = want
    if not np.array_equal(gi, wi):
        r = int(np.argmax((gi != wi).any(axis=1)))
        raise AssertionError(f"{name}: query {r}: got {gi[r].tolist()}, expected {wi[r].tolist()}")
    gs = gs.astype(np.float64)
    fin = np.isfinite(ws)
    expect(np.array_equal(gs[~fin], ws[~fin]), f"{name}: padding or infinite scores differ")
    if fin.any():
        j = np.where(fin, wi, 0)
        scale = np.einsum(
            "qd,qkd->qk", np.abs(q.astype(np.float64)), np.abs(c.astype(np.float64))[j]
        )
        err = np.abs(gs - ws)
        bad = fin & ~(err <= tol * scale)
        expect(
            not bad.any(),
            f"{name}: {int(bad.sum())} scores are off, worst error {err[fin].max():.3e}",
        )


def vs_truth(sol, q, c, ks, blocks, name, exclude=None, tol=1e-12):
    """Compare for every (k, block). The truth for k is the prefix of the truth for k = n."""
    full = truth(q, c, len(c), exclude)
    for k in ks:
        kk = min(k, len(c))
        want = (full[0][:, :kk], full[1][:, :kk])
        for block in blocks:
            got = run(sol, q, c, k, block, exclude)
            same(got, want, q, c, f"{name} k={k} block={block}", tol)


# ---------------------------------------------------------------- checks


@check(
    req="R1",
    proves="top-k of random float data matches the exact ranking, and the grader's truths agree",
    obvious=True,
)
def matches_brute_force(sol):
    q, c = real(1, 17, 300, 8, 7)
    want = truth(q, c, 7)
    # the large-data truth is a second implementation: they must agree before either is trusted
    iq, ic = ints(2, 9, 120, 3, -2, 2, 0, 3)
    a, b = truth(iq, ic, 11), fast_truth(iq, ic, 11)
    expect(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), "grader bug: truths differ")
    same(run(sol, q, c, 7, 64), want, q, c, "random float64")


@check(
    req="R1",
    proves="hand worked cases: ties go to the lowest index, k beyond n, exclusions backfill",
)
def hand_cases(sol):
    # corpus rows (D = 2): c0 = (1,0)  c1 = (0,1)  c2 = (1,1)  c3 = (2,0)  c4 = (0,2)
    c = np.array([[1, 0], [0, 1], [1, 1], [2, 0], [0, 2]], np.float64)
    q = np.array([[1, 1], [1, 0], [-1, -1]], np.float64)
    # query (1,1): scores 1 1 2 2 2    query (1,0): 1 0 1 2 0    query (-1,-1): -1 -1 -2 -2 -2
    top3 = (
        np.array([[2, 3, 4], [3, 0, 2], [0, 1, 2]]),
        np.array([[2, 2, 2], [2, 1, 1], [-1, -1, -2]], np.float64),
    )
    top5 = (
        np.array([[2, 3, 4, 0, 1], [3, 0, 2, 1, 4], [0, 1, 2, 3, 4]]),
        np.array([[2, 2, 2, 1, 1], [2, 1, 1, 0, 0], [-1, -1, -2, -2, -2]], np.float64),
    )
    for block in range(1, 8):
        same(run(sol, q, c, 3, block), top3, q, c, f"top 3, block {block}")
        for k in (5, 6, 99):
            same(run(sol, q, c, k, block), top5, q, c, f"top {k}, block {block}")
    # exclusions. Query (1,1) without row 3: scores 1 1 2 . 2 -> 2 4 0. Query (1,0) without rows
    # 0 and 3: . 0 1 . 0 -> 2 1 4. Query (-1,-1) without every row: nothing is left, all padding.
    ex = [[3], [3, 3, 0], range(5)]
    want = (
        np.array([[2, 4, 0], [2, 1, 4], [-1, -1, -1]]),
        np.array([[2, 2, 1], [1, 0, 0], [-np.inf] * 3]),
    )
    for block in (1, 2, 5, 9):
        same(run(sol, q, c, 3, block, ex), want, q, c, f"exclusions, block {block}")
    expect(all(np.array_equal(truth(q, c, 3, ex)[i], want[i]) for i in (0, 1)), "grader bug: hand")
    # signed zeros are equal scores: rows 0 and 2 score -0.0 and row 1 scores +0.0, so 0, 1, 2
    cz = np.array([[0, 0], [1, -1], [0, 0]], np.float64)
    qz = np.array([[-1, -1]], np.float64)
    wz = (np.array([[0, 1, 2]]), np.zeros((1, 3)))
    for block in (1, 2, 3):
        same(run(sol, qz, cz, 3, block), wz, qz, cz, f"signed zeros, block {block}", 0)
    expect(np.array_equal(truth(qz, cz, 3)[0], wz[0]), "grader bug: signed zeros")


@check(
    req="R1",
    proves="exact ties (dozens of equal scores) resolve to the lowest indices at every k and block",
)
def exact_ties(sol):
    # scores take only the values -3 .. 3, so a k-th place tie group holds dozens of rows
    q, c = ints(3, 12, 400, 3, -1, 1, 0, 1)
    vs_truth(sol, q, c, (1, 5, 37, 199, 400, 500), (7, 64, 400, 1000), "float64 ties")
    q32, c32 = ints(3, 12, 400, 3, -1, 1, 0, 1, np.float32)
    vs_truth(sol, q32, c32, (37, 400), (7, 400), "float32 ties")
    # the same score everywhere: the answer is simply 0, 1, 2, ... for every query
    zq, zc = np.zeros((3, 4)), np.ones((90, 4))
    same(run(sol, zq, zc, 20, 11), truth(zq, zc, 20), zq, zc, "all equal")


@check(
    req="R5",
    proves="every block size from 1 to beyond n, smaller and larger than k, gives the same answer",
)
def every_block_size(sol):
    q, c = ints(4, 5, 37, 2, -2, 2, 0, 2)
    for block in range(1, 46):
        vs_truth(sol, q, c, (1, 3, 8, 37, 50), (block,), "ties", tol=0)


@check(
    req="R2",
    proves="k = 0, k beyond n, n = 0, Q = 0 and D = 0 return the right shapes and values",
)
def shape_edges(sol):
    q, c = ints(5, 4, 10, 3, -2, 2, -2, 2)
    expect(run(sol, q, c, 0, 3)[0].shape == (4, 0), "k = 0")
    same(run(sol, q, c, 25, 4), truth(q, c, 25), q, c, "k beyond n")
    empty_c = np.zeros((0, 3))
    expect(run(sol, q, empty_c, 5, 2)[1].shape == (4, 0), "n = 0")
    expect(run(sol, q[:0], c, 3, 2)[0].shape == (0, 3), "Q = 0")
    expect(run(sol, q[:0], empty_c, 3, 2)[0].shape == (0, 0), "Q = 0 and n = 0")
    # D = 0: every score is 0.0, so the answer is 0, 1, 2, ... in order
    q0, c0 = np.zeros((3, 0)), np.zeros((6, 0))
    for k in (4, 10):
        same(run(sol, q0, c0, k, 4), truth(q0, c0, k), q0, c0, f"D = 0, k = {k}")
    same(
        run(sol, q0.astype(np.float32), c0.astype(np.float32), 2, 1),
        truth(q0, c0, 2),
        q0,
        c0,
        "f32",
    )


@check(
    req="R3",
    proves="NaN rows and queries, +inf, -inf and inf * 0 follow IEEE and padding, no warning",
)
def nan_and_inf(sol):
    nan, inf = np.nan, np.inf
    # rows: r0 (1,0) r1 (0,1) r2 (1,1) r3 (nan,1) r4 (inf,0) r5 (-inf,0) r6 (2,2)
    c = np.array([[1, 0], [0, 1], [1, 1], [nan, 1], [inf, 0], [-inf, 0], [2, 2]], np.float64)
    # query (1,1): 1 1 2 NaN inf -inf 4        -> 4 6 2 0 1 5, then one padding slot
    # query (0,1): 0 1 1 NaN NaN(inf*0) NaN 2  -> 6 1 2 0, then three padding slots
    # query (nan,1): every score is NaN        -> only padding
    q = np.array([[1, 1], [0, 1], [nan, 1]], np.float64)
    want = (
        np.array([[4, 6, 2, 0, 1, 5, -1], [6, 1, 2, 0, -1, -1, -1], [-1] * 7]),
        np.array(
            [[inf, 4, 2, 1, 1, -inf, -inf], [2, 1, 1, 0, -inf, -inf, -inf], [-inf] * 7],
            np.float64,
        ),
    )
    for dtype in (np.float64, np.float32):
        for block in (1, 2, 3, 7, 10):
            got = quiet(run, sol, q.astype(dtype), c.astype(dtype), 7, block)
            same(got, want, q.astype(dtype), c.astype(dtype), f"{np.dtype(dtype).name} {block}", 0)
    expect(all(np.array_equal(truth(q, c, 7)[i], want[i]) for i in (0, 1)), "grader bug: hand")
    # random integer data with NaN and infinite entries in the corpus and the queries
    g = rng(6)
    q, c = ints(7, 9, 60, 3, -2, 2, -2, 2)
    c[[5, 17, 40], g.integers(0, 3, size=3)] = nan
    c[8, 0], c[9, 1], c[30, 2] = inf, -inf, inf
    q[2, 1], q[5, 0], q[6] = nan, 0.0, 0.0
    full = truth(q, c, 60)
    for k in (3, 10, 60):
        for block in (1, 7, 60, 100):
            got = quiet(run, sol, q, c, k, block)
            same(got, (full[0][:, :k], full[1][:, :k]), q, c, f"random k={k} block={block}", 0)


@check(
    req="R4",
    proves="per-query exclusion lists of every container type backfill from later ranks and pad",
)
def exclusions(sol):
    q, c = ints(8, 8, 50, 2, -2, 2, 0, 2)
    c[[11, 33], 0] = np.nan  # NaN rows and exclusions together
    ex = [
        [0, 1, 2, 3, 4, 5],  # the best rows of a tied group, removed from the front
        (49, 48, 3, 3, 3),  # a tuple, repeats, rows from the last block
        {7, 8, 9, 10, 12, 13},  # a set
        range(20, 50),  # a range, leaving too few candidates for k = 25
        np.array([1, 2, 3], np.int32),
        np.array([40, 41, 42, 43, 44, 45], np.int64),
        [],  # nothing excluded
        [*range(50), 0, 0],  # everything, with repeats
    ]
    for k in (1, 6, 25, 60):
        vs_truth(sol, q, c, (k,), (1, 6, 50, 64), f"exclude k={k}", ex, tol=0)
    # a rectangular array of exclusions (one row per query)
    arr = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 12], [13, 14], [15, 16]])
    vs_truth(sol, q, c, (10,), (5, 50), "exclude array", arr, tol=0)
    vs_truth(sol, q, c, (10,), (5,), "exclude tuple", tuple(tuple(r) for r in arr), tol=0)


@check(
    req="R6",
    proves="ranking uses float64 scores of float32 rows that differ by one float32 rounding error",
)
def float32_ranking_and_scores(sol):
    g = rng(9)
    n, d = 300, 16
    base = g.normal(size=d).astype(np.float32)
    perm = g.permutation(n)
    c = np.tile(base, (n, 1))
    c[:, 0] = np.float32(1.0) + perm.astype(np.float32) * np.float32(2.0**-23)  # exact in float32
    q = g.normal(size=(6, d)).astype(np.float32)
    q[:, 0] = np.float32(0.5) + np.abs(q[:, 0])  # score gap between neighbours: q0 * 2**-23
    expect(gaps_ok(q, c, 60), "grader bug: float32 rows are not separated")
    # a float32 matrix product rounds each score by about 1e-7, more than the gap of 6e-8 or more
    vs_truth(sol, q, c, (1, 60, 300), (50, 300), "float32 near ties", tol=1.2e-7)
    # ordinary float64 and float32 data: the returned scores are the exact products, rounded once
    q, c = real(10, 12, 400, 24, 15)
    vs_truth(sol, q, c, (15,), (37, 400), "float64 scores")
    q, c = real(11, 12, 400, 24, 15, np.float32)
    vs_truth(sol, q, c, (15,), (37, 400), "float32 scores", tol=1.2e-7)
    # large entries: scores cancel to far below sum |q c|, and the tolerance is relative to that
    q, c = real(12, 6, 200, 24, 10)
    vs_truth(sol, q * 1e8, c * 1e8, (10,), (64,), "scaled", tol=1e-12)


@check(
    req="R7",
    proves="a 256 x 20000 search in blocks of 500 never holds the whole score matrix",
)
def memory_budget(sol):
    n_q, n, d, k, block = 256, 20000, 32, 10, 500
    q, c = ints(13, n_q, n, d, -3, 3, -3, 3)
    budget = 8 * n_q * (block + k) * 8 + 2 * (n_q + block) * d * 8 + MiB
    peak, out = peak_bytes(lambda: sol.topk_inner_product(q, c, k, block))
    expect(
        peak <= budget,
        f"peak {peak / MiB:.2f} MiB exceeds the {budget / MiB:.2f} MiB budget "
        f"(the full score matrix is {n_q * n * 8 / MiB:.0f} MiB)",
    )
    expect(type(out) is tuple and len(out) == 2, "must return the tuple (indices, scores)")
    idx = is_array(out[0], (n_q, k), np.int64, "indices")
    sc = is_array(out[1], (n_q, k), np.float64, "scores")
    same((idx, sc), fast_truth(q, c, k), q, c, "large search", 0)


@check(
    req="R8",
    proves="at least 10 times faster than a Python loop of np.dot per pair, with the same answer",
    timeout_s=60.0,
)
def speed_floor(sol):
    q, c = real(14, 32, 4000, 16, 10)
    holder = []
    t_naive = median_time(lambda: holder.append(naive_loop(q, c, 10)), repeats=1, warmup=0)
    t0 = time.perf_counter()
    first = run(sol, q, c, 10, 1000)
    t_first = time.perf_counter() - t0
    # a solution that is not even close would take minutes to time five more times: stop here
    expect(t_first * 3 <= t_naive, f"one call took {t_first:.3f} s, the loop {t_naive:.3f} s")
    expect(np.array_equal(first[0], holder[0]), "indices differ from the Python loop")
    t_sol = median_time(lambda: sol.topk_inner_product(q, c, 10, 1000), repeats=5, warmup=1)
    # the reference is about 40 times faster than the loop on this problem
    expect(
        t_sol * 10 <= t_naive,
        f"{t_naive / t_sol:.1f}x faster than the Python loop ({t_sol * 1e3:.1f} ms against "
        f"{t_naive * 1e3:.0f} ms), at least 10x is required",
    )


@check(
    req="R9",
    proves="strided and read-only inputs, untouched exclusion lists, fresh outputs, no warnings",
)
def inputs_and_outputs(sol):
    g = rng(15)
    qb = g.integers(-2, 3, size=(7, 8)).astype(np.float64)  # the queries are every other column
    big = g.integers(-2, 3, size=(45, 8)).astype(np.float64)  # and so are the corpus rows
    big[7, 0] = np.nan  # a NaN row inside the strided view
    for a in (qb, big):
        a.setflags(write=False)
    q, c = qb[:, ::2], big[:, ::2]
    expect(not q.flags.c_contiguous and not c.flags.c_contiguous, "grader bug: contiguous")
    ex_lists = [[9, 5, 1], [30, 3, 3], [], [44, 0], [10, 11, 12], [2], [20, 19]]
    ex_tuples = tuple(tuple(e) for e in ex_lists)
    before = (qb.copy(), big.copy(), [list(e) for e in ex_lists])
    a = quiet(run, sol, q, c, 6, 10, ex_lists)
    b = quiet(run, sol, q, c, 6, 10, ex_lists)
    quiet(run, sol, q, c, 6, 10, ex_tuples)
    want = truth(q, c, 6, ex_lists)
    same(a, want, q, c, "strided", 0)
    expect(
        np.array_equal(before[0], qb) and np.array_equal(before[1], big, equal_nan=True),
        "an input array was modified",
    )
    expect(ex_lists == before[2], "an exclusion list was modified (it was sorted or emptied)")
    for x, y in ((a[0], a[1]), (a[0], b[0]), (a[1], b[1])):
        expect(not np.shares_memory(x, y), "outputs share memory")
    for out in (*a, *b):
        expect(
            not (np.shares_memory(out, qb) or np.shares_memory(out, big)),
            "an output shares memory with an input",
        )


@check(req="R10", proves="every malformed argument raises the documented TypeError or ValueError")
def rejects_bad_arguments(sol):
    q, c = ints(16, 3, 10, 2, -2, 2, -2, 2)
    f = sol.topk_inner_product

    def bad(exc, *args, **kw):
        raises(exc, f, *args, **kw)

    ok = run(sol, q, c, np.int32(3), np.int64(4))  # numpy integers are fine for k and block
    same(ok, truth(q, c, 3), q, c, "numpy integer k and block", 0)
    # TypeError
    bad(TypeError, q.tolist(), c, 2, 3)
    bad(TypeError, q, c.tolist(), 2, 3)
    bad(TypeError, q.astype(np.float16), c.astype(np.float16), 2, 3)
    bad(TypeError, q.astype(np.int64), c.astype(np.int64), 2, 3)
    bad(TypeError, q.astype(np.float32), c, 2, 3)
    for k in (2.0, True, "2", None):
        bad(TypeError, q, c, k, 3)
    for block in (3.0, True, "3", None):
        bad(TypeError, q, c, 2, block)
    bad(TypeError, q, c, 2, 3, 5)
    bad(TypeError, q, c, 2, 3, "ab")
    bad(TypeError, q, c, 2, 3, {0: [1]})
    for entry in (3, "01", [0.0, 1.0], [True], np.array([0.5]), None):
        bad(TypeError, q, c, 2, 3, [[], entry, []])
    # ValueError
    bad(ValueError, q[0], c, 2, 3)
    bad(ValueError, q, c[None], 2, 3)
    bad(ValueError, q, np.zeros((10, 3)), 2, 3)
    bad(ValueError, q, c, -1, 3)
    bad(ValueError, q, c, 2, 0)
    bad(ValueError, q, c, 2, -3)
    bad(ValueError, q, c, 2, 3, [[], [], [], []])
    bad(ValueError, q, c, 2, 3, [[], []])
    bad(ValueError, q, c, 2, 3, [[], [10], []])
    bad(ValueError, q, c, 2, 3, [[], [-1], []])
    bad(ValueError, q, c, 2, 3, [[], np.array([15]), []])
