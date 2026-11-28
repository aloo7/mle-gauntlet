# MUTANT: exact_jaccard measures the union with the lengths of its arguments, so repeated values count twice.
# WHY: len(x) + len(y) - |x & y| is the textbook formula, and the sorted unique arrays that shingle_hashes returns never repeat a value, so the pipeline never shows the difference.
"""MinHash sketches and banded LSH, with exact arithmetic modulo the Mersenne prime 2**61 - 1.

Every random-looking number is a blake2b hash of a string, so nothing depends on the process, on
NumPy's generators or on the platform. The hash family (a * x + b) mod p is evaluated in uint64
by splitting the 61-bit operands into 32-bit limbs, so no intermediate ever reaches 2**64.
"""

import hashlib
import unicodedata

import numpy as np

MERSENNE_P = 2**61 - 1

_P = np.uint64(MERSENNE_P)
_LOW32 = np.uint64(0xFFFFFFFF)
_LOW29 = np.uint64((1 << 29) - 1)
_CHUNK = 2048  # shingles per block: bounds the (chunk, num_perm) temporary at about 2 MB


def _is_int(v) -> bool:
    return type(v) is int  # bool is a different type, on purpose


def _h64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


# ------------------------------------------------------------------------------ shingles


def shingle_hashes(text, k):
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not _is_int(k) or k < 1:
        raise ValueError("k must be an int >= 1")
    s = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    if not s:
        return np.empty(0, dtype=np.uint64)
    # A string shorter than k still has one shingle: range(1) yields s[0:k] == s.
    grams = {s[i : i + k] for i in range(max(1, len(s) - k + 1))}
    return np.array(sorted({_h64(g) % MERSENNE_P for g in grams}), dtype=np.uint64)


# ------------------------------------------------------------------------ universal hashing


def make_params(num_perm, seed):
    if not _is_int(num_perm) or num_perm < 1:
        raise ValueError("num_perm must be an int >= 1")
    if not _is_int(seed) or seed < 0:
        raise ValueError("seed must be an int >= 0")
    a = [1 + _h64(f"a:{seed}:{j}") % (MERSENNE_P - 1) for j in range(num_perm)]
    b = [_h64(f"b:{seed}:{j}") % MERSENNE_P for j in range(num_perm)]
    return np.array(a, dtype=np.uint64), np.array(b, dtype=np.uint64)


def _fold(s):
    """Reduce s < 2**64 to [0, p). Since 2**61 = 1 (mod p), the bits above 61 fold onto the low."""
    s = (s & _P) + (s >> np.uint64(61))  # now <= p + 7
    s = (s & _P) + (s >> np.uint64(61))  # now <= p
    return np.where(s >= _P, s - _P, s)


def _mul_mod_p(a, x):
    """(a * x) mod p for a, x in [0, p), exact. Broadcasts like a * x."""
    a0, a1 = a & _LOW32, a >> np.uint64(32)  # a1 < 2**29
    x0, x1 = x & _LOW32, x >> np.uint64(32)
    mid = a1 * x0 + a0 * x1  # < 2**62
    low = a0 * x0  # < 2**64
    # a * x = a1*x1 * 2**64 + mid * 2**32 + low, and 2**64 = 8, 2**61 = 1 (mod p):
    top = (a1 * x1) << np.uint64(3)  # a1*x1 < 2**58, so this is < 2**61
    # mid * 2**32 = (mid >> 29) * 2**61 + (mid & (2**29 - 1)) * 2**32
    centre = (mid >> np.uint64(29)) + ((mid & _LOW29) << np.uint64(32))
    # Three terms of at most 2**61 and two small ones: the sum stays below 2**63.
    return _fold(top + centre + (low & _P) + (low >> np.uint64(61)))


def _as_hashes(hashes) -> np.ndarray:
    h = np.asarray(hashes)
    if h.ndim != 1 or h.dtype.kind not in "iu":
        raise ValueError("hashes must be a one-dimensional integer array")
    if h.size and (h.min() < 0 or int(h.max()) >= MERSENNE_P):
        raise ValueError("hash values must lie in [0, p)")
    return h.astype(np.uint64, copy=False)


def minhash(hashes, a, b):
    h = _as_hashes(hashes)
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be one-dimensional, non-empty and of equal length")
    a, b = a.astype(np.uint64, copy=False), b.astype(np.uint64, copy=False)
    out = np.full(a.shape, MERSENNE_P, dtype=np.uint64)  # the empty set keeps p
    for start in range(0, h.size, _CHUNK):
        x = h[start : start + _CHUNK, None]
        v = _mul_mod_p(a[None, :], x) + b[None, :]  # < 2p
        v = np.where(v >= _P, v - _P, v)
        np.minimum(out, v.min(axis=0), out=out)
    return out


def signature(text, k, a, b):
    return minhash(shingle_hashes(text, k), a, b)


# ---------------------------------------------------------------------------- similarities


def estimate_jaccard(sig_a, sig_b):
    sa, sb = np.asarray(sig_a), np.asarray(sig_b)
    if sa.ndim != 1 or sa.shape != sb.shape or sa.size == 0:
        raise ValueError("signatures must be one-dimensional, non-empty and of equal length")
    return float(np.count_nonzero(sa == sb)) / sa.size


def exact_jaccard(x, y):
    lx = x.tolist() if isinstance(x, np.ndarray) else list(x)
    ly = y.tolist() if isinstance(y, np.ndarray) else list(y)
    both = len(set(lx) & set(ly))
    union = len(lx) + len(ly) - both
    return both / union if union else 0.0


# ------------------------------------------------------------------------------------- LSH


def _check_threshold(threshold) -> None:
    ok = isinstance(threshold, (int, float, np.integer, np.floating)) and not isinstance(
        threshold, bool
    )
    if not ok or not 0 < threshold <= 1:
        raise ValueError("threshold must be a real number in (0, 1]")


def choose_bands(threshold, num_perm):
    _check_threshold(threshold)
    if not _is_int(num_perm) or num_perm < 1:
        raise ValueError("num_perm must be an int >= 1")
    best_key, best = None, None
    for rows in range(1, num_perm + 1):
        for bands in range(1, num_perm // rows + 1):
            used = bands * rows
            if 4 * used < 3 * num_perm:
                continue
            miss = abs((1 / bands) ** (1 / rows) - threshold)
            key = (miss, -used, rows)  # closest curve, then most of the signature, then fewer rows
            if best_key is None or key < best_key:
                best_key, best = key, (bands, rows)
    return best


def candidate_pairs(sigs, bands, rows):
    if type(sigs) is not np.ndarray or sigs.ndim != 2 or sigs.dtype != np.uint64:
        raise ValueError("sigs must be a two-dimensional uint64 array")
    if not _is_int(bands) or not _is_int(rows) or bands < 1 or rows < 1:
        raise ValueError("bands and rows must be ints >= 1")
    n, m = sigs.shape
    if bands * rows > m:
        raise ValueError("bands * rows exceeds the signature length")
    found: set[tuple[int, int]] = set()
    if n < 2:
        return []
    for t in range(bands):
        block = sigs[:, t * rows : (t + 1) * rows]
        # Rows with equal bands become neighbours after a lexicographic sort. The band index is
        # implicit: each band is sorted and scanned on its own, so bands can never collide.
        order = np.lexsort(block.T[::-1])
        ordered = block[order]
        starts = np.flatnonzero(np.concatenate(([True], (ordered[1:] != ordered[:-1]).any(axis=1))))
        ends = np.append(starts[1:], n)
        big = ends - starts > 1  # groups of one row have no partner
        for lo, hi in zip(starts[big].tolist(), ends[big].tolist(), strict=True):
            members = sorted(order[lo:hi].tolist())
            found.update(
                (members[i], members[j])
                for i in range(len(members))
                for j in range(i + 1, len(members))
            )
    return sorted(found)


# ----------------------------------------------------------------------------- the pipeline


def _clusters(n: int, edges) -> list[list[int]]:
    parent = list(range(n))
    size = [1] * n

    def find(v: int) -> int:
        while parent[v] != v:  # iterative, with path halving: no recursion limit to hit
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
    groups: dict[int, list[int]] = {}
    for v in range(n):
        groups.setdefault(find(v), []).append(v)
    return sorted((g for g in groups.values() if len(g) > 1), key=lambda g: g[0])


def near_duplicates(docs, threshold, *, num_perm=128, k=5, seed=0):
    docs = list(docs)
    if not all(isinstance(d, str) for d in docs):
        raise TypeError("every document must be a str")
    _check_threshold(threshold)
    for name, value, low in (("num_perm", num_perm, 1), ("k", k, 1), ("seed", seed, 0)):
        if not _is_int(value) or value < low:
            raise ValueError(f"{name} must be an int >= {low}")
    a, b = make_params(num_perm, seed)
    kept, sets = [], []
    for i, d in enumerate(docs):
        s = shingle_hashes(d, k)
        if s.size:  # a document without shingles has nothing to match
            kept.append(i)
            sets.append(s)
    sigs = np.empty((len(sets), num_perm), dtype=np.uint64)
    for row, s in enumerate(sets):
        sigs[row] = minhash(s, a, b)
    bands, rows = choose_bands(threshold, num_perm)
    candidates = candidate_pairs(sigs, bands, rows)
    pairs = []
    for u, v in candidates:
        jac = exact_jaccard(sets[u], sets[v])
        if jac >= threshold:
            pairs.append((kept[u], kept[v], float(jac)))
    pairs.sort()
    clusters = _clusters(len(docs), [(i, j) for i, j, _ in pairs])
    return {"pairs": pairs, "clusters": clusters, "n_candidates": len(candidates)}
