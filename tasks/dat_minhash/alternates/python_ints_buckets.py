"""Same contract, different machinery: Python integers instead of limbs, dictionaries instead of
sorting, breadth-first search instead of union-find.

minhash multiplies in object arrays, so Python's unbounded integers do the modular arithmetic.
candidate_pairs hashes every band into a dictionary keyed by (band index, tuple of values).
Clusters are the connected components of the verified pairs, found by a queue.
"""

import re
import unicodedata
from collections import deque
from hashlib import blake2b

import numpy as np

MERSENNE_P = (1 << 61) - 1
_WHITESPACE = re.compile(r"\s+")


def _digest(text):
    return int.from_bytes(blake2b(text.encode(), digest_size=8).digest(), "little")


def _require_int(value, low, name):
    if type(value) is not int or value < low:
        raise ValueError(f"{name} must be an int >= {low}")


def shingle_hashes(text, k):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    _require_int(k, 1, "k")
    s = _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()
    if s == "":
        return np.zeros(0, dtype=np.uint64)
    width = min(k, len(s))
    values = {_digest(s[i : i + width]) % MERSENNE_P for i in range(len(s) - width + 1)}
    return np.fromiter(sorted(values), dtype=np.uint64, count=len(values))


def make_params(num_perm, seed):
    _require_int(num_perm, 1, "num_perm")
    _require_int(seed, 0, "seed")
    a = np.fromiter(
        (1 + _digest(f"a:{seed}:{j}") % (MERSENNE_P - 1) for j in range(num_perm)),
        dtype=np.uint64,
        count=num_perm,
    )
    b = np.fromiter(
        (_digest(f"b:{seed}:{j}") % MERSENNE_P for j in range(num_perm)),
        dtype=np.uint64,
        count=num_perm,
    )
    return a, b


def minhash(hashes, a, b):
    h = np.asarray(hashes)
    a, b = np.asarray(a), np.asarray(b)
    if h.ndim != 1 or h.dtype.kind not in "iu":
        raise ValueError("hashes must be a one-dimensional integer array")
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("a and b must be one-dimensional and of the same non-zero length")
    values = [int(v) for v in h]
    if any(v < 0 or v >= MERSENNE_P for v in values):
        raise ValueError("hash values must be in [0, p)")
    if not values:
        return np.full(len(a), MERSENNE_P, dtype=np.uint64)
    x = np.array(sorted(set(values)), dtype=object)  # Python ints: nothing overflows
    mixed = (x[:, None] * a.astype(object)[None, :] + b.astype(object)[None, :]) % MERSENNE_P
    return np.array(mixed.min(axis=0).tolist(), dtype=np.uint64)


def signature(text, k, a, b):
    return minhash(shingle_hashes(text, k), a, b)


def estimate_jaccard(sig_a, sig_b):
    x, y = np.asarray(sig_a), np.asarray(sig_b)
    if x.ndim != 1 or x.shape != y.shape or len(x) == 0:
        raise ValueError("signatures must have the same non-zero length")
    return sum(1 for u, v in zip(x.tolist(), y.tolist(), strict=True) if u == v) / len(x)


def exact_jaccard(x, y):
    sx = set(x.tolist()) if isinstance(x, np.ndarray) else set(x)
    sy = set(y.tolist()) if isinstance(y, np.ndarray) else set(y)
    if not sx and not sy:
        return 0.0
    both = len(sx & sy)
    return both / (len(sx) + len(sy) - both)


def _threshold_ok(t):
    real = isinstance(t, (int, float, np.integer, np.floating)) and not isinstance(t, bool)
    return real and 0 < t <= 1


def choose_bands(threshold, num_perm):
    if not _threshold_ok(threshold):
        raise ValueError("threshold must be in (0, 1]")
    _require_int(num_perm, 1, "num_perm")
    best = None
    # Walk the used length from the longest down; a smaller error wins, ties keep the earlier
    # (larger b*r) entry and, within one length, the smaller number of rows.
    for used in range(num_perm, 0, -1):
        if 4 * used < 3 * num_perm:
            break
        for rows in range(1, used + 1):
            if used % rows:
                continue
            bands = used // rows
            err = abs((1 / bands) ** (1 / rows) - threshold)
            if best is None or err < best[0]:
                best = (err, bands, rows)
    return best[1], best[2]


def candidate_pairs(sigs, bands, rows):
    if type(sigs) is not np.ndarray or sigs.ndim != 2 or sigs.dtype != np.uint64:
        raise ValueError("sigs must be a two-dimensional uint64 array")
    _require_int(bands, 1, "bands")
    _require_int(rows, 1, "rows")
    if bands * rows > sigs.shape[1]:
        raise ValueError("bands * rows exceeds the signature length")
    table = sigs.tolist()  # Python ints: exact keys, no float, no overflow
    buckets = {}
    for i, row in enumerate(table):
        for t in range(bands):
            key = (t, tuple(row[t * rows : (t + 1) * rows]))
            buckets.setdefault(key, []).append(i)
    pairs = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.add((members[x], members[y]))
    return sorted(pairs)


def near_duplicates(docs, threshold, *, num_perm=128, k=5, seed=0):
    docs = list(docs)
    if any(not isinstance(d, str) for d in docs):
        raise TypeError("documents must be strings")
    if not _threshold_ok(threshold):
        raise ValueError("threshold must be in (0, 1]")
    _require_int(num_perm, 1, "num_perm")
    _require_int(k, 1, "k")
    _require_int(seed, 0, "seed")
    a, b = make_params(num_perm, seed)
    index, sets = [], []
    for position, doc in enumerate(docs):
        shingles = shingle_hashes(doc, k)
        if len(shingles):
            index.append(position)
            sets.append(shingles)
    sigs = np.zeros((len(sets), num_perm), dtype=np.uint64)
    for row, shingles in enumerate(sets):
        sigs[row, :] = minhash(shingles, a, b)
    bands, rows = choose_bands(threshold, num_perm)
    found = candidate_pairs(sigs, bands, rows)
    verified = []
    for u, v in found:
        sim = exact_jaccard(sets[u], sets[v])
        if sim >= threshold:
            verified.append((index[u], index[v], sim))
    verified.sort()
    graph = {}
    for i, j, _ in verified:
        graph.setdefault(i, set()).add(j)
        graph.setdefault(j, set()).add(i)
    clusters, seen = [], set()
    for start in sorted(graph):
        if start in seen:
            continue
        seen.add(start)
        queue, members = deque([start]), []
        while queue:
            node = queue.popleft()
            members.append(node)
            for nxt in graph[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        clusters.append(sorted(members))
    clusters.sort(key=lambda c: c[0])
    return {"pairs": verified, "clusters": clusters, "n_candidates": len(found)}
