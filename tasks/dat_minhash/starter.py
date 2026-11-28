"""A first attempt at near-duplicate detection. It runs, and finds duplicates in a demo."""

import numpy as np

MERSENNE_P = 2**61 - 1


def shingle_hashes(text, k):
    text = " ".join(text.lower().split(" "))
    grams = {text[i : i + k] for i in range(len(text) - k + 1)}
    return np.array(sorted(hash(g) % MERSENNE_P for g in grams), dtype=np.uint64)


def make_params(num_perm, seed):
    np.random.seed(seed)
    a = np.random.randint(1, MERSENNE_P, size=num_perm, dtype=np.uint64)
    b = np.random.randint(0, MERSENNE_P, size=num_perm, dtype=np.uint64)
    return a, b


def minhash(hashes, a, b):
    hashes.sort()
    if len(hashes) == 0:
        return np.full(len(a), MERSENNE_P, dtype=np.uint64)
    return ((a[None, :] * hashes[:, None] + b[None, :]) % MERSENNE_P).min(axis=0)


def signature(text, k, a, b):
    return minhash(shingle_hashes(text, k), a, b)


def estimate_jaccard(sig_a, sig_b):
    return np.mean(sig_a == sig_b)


def exact_jaccard(x, y):
    both = len(np.intersect1d(x, y))
    return both / (len(x) + len(y) - both)


def choose_bands(threshold, num_perm):
    best = (num_perm, 1)
    for rows in range(1, num_perm + 1):
        if num_perm % rows == 0:
            bands = num_perm // rows
            if abs((1 / bands) ** (1 / rows) - threshold) < abs(
                (1 / best[0]) ** (1 / best[1]) - threshold
            ):
                best = (bands, rows)
    return best


def candidate_pairs(sigs, bands, rows):
    buckets = {}
    for i, row in enumerate(sigs):
        for t in range(bands):
            buckets.setdefault(hash(row[t * rows : (t + 1) * rows].tobytes()), []).append(i)
    pairs = set()
    for members in buckets.values():
        for x in members:
            for y in members:
                if x < y:
                    pairs.add((x, y))
    return sorted(pairs)


def near_duplicates(docs, threshold, *, num_perm=128, k=5, seed=0):
    a, b = make_params(num_perm, seed)
    sigs = np.array([signature(d, k, a, b) for d in docs], dtype=np.uint64)
    bands, rows = choose_bands(threshold, num_perm)
    pairs = [
        (i, j, estimate_jaccard(sigs[i], sigs[j])) for i, j in candidate_pairs(sigs, bands, rows)
    ]
    parent = list(range(len(docs)))

    def find(v):
        return v if parent[v] == v else find(parent[v])

    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    groups = {}
    for v in range(len(docs)):
        groups.setdefault(find(v), []).append(v)
    return {
        "pairs": pairs,
        "clusters": [g for g in groups.values() if len(g) > 1],
        "n_candidates": len(pairs),
    }
