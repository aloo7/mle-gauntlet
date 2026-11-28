"""First draft: walk over the corpus block by block, score with np.dot, keep the best k.

It reads like the problem statement and is wrong or slow in several places.
"""

import numpy as np


def topk_inner_product(queries, corpus, k, block, exclude=None):
    all_idx, all_scores = [], []
    for i, q in enumerate(queries):
        best = []
        for lo in range(0, len(corpus), block):
            scored = []
            for j in range(lo, min(lo + block, len(corpus))):
                scored.append((float(np.dot(q, corpus[j])), j))
            scored.sort(reverse=True)  # best first
            best = scored[:k]  # the best of this block
        if exclude is not None:
            best = [(s, j) for s, j in best if j not in exclude[i]]
        all_idx.append([j for _, j in best])
        all_scores.append([s for s, _ in best])
    return np.array(all_idx), np.array(all_scores)
