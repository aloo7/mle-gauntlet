"""Stream unique ranks, select the ideal with a heap and count ranks pairwise."""

import heapq
import math
from decimal import Decimal, localcontext
from fractions import Fraction


def rank_metrics(ranking, relevance, k):
    if k < 0 or any(g < 0 or g > 60 for g in relevance.values()):
        raise ValueError("invalid cutoff or grade")
    positive = sum(g > 0 for g in relevance.values())
    if not positive:
        return (math.nan,) * 4
    if not k:
        return (0.0,) * 4
    seen = set()
    gains = []
    first = 0
    hits = 0
    for doc in ranking:
        if doc in seen:
            continue
        seen.add(doc)
        grade = relevance.get(doc, 0)
        gains.append(grade)
        if grade:
            hits += 1
            if not first:
                first = len(seen)
        if len(seen) == k:
            break

    def discounted(grades):
        return sum(Decimal(2**g - 1) / Decimal(i + 2).ln() for i, g in enumerate(grades))

    with localcontext() as ctx:
        ctx.prec = 42
        ideal = heapq.nlargest(k, relevance.values())
        ndcg = float(discounted(gains) / discounted(ideal))
    return hits / positive, hits / k, 1 / first if first else 0.0, ndcg


def macro_metrics(rankings, relevances, k):
    if k < 0 or len(rankings) != len(relevances):
        raise ValueError("invalid query lists or cutoff")
    sums = [0.0] * 4
    count = 0
    for i, ranking in enumerate(rankings):
        result = rank_metrics(ranking, relevances[i], k)
        if any(relevances[i].values()):
            count += 1
            sums = [a + b for a, b in zip(sums, result, strict=True)]
    return (tuple(v / count for v in sums), count) if count else ((math.nan,) * 4, 0)


def rrf(rankings, rank_constant=60):
    if rank_constant < 0:
        raise ValueError("negative rank constant")
    totals = {}
    for source in rankings:
        by_doc = {}
        for name, score in source:
            if not math.isfinite(score):
                raise ValueError("nonfinite score")
            by_doc.setdefault(name, []).append(score)
        best = {doc: max(scores) for doc, scores in by_doc.items()}
        for doc, score in best.items():
            higher = sum(value > score for value in best.values())
            totals[doc] = totals.get(doc, 0) + Fraction(1, rank_constant + 1 + higher)
    # A stable two-pass sort keeps lexical order for equal exact totals.
    docs = sorted(totals)
    docs.sort(key=totals.__getitem__, reverse=True)
    return [(doc, float(totals[doc])) for doc in docs]
