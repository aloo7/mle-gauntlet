"""Basic ranking metrics and a fusion baseline using supplied positions."""

from collections import defaultdict
from math import log2


def rank_metrics(ranking, relevance, k):
    grades = [relevance.get(doc, 0) for doc in ranking[:k]]
    hits = [rank for rank, grade in enumerate(grades, 1) if grade]
    dcg = sum(g / log2(i + 2) for i, g in enumerate(grades))
    ideal = sum(g / log2(i + 2) for i, g in enumerate(sorted(grades, reverse=True)))
    return (
        len(hits) / max(1, len(relevance)),
        len(hits) / max(1, len(grades)),
        1 / hits[0] if hits else 0.0,
        dcg / ideal if ideal else 0.0,
    )


def macro_metrics(rankings, relevances, k):
    rows = [rank_metrics(row, qrels, k) for row, qrels in zip(rankings, relevances, strict=False)]
    return tuple(sum(column) / len(rows) for column in zip(*rows, strict=True)), len(rows)


def rrf(rankings, rank_constant=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (doc, _) in enumerate(ranking, 1):
            scores[doc] += 1 / (rank_constant + rank)
    return sorted(scores.items(), key=lambda row: row[1], reverse=True)
