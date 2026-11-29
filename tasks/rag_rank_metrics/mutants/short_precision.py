# MUTANT: Divides hits by returned documents rather than k.
# WHY: Precision is often defined over the available result list.
"""Apply metrics after stable deduplication and accumulate fusion scores exactly."""

from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import isfinite, isnan, log2, nan
from operator import itemgetter


def _dcg(grades):
    return sum((2**g - 1) / log2(rank + 1) for rank, g in enumerate(grades, 1))


def rank_metrics(ranking, relevance, k):
    if k < 0 or any(not 0 <= g <= 60 for g in relevance.values()):
        raise ValueError("invalid cutoff or grade")
    relevant = {doc: grade for doc, grade in relevance.items() if grade}
    if not relevant:
        return (nan,) * 4
    if not k:
        return (0.0,) * 4
    grades = [relevant.get(doc, 0) for doc in list(dict.fromkeys(ranking))[:k]]
    hits = [rank for rank, grade in enumerate(grades, 1) if grade]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    rr = 1 / hits[0] if hits else 0.0
    return (
        len(hits) / len(relevant),
        len(hits) / max(len(grades), 1),
        rr,
        _dcg(grades) / _dcg(ideal),
    )


def macro_metrics(rankings, relevances, k):
    if k < 0 or len(rankings) != len(relevances):
        raise ValueError("invalid cutoff or mismatched query sequences")
    defined = []
    for ranking, relevance in zip(rankings, relevances, strict=True):
        values = rank_metrics(ranking, relevance, k)
        if not isnan(values[0]):
            defined.append(values)
    if not defined:
        return (nan,) * 4, 0
    count = len(defined)
    return tuple(sum(column) / count for column in zip(*defined, strict=True)), count


def rrf(rankings, rank_constant=60):
    if rank_constant < 0:
        raise ValueError("negative rank constant")
    totals = defaultdict(Fraction)
    for rows in rankings:
        best = {}
        for name, value in rows:
            if not isfinite(value):
                raise ValueError("nonfinite score")
            best[name] = max(value, best.get(name, value))
        ordered = sorted(best.items(), key=itemgetter(1), reverse=True)
        rank = 1
        for _, group in groupby(ordered, key=itemgetter(1)):
            tied = list(group)
            increment = Fraction(1, rank_constant + rank)
            for name, _ in tied:
                totals[name] += increment
            rank += len(tied)
    ordered = sorted(totals.items(), key=lambda row: (-row[1], row[0]))
    return [(name, float(value)) for name, value in ordered]
