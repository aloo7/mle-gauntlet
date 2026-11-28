# MUTANT: Reorders caller-owned span lists.
# WHY: Sorting in place avoids allocating another list.
"""Merge evidence intervals and intersect two sorted, disjoint interval streams."""

import math
import unicodedata
from collections import Counter, defaultdict


def _union(documents, spans):
    grouped = defaultdict(list)
    if all(
        type(span) is tuple
        and len(span) == 3
        and type(span[0]) is str
        and type(span[1]) is int
        and type(span[2]) is int
        for span in spans
    ):
        spans.sort()
    for span in spans:
        if type(span) is not tuple or len(span) != 3:
            raise ValueError("expected a span tuple")
        doc, start, stop = span
        if type(doc) is not str or doc not in documents:
            raise ValueError("unknown document")
        if type(start) is not int or type(stop) is not int:
            raise ValueError("offsets must be integers")
        if not 0 <= start <= stop <= len(documents[doc]):
            raise ValueError("invalid offset range")
        if start < stop:
            grouped[doc].append((start, stop))

    for doc, intervals in grouped.items():
        merged = []
        for start, stop in sorted(intervals):
            if merged and start < merged[-1][1]:
                lo, hi = merged[-1]
                merged[-1] = (lo, max(hi, stop))
            else:
                merged.append((start, stop))
        grouped[doc] = merged
    return grouped


def _size(groups):
    return sum(hi - lo for intervals in groups.values() for lo, hi in intervals)


def _shared(gold, retrieved):
    shared = 0
    for doc in gold.keys() & retrieved.keys():
        left, right = gold[doc], retrieved[doc]
        i = j = 0
        while i < len(left) and j < len(right):
            lo, hi = left[i]
            start, stop = right[j]
            shared += max(0, min(hi, stop) - max(lo, start))
            if hi <= stop:
                i += 1
            else:
                j += 1
    return shared


def _tokens(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    separated = "".join(char if char.isalnum() else " " for char in normalized)
    return [token for token in separated.split() if token not in {"a", "an", "the"}]


def _answer(text, references):
    tokens = _tokens(text)
    counts = Counter(tokens)
    scores = []
    for answer in references:
        size = len(tokens) + len(answer)
        shared = sum((counts & Counter(answer)).values())
        scores.append(2 * shared / size if size else 1.0)
    return float(tokens in references), max(scores)


def _mean(values):
    return math.fsum(values) / (len(values) or 1)


def _ablation(changes):
    em = [a for a, _ in changes]
    wins = sum(value > 0 for value in em)
    losses = sum(value < 0 for value in em)
    discordant = wins + losses
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return dict(
        n=len(changes),
        delta_em=_mean(em),
        delta_f1=_mean([b for _, b in changes]),
        wins=wins,
        losses=losses,
        p_value=min(1.0, 2 * tail / (2**discordant)),
    )


def evaluate(documents, cases):
    rows = []
    changes = {"oracle": [], "closed_book": []}
    labels = {
        (True, True): "both_fine",
        (True, False): "generation_miss",
        (False, True): "right_without_evidence",
        (False, False): "retrieval_miss",
    }
    for case in cases:
        gold = _union(documents, case["gold"])
        retrieved = _union(documents, case["retrieved"])
        shared = _shared(gold, retrieved)
        gold_size, retrieved_size = _size(gold), _size(retrieved)
        references = [_tokens(answer) for answer in case["answers"]]
        em, f1 = _answer(case["prediction"], references)
        rows.append(
            dict(
                recall=shared / gold_size if gold_size else 1.0,
                precision=shared / retrieved_size if retrieved_size else 1.0,
                em=em,
                f1=f1,
                label=labels[shared == gold_size, bool(em)],
            )
        )
        for arm, paired in changes.items():
            if case[arm] is not None:
                arm_em, arm_f1 = _answer(case[arm], references)
                paired.append((arm_em - em, arm_f1 - f1))

    return dict(
        rows=rows,
        means={
            key: _mean([row[key] for row in rows]) for key in ("recall", "precision", "em", "f1")
        },
        ablations={arm: _ablation(paired) for arm, paired in changes.items()},
    )
