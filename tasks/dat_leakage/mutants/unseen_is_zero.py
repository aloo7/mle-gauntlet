# MUTANT: Assigns unseen categories zero regardless of the held-out prior.
# WHY: An empty group has no positives, so zero is a tempting default.
"""Inverted shingle index, connected components and exact rank statistics."""

import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import groupby
from operator import itemgetter


def _normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _shingles(text, width):
    return {text[i : i + width] for i in range(len(text) - width + 1)}


def _text_pairs(train, test, width, threshold):
    exact, near = [], []
    labels = [_normalize(row["text"]) for row in test]
    shingle_sets = [_shingles(label, width) for label in labels]
    by_text, by_shingle = defaultdict(list), defaultdict(list)
    for j, (label, shingles) in enumerate(zip(labels, shingle_sets, strict=True)):
        by_text[label].append(j)
        for shingle in shingles:
            by_shingle[shingle].append(j)
    for i, row in enumerate(train):
        label = _normalize(row["text"])
        exact.extend((i, j) for j in by_text[label])
        shingles = _shingles(label, width)
        # A positive cutoff makes disjoint pairs irrelevant.
        candidates = {j for shingle in shingles for j in by_shingle[shingle]}
        for j in sorted(candidates):
            if label == labels[j]:
                continue
            right = shingle_sets[j]
            score = Fraction(len(shingles & right), len(shingles | right))
            if score >= threshold:
                near.append((i, j, score))
    return exact, near


def _root(parent, node):
    if parent[node] == node:
        return node
    parent[node] = _root(parent, parent[node])
    return parent[node]


def _cross_split_groups(train, test):
    rows = train + test
    parent = list(range(len(rows)))
    sizes = [1] * len(rows)
    owners = {}
    for i, row in enumerate(rows):
        for namespace, value in row["keys"].items():
            if value is not None:
                owner = owners.setdefault((namespace, value), i)
                a, b = _root(parent, i), _root(parent, owner)
                if a == b:
                    continue
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]

    groups = defaultdict(lambda: ([], []))
    boundary = len(train)
    for i in range(len(rows)):
        left, right = groups[_root(parent, i)]
        if i < boundary:
            left.append(i)
        else:
            right.append(i - boundary)
    return sorted((tuple(left), tuple(right)) for left, right in groups.values() if left and right)


def _rank_totals(scored):
    """Count doubled win credit and eligible pairs without enumerating the pairs."""
    positives = negatives = credit = 0
    for _, tied in groupby(sorted(scored), key=itemgetter(0)):
        labels = [target for _, target in tied]
        pos = sum(labels)
        neg = len(labels) - pos
        credit += pos * (2 * negatives + neg)
        positives += pos
        negatives += neg
    return credit, positives * negatives


def _category_counts(scored):
    return Counter(v for v, _ in scored), Counter(v for v, y in scored if y)


def _categorical_totals(scored, folds):
    grouped = defaultdict(list)
    for pair, fold in zip(scored, folds, strict=True):
        grouped[fold].append(pair)
    counts, positives = _category_counts(scored)

    credit = pairs = 0
    for held in grouped.values():
        held_counts, held_positives = _category_counts(held)
        other_size = len(scored) - len(held)
        prior = (
            Fraction(positives.total() - held_positives.total(), other_size)
            if other_size
            else Fraction(1, 2)
        )
        encoded = []
        for value, label in held:
            seen = counts[value] - held_counts[value]
            score = (
                Fraction(positives[value] - held_positives[value], seen) if seen else Fraction(0)
            )
            encoded.append((score, label))
        fold_credit, fold_pairs = _rank_totals(encoded)
        credit += fold_credit
        pairs += fold_pairs
    return credit, pairs


def _target_flags(train, numeric, categorical, cutoff):
    flags = []
    for feature in numeric + categorical:
        values = [(row["features"].get(feature), row["target"]) for row in train]
        missing = _rank_totals([(int(value is None), target) for value, target in values])
        if feature in numeric:
            mode = "numeric"
            signal = _rank_totals(
                [(value, target) for value, target in values if value is not None]
            )
        else:
            mode = "categorical"
            signal = _categorical_totals(values, [row["fold"] for row in train])
        for kind, (credit, pairs) in ((mode, signal), ("missing", missing)):
            if pairs:
                auc = Fraction(credit, 2 * pairs)
                if max(auc, 1 - auc) >= cutoff:
                    flags.append((feature, kind, auc))
    return sorted(flags)


def audit_leakage(
    train,
    test,
    *,
    numeric=(),
    categorical=(),
    shingle_size=3,
    similarity=Fraction(4, 5),
    target_auc=Fraction(9, 10),
):
    exact, near = _text_pairs(train, test, shingle_size, similarity)
    cutoff = min((row["time"] for row in test if row["time"] is not None), default=None)
    temporal = [
        i
        for i, row in enumerate(train)
        if cutoff is not None and row["time"] is not None and row["time"] >= cutoff
    ]
    return {
        "exact": exact,
        "near": near,
        "groups": _cross_split_groups(train, test),
        "temporal": temporal,
        "targets": _target_flags(train, numeric, categorical, target_auc),
    }
