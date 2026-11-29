"""Straight cross-product scoring and graph search through shared key buckets."""

import unicodedata
from collections import defaultdict
from fractions import Fraction
from itertools import product


def normal(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingled(rows, width):
    result = []
    for row in rows:
        text = normal(row["text"])
        shingles = {text[end - width : end] for end in range(width, len(text) + 1)}
        result.append((text, shingles))
    return result


def components(train, test):
    rows = train + test
    row_keys = [
        [(key, value) for key, value in row["keys"].items() if value is not None] for row in rows
    ]
    buckets = defaultdict(set)
    for i, keys in enumerate(row_keys):
        for key in keys:
            buckets[key].add(i)

    groups, unseen = [], set(range(len(rows)))
    while unseen:
        pending = [unseen.pop()]
        member = set(pending)
        while pending:
            for key in row_keys[pending.pop()]:
                neighbors = buckets.pop(key, set()) & unseen
                member.update(neighbors)
                unseen.difference_update(neighbors)
                pending.extend(neighbors)
        left = tuple(i for i in range(len(train)) if i in member)
        right = tuple(i for i in range(len(test)) if i + len(train) in member)
        if left and right:
            groups.append((left, right))
    return sorted(groups)


def paired_auc(scores, labels, folds):
    wins = pairs = 0
    for i, positive in enumerate(scores):
        if labels[i] != 1 or positive is None:
            continue
        for j, negative in enumerate(scores):
            if labels[j] != 0 or negative is None or folds[i] != folds[j]:
                continue
            wins += int(positive > negative) + int(positive >= negative)
            pairs += 1
    return Fraction(wins, 2 * pairs) if pairs else None


def target_findings(train, numeric, categorical, threshold):
    labels = [row["target"] for row in train]
    folds = [row["fold"] for row in train]
    targets = []
    for feature in numeric + categorical:
        values = [row["features"].get(feature) for row in train]
        missing = [int(v is None) for v in values]
        candidates = [("missing", paired_auc(missing, labels, [0] * len(labels)))]
        if feature in numeric:
            candidates.append(("numeric", paired_auc(values, labels, [0] * len(labels))))
        else:
            scores = []
            for current, value in zip(folds, values, strict=True):
                exact, prior = [], []
                for fold, label, other in zip(folds, labels, values, strict=True):
                    if fold != current:
                        prior.append(label)
                        if other == value:
                            exact.append(label)
                sample = exact or prior
                scores.append(Fraction(sum(sample), len(sample)) if sample else Fraction(1, 2))
            candidates.append(("categorical", paired_auc(scores, labels, folds)))
        for mode, auc in candidates:
            if auc is not None and max(auc, 1 - auc) >= threshold:
                targets.append((feature, mode, auc))
    return sorted(targets)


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
    exact, near = [], []
    for (i, left), (j, right) in product(
        enumerate(shingled(train, shingle_size)), enumerate(shingled(test, shingle_size))
    ):
        if left[0] == right[0]:
            exact.append((i, j))
        elif left[1] or right[1]:
            score = Fraction(len(left[1] & right[1]), len(left[1] | right[1]))
            if score >= similarity:
                near.append((i, j, score))
    temporal = [
        i
        for i, row in enumerate(train)
        if row["time"] is not None
        and any(other["time"] is not None and other["time"] <= row["time"] for other in test)
    ]
    return {
        "exact": exact,
        "near": near,
        "groups": components(train, test),
        "temporal": temporal,
        "targets": target_findings(train, numeric, categorical, target_auc),
    }
