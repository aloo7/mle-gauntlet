"""Brute-force graph traversal, exact set similarity and positive/negative comparisons."""

import unicodedata
from copy import deepcopy
from fractions import Fraction
from itertools import product

from gauntlet import Check, checker, exact_equal, expect, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


def row(text="", *, keys=None, time=None, target=0, fold=0, **features):
    return {
        "text": text,
        "keys": {} if keys is None else keys,
        "time": time,
        "features": features,
        "target": target,
        "fold": fold,
    }


def clean_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def grams(text, width):
    return {text[i - width : i] for i in range(width, len(text) + 1)}


def point_total(pairs):
    return sum(Fraction(1 if pos == neg else 2 if pos > neg else 0, 2) for pos, neg in pairs)


def truth(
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
    for i, j in product(range(len(train)), range(len(test))):
        left, right = clean_text(train[i]["text"]), clean_text(test[j]["text"])
        if left == right:
            exact.append((i, j))
        else:
            g, h = grams(left, shingle_size), grams(right, shingle_size)
            if g or h:
                score = Fraction(len(g & h), len(g | h))
                if score >= similarity:
                    near.append((i, j, score))

    vertices = train + test
    neighbors = [[] for _ in vertices]
    for i in range(len(vertices)):
        for j in range(i):
            if any(
                v is not None and vertices[j]["keys"].get(k) == v
                for k, v in vertices[i]["keys"].items()
            ):
                neighbors[i].append(j)
                neighbors[j].append(i)
    groups, visited = [], set()
    for seed in range(len(vertices)):
        if seed in visited:
            continue
        visited.add(seed)
        pending, member = [seed], []
        while pending:
            node = pending.pop()
            member.append(node)
            for neighbor in neighbors[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    pending.append(neighbor)
        a = tuple(sorted(i for i in member if i < len(train)))
        b = tuple(sorted(i - len(train) for i in member if i >= len(train)))
        if a and b:
            groups.append((a, b))
    temporal = [
        i
        for i, left in enumerate(train)
        if left["time"] is not None
        and any(right["time"] is not None and right["time"] <= left["time"] for right in test)
    ]

    flags = []
    for name in numeric + categorical:
        values = [r["features"].get(name) for r in train]
        modes = {"missing": [int(v is None) for v in values]}
        if name in numeric:
            modes["numeric"] = values
        else:
            encoded = []
            for record, value in zip(train, values, strict=True):
                other_fold = [
                    (v, other["target"])
                    for other, v in zip(train, values, strict=True)
                    if record["fold"] != other["fold"]
                ]
                labels = [y for v, y in other_fold if v == value] or [y for _, y in other_fold]
                encoded.append(Fraction(sum(labels), len(labels)) if labels else Fraction(1, 2))
            modes["categorical"] = encoded
        for mode, scores in modes.items():
            pairs = [
                (scores[i], scores[j])
                for i, a in enumerate(train)
                for j, b in enumerate(train)
                if a["target"] == 1
                and b["target"] == 0
                and scores[i] is not None
                and scores[j] is not None
                and (mode != "categorical" or a["fold"] == b["fold"])
            ]
            if pairs:
                auc = point_total(pairs) / len(pairs)
                if max(auc, 1 - auc) >= target_auc:
                    flags.append((name, mode, auc))
    return {
        "exact": exact,
        "near": near,
        "groups": sorted(groups),
        "temporal": temporal,
        "targets": sorted(flags),
    }


def verify(sol, train, test, **options):
    expected = truth(train, test, **options)
    copied_train, copied_test = deepcopy(train), deepcopy(test)
    result = sol.audit_leakage(copied_train, copied_test, **options)
    expect(type(result) is dict, "report must be a plain dict")
    expect(all(type(key) is str for key in result), "report keys must be plain strings")
    exact_equal(result, expected, "report")
    exact_equal(copied_train, train, "train input")
    exact_equal(copied_test, test, "test input")


@check(req="R1,R4,R7", proves="literal duplicate and ordinary future-row leakage", obvious=True)
def finds_literal_duplicate(sol):
    verify(sol, [row("pebble", time=8), row("maple", time=1)], [row("pebble", time=4)])


@check(req="R1", proves="NFKC, Unicode casefold, whitespace and all exact pairs")
def normalized_duplicate_product(sol):
    verify(
        sol,
        [row("  ＳＴＲＡẞＥ\u00a0 ＯﬃＣＥ\t"), row("strasse office"), row("\t")],
        [row("  Strasse OFFICE "), row("ＳＴＲＡＳＳＥ\nOffice"), row("")],
    )
    # U+210C and U+1D2C have no case folding, but NFKC maps them to capital H and A.
    # Only NFKC then casefold reaches the lowercase ASCII text, in the exact and near paths.
    verify(sol, [row("\u210c"), row("\u1d2c b")], [row("h"), row("a B")])
    verify(sol, [row("\u210cabc")], [row("habd")], shingle_size=2, similarity=Fraction(1, 2))


@check(req="R2", proves="unique overlapping shingles and exact rational cutoff")
def exact_jaccard_boundary(sol):
    train = [row("abcde"), row("aaaa"), row("a bcd"), row("x")]
    test = [row("abcdf"), row("aaa"), row("abcd"), row("x")]
    for threshold in (Fraction(3, 5), Fraction(3, 5) + Fraction(1, 10**18)):
        verify(sol, train, test, shingle_size=2, similarity=threshold)
    verify(sol, train, test, shingle_size=1, similarity=Fraction(4, 5))
    random = rng(92)
    left = [row("".join(random.choice(list("abc "), size=8))) for _ in range(6)]
    right = [row("".join(random.choice(list("abc "), size=8))) for _ in range(6)]
    verify(sol, left, right, similarity=Fraction(1, 4))
    sparse = [row("xy") for _ in range(9)]
    sparse[1], sparse[8] = row("aaaa"), row("aaac")
    verify(sol, [row("aaab")], sparse, shingle_size=2, similarity=Fraction(1, 4))
    verify(sol, [row("abcdefg")], [row("abcdef")])  # 4 of 5 shingles
    verify(sol, [row("abcdefgh")], [row("abcdefgz")])  # 5 of 7 shingles


@check(req="R3", proves="graph paths can run within a split and through multiple namespaces")
def transitive_namespaced_groups(sol):
    train = [
        row("a", keys={"house": "h"}),
        row("b", keys={"house": "h", "device": "d"}),
        row("c", keys={"house": "same"}),
        row("d", keys={"company": ""}),
        row("e", keys={"company": None}),
    ]
    test = [
        row("f", keys={"device": "d", "user": "u"}),
        row("g", keys={"user": "u", "device": "same"}),
        row("h", keys={"company": ""}),
        row("i", keys={"company": None}),
    ]
    verify(sol, train, test)
    verify(sol, train[::-1], test[::-1])


@check(req="R4", proves="earliest known test time, negative time, tied boundary, and missing times")
def temporal_cutoff(sol):
    train = [row("m", time=t) for t in (None, -4, -3, -2, 8)]
    verify(sol, train, [row("n", time=t) for t in (None, 9, -3)])
    verify(sol, train, [row("n")])
    verify(sol, train, [])


@check(req="R5", proves="inverse numeric AUC and half credit for ties at an exact threshold")
def numeric_auc_boundary(sol):
    train = [
        row(str(i), target=y, inverse=a, forward=b, partial=p)
        for i, (y, a, b, p) in enumerate(
            [(1, 0, 3.0, None), (1, 1, 2.0, 4), (0, 1, 2, None), (0, 2, 1, None), (0, 3, 0, None)]
        )
    ]
    cutoff = Fraction(11, 12)
    verify(sol, train, [], numeric=("partial", "inverse", "forward"), target_auc=cutoff)
    verify(sol, train, [], numeric=("inverse",), target_auc=cutoff + Fraction(1, 10**18))
    verify(
        sol, [row(target=1, a=4), *[row(a=x) for x in (0, 1, 2, 3, 4)]], [], numeric=("a",)
    )  # 4 wins and one tie in 5 pairs
    verify(
        sol, [row(target=1, a=5), *[row(a=x) for x in (0, 1, 2, 3, 4, 6)]], [], numeric=("a",)
    )  # 5 wins in 6 pairs


@check(req="R5", proves="numeric values compare exactly, so large ints do not tie nearby floats")
def exact_numeric_comparison(sol):
    # float(2**53 + 1) rounds to 2**53, so a float cast turns the first pair below into a tie
    # and the AUC from 1 to 7/8, which falls under the 9/10 flag cutoff.
    big = 2**53
    train = [
        row("p0", target=1, size=big + 1),
        row("p1", target=1, size=big + 3),
        row("n0", target=0, size=float(big)),
        row("n1", target=0, size=float(big) - 2.0),
    ]
    verify(sol, train, [], numeric=("size",))
    # Python compares an int and a float exactly, so a huge int stays above a huge float.
    huge = [row("p", target=1, size=10**400), row("n", target=0, size=1e300)]
    verify(sol, huge, [], numeric=("size",))


@check(
    req="R5", proves="missingness is its own signal, handles omitted values and retains polarity"
)
def missingness_is_evidence(sol):
    train = [
        row("x", target=1, inverted=2, medium=None, cat=None),
        row("x", target=1, inverted=7),
        row("x", target=0, forward=4, medium=None, cat="seen"),
        row("x", target=0, forward=4, medium=0, cat="seen"),
    ]
    verify(
        sol,
        train,
        [row("y", target=1, forward=1000, inverted=12, medium=1000, cat="seen")],
        numeric=("forward", "inverted", "medium"),
        categorical=("cat",),
    )


@check(
    req="R6", proves="held-out values and missing categories use exact outside-fold target means"
)
def categorical_crossfit(sol):
    values = [
        (6, 1, "a"),
        (6, 0, "b"),
        (6, 0, "z"),
        (-1, 1, "a"),
        (-1, 1, "c"),
        (-1, 0, "b"),
        (-1, 0, "b"),
    ]
    train = [
        row(str(i), fold=fold, target=target, signal=value, null_signal=None if target else "cold")
        for i, (fold, target, value) in enumerate(values)
    ]
    verify(sol, train, [], categorical=("signal", "null_signal"))
    verify(sol, train[::-1], [], categorical=("signal", "null_signal"))
    # Different fold sizes: 2 + 4 eligible pairs. Turn two comparisons in the larger fold into ties.
    train[4]["features"]["signal"] = "b"
    verify(sol, train, [], categorical=("signal",), target_auc=Fraction(2, 3))
    # An unseen category ties a seen category at the outside-fold mean of one-half.
    train = [
        row(str(i), fold=fold, target=target, signal=value)
        for i, (fold, target, value) in enumerate(
            [(0, 1, "u"), (0, 0, "a"), (1, 1, "a"), (1, 0, "a"), (1, 1, "b"), (1, 0, "b")]
        )
    ]
    verify(sol, train, [], categorical=("signal",), target_auc=Fraction(51, 100))
    # Outside fold zero, a has mean zero and b has mean one-half. Including held-out
    # positives in only the numerator reverses the order.
    train = [
        row(str(i), fold=fold, target=target, signal=value)
        for i, (fold, target, value) in enumerate(
            [(0, 1, "a"), (0, 1, "a"), (0, 0, "b"), (1, 0, "a"), (1, 1, "b"), (1, 0, "b")]
        )
    ]
    verify(sol, train, [], categorical=("signal",), target_auc=Fraction(4, 5))


@check(
    req="R6", proves="an unseen category takes the mean outside its fold, not the mean of every row"
)
def unseen_category_prior(sol):
    # Fold 0 holds six positives, all in the unseen category "u", so the overall mean is far above
    # the mean outside fold 0. Only the overall mean ranks "u" above the held-out "v".
    values = [(0, 1, "u")] * 6 + [(0, 0, "v"), (1, 1, "v"), (1, 0, "v")] + [(1, 0, "w")] * 3
    train = [
        row(str(i), fold=fold, target=target, signal=value)
        for i, (fold, target, value) in enumerate(values)
    ]
    verify(sol, train, [], categorical=("signal",), target_auc=Fraction(51, 100))
    verify(sol, train[::-1], [], categorical=("signal",), target_auc=Fraction(51, 100))


@check(
    req="R5,R6,R7", proves="clean data, unique IDs, single-class folds and empty splits stay clean"
)
def clean_split_stays_clean(sol):
    train = [
        row(
            f"left {i}",
            time=0,
            keys={"member": str(i)},
            target=int((i < 9) or i == 19),
            fold=i // 10,
            serial=f"uid-{i}",
            constant=0,
        )
        for i in range(20)
    ]
    held = [row("spring", time=9, keys={"member": "new"})]
    verify(sol, train, held, numeric=("constant", "absent"), categorical=("serial",))
    verify(sol, [], held, numeric=("constant",), categorical=("serial",))
    verify(sol, train[:9], [], numeric=("constant",), categorical=("serial",))
    verify(sol, train[:10], [], categorical=("serial",))
    verify(
        sol,
        [row("x", fold=0, target=1, category="yes"), row("y", fold=1, target=0, category="no")],
        [],
        categorical=("category",),
    )
