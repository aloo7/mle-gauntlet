"""Character-set and Fraction oracle for a retrieval and generation evaluation."""

import re
import unicodedata
from copy import deepcopy
from fractions import Fraction
from itertools import product

from gauntlet import Check, checker, close, exact_equal, expect, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)
DOCS = {"a": "aé🧪bcdefghi", "b": "abcdeabcde"}


def case(gold=(), retrieved=(), answers=("red",), prediction="red", oracle=None, closed_book=None):
    return {
        "gold": list(gold),
        "retrieved": list(retrieved),
        "answers": list(answers),
        "prediction": prediction,
        "oracle": oracle,
        "closed_book": closed_book,
    }


def positions(spans):
    return {(doc, index) for doc, start, stop in spans for index in range(start, stop)}


def tokens(text):
    # Unicode regex word characters are alphanumeric plus underscore.
    return [
        token
        for token in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
        if token not in ("a", "an", "the")
    ]


def answer(text, answers):
    got = tokens(text)
    exact, scores = False, []
    for candidate in answers:
        want = tokens(candidate)
        remaining = want.copy()
        shared = 0
        for token in got:
            if token in remaining:
                remaining.remove(token)
                shared += 1
        exact = exact or got == want
        scores.append(Fraction(2 * shared, len(got) + len(want)) if got or want else Fraction(1))
    return Fraction(int(exact)), max(scores)


def truth(cases):
    rows, ablations = [], {}
    for item in cases:
        gold, retrieved = positions(item["gold"]), positions(item["retrieved"])
        shared = len(gold.intersection(retrieved))
        em, f1 = answer(item["prediction"], item["answers"])
        label = {
            (True, True): "both_fine",
            (True, False): "generation_miss",
            (False, True): "right_without_evidence",
            (False, False): "retrieval_miss",
        }[gold.issubset(retrieved), bool(em)]
        rows.append(
            {
                "recall": Fraction(shared, len(gold)) if gold else Fraction(1),
                "precision": Fraction(shared, len(retrieved)) if retrieved else Fraction(1),
                "em": em,
                "f1": f1,
                "label": label,
            }
        )
    for arm in ("oracle", "closed_book"):
        changes = []
        for item, row in zip(cases, rows, strict=True):
            if item[arm] is not None:
                em, f1 = answer(item[arm], item["answers"])
                changes.append((em - row["em"], f1 - row["f1"]))
        wins = sum(em > 0 for em, _ in changes)
        losses = sum(em < 0 for em, _ in changes)
        # Enumerate equally likely flips of the discordant pairs.
        flips = list(product((-1, 1), repeat=wins + losses))
        extreme = sum(abs(sum(flip)) >= abs(wins - losses) for flip in flips)
        ablations[arm] = {
            "n": len(changes),
            "delta_em": Fraction(sum(em for em, _ in changes), len(changes) or 1),
            "delta_f1": Fraction(sum(f1 for _, f1 in changes), len(changes) or 1),
            "wins": wins,
            "losses": losses,
            "p_value": Fraction(extreme, len(flips)),
        }
    means = {
        key: sum((row[key] for row in rows), Fraction()) / (len(rows) or 1)
        for key in ("recall", "precision", "em", "f1")
    }
    return {"rows": rows, "means": means, "ablations": ablations}


def compare(got, want, path="report"):
    if type(want) is dict:
        expect(type(got) is dict, f"{path} must be a plain dict")
        expect(all(type(key) is str for key in got), f"{path} keys must be strings")
        exact_equal(sorted(got), sorted(want), f"{path} keys")
        for key, value in want.items():
            compare(got[key], value, f"{path}.{key}")
    elif type(want) is list:
        expect(type(got) is list, f"{path} must be a plain list")
        exact_equal(len(got), len(want), f"{path} length")
        for index, (actual, desired) in enumerate(zip(got, want, strict=True)):
            compare(actual, desired, f"{path}[{index}]")
    elif type(want) is Fraction:
        expect(type(got) is float, f"{path} must be a plain float")
        close(got, float(want), atol=1e-12, name=path)
    else:
        exact_equal(got, want, path)


def verify(sol, cases):
    expected = truth(cases)
    compare(sol.evaluate(DOCS.copy(), deepcopy(cases)), expected)


@check(req="R2,R3,R6", proves="straightforward evidence and literal answer matches", obvious=True)
def literal_hits(sol):
    verify(sol, [case([("a", 0, 3)], [("a", 0, 3)]), case([("a", 0, 3)], [("a", 5, 6)])])


@check(req="R2", proves="nested and repeated spans are unioned within each original document")
def document_character_union(sol):
    random = rng(14)
    cases = [
        case(
            [("a", 1, 5), ("a", 2, 4), ("a", 7, 9), ("b", 1, 5)],
            [("a", 3, 8), ("a", 1, 4), ("a", 1, 4), ("b", 3, 5), ("b", 8, 8)],
        )
    ]
    for _ in range(5):
        layers = []
        for _ in range(2):
            spans = []
            for doc in DOCS:
                for _ in range(4):
                    start, stop = sorted(map(int, random.integers(0, len(DOCS[doc]) + 1, 2)))
                    spans.append((doc, start, stop))
            layers.append(spans)
        cases.append(case(*layers))
    verify(sol, cases)


@check(req="R2,R4", proves="empty unions and partial evidence use the stated conventions")
def empty_and_partial_evidence(sol):
    verify(
        sol,
        [
            case([("a", 2, 2)], []),
            case([], [("b", 0, 4)], prediction="wrong"),
            case([("a", 0, 4)], []),
            case([("a", 0, 4)], [("a", 0, 3)], prediction="red red"),
            case([("a", 0, 3)], [("a", 0, 4)], prediction="red red"),
        ],
    )


@check(req="R3", proves="normalization, token multiplicity, empty strings and alias selection")
def normalized_answers(sol):
    verify(
        sol,
        [
            case(answers=("office strasse 42",), prediction="The ＯﬃＣＥ_Straße ４２"),
            case(answers=("tea milk milk", "tea pear"), prediction="milk tea tea"),
            case(answers=("pear", "tea milk"), prediction="tea"),
            case(answers=("pear", "tea milk", "plum"), prediction="tea milk jam"),
            case(answers=("",), prediction="The! An."),
            case(answers=("tea",), prediction=""),
            case(answers=("tea tea",), prediction="tea tea"),
            case(answers=("red blue", "blue red"), prediction="blue red"),
        ],
    )


@check(
    req="R3",
    proves="alphanumerics outside ASCII survive tokenization and NFKC runs before casefold",
)
def unicode_alphanumerics(sol):
    verify(
        sol,
        [
            # isalnum keeps accented, CJK, Cyrillic, Greek and non-ASCII digit characters.
            case(answers=("cafe au lait",), prediction="caf\u00e9 au lait"),
            case(answers=("caf\u00e9 au lait",), prediction="CAF\u00c9 Au Lait"),
            case(answers=("\u6771\u4eac \u30bf\u30ef\u30fc",), prediction="\u5927\u962a \u57ce"),
            case(
                answers=("\u043f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440",),
                prediction="\u041f\u0420\u0418\u0412\u0415\u0422 \u0431\u043e\u0440",
            ),
            case(answers=("\u03c3\u03bf\u03c6\u03af\u03b1 tea",), prediction="tea"),
            case(answers=("tea",), prediction="\u0663 tea"),
            # U+210C and U+1D2C have no case folding but NFKC maps them to capital H and A.
            # Only NFKC then casefold gives h and a, so a casefold first solution misses.
            case(answers=("h",), prediction="\u210c"),
            case(answers=("a tea",), prediction="\u1d2c tea"),
            case(answers=("ha h",), prediction="\u210c\u1d2c \u210c"),
        ],
    )


@check(req="R4", proves="all four labels depend on full recall and EM, independently of precision")
def four_way_labels(sol):
    verify(
        sol,
        [
            case([("a", 0, 4)], [("a", 0, stop + 1)], prediction=text)
            for stop, text in product((2, 5), ("red", "red red"))
        ],
    )


@check(req="R5", proves="different cohorts, signed deltas, ties and exact paired tails")
def paired_ablations(sol):
    cases = [case(prediction="red red", oracle="red", closed_book="red red") for _ in range(5)]
    cases += [
        case(prediction="red", oracle="blue", closed_book="red red"),
        case(prediction="red red", oracle="", closed_book="red"),
        case(prediction="red"),
        case(prediction="red", oracle="red"),
        case(prediction="red", closed_book="red"),
    ]
    verify(sol, cases)
    verify(sol, [case(prediction="red red", oracle="red") for _ in range(3)])
    verify(sol, [case(oracle="", closed_book="") for _ in range(3)])


@check(req="R6,R5", proves="empty reports and equal case weights have defined outputs")
def empty_and_macro_report(sol):
    verify(sol, [])
    verify(sol, [case([("a", 0, 1)], []), case([("a", 0, 10)], [("a", 0, 10)])])


@check(req="R1", proves="invalid offsets, span tuples and documents fail before scoring")
def span_validation(sol):
    for bad in [
        ("unknown", 0, 0),
        ("a", -1, 2),
        ("a", 3, 1),
        ("a", 0, len(DOCS["a"]) + 1),
        ("a", False, 1),
        ("a", 0, True),
        ("a", 0, 1.0),
        ("a", 1),
        ["a", 0, 1],
        (None, 0, 1),
        ([], 0, 1),
    ]:
        for field in ("gold", "retrieved"):
            item = case()
            item[field] = [bad]
            raises(ValueError, sol.evaluate, DOCS.copy(), [item])
    verify(sol, [case([("a", len(DOCS["a"]), len(DOCS["a"]))], [("a", 0, len(DOCS["a"]))])])


@check(req="R1", proves="unsorted caller-owned spans and cases are preserved")
def preserves_input(sol):
    docs = DOCS.copy()
    cases = [case([("a", 4, 5), ("a", 0, 2)], [("b", 3, 4), ("a", 0, 2)])]
    before = deepcopy(cases)
    compare(sol.evaluate(docs, cases), truth(before))
    exact_equal(cases, before)
    exact_equal(docs, DOCS)
