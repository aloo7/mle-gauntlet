"""Hand-derived cutoff values, Decimal discounts and a pairwise fusion oracle."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import nan

from gauntlet import Check, checker, close, exact_equal, expect, is_number, raises

CHECKS: list[Check] = []
check = checker(CHECKS)


def metrics(out):
    expect(type(out) is tuple and len(out) == 4, "expected four metrics")
    return tuple(is_number(x) for x in out)


def compare(out, want):
    close(metrics(out), tuple(map(float, want)), atol=1e-12)


def dcg(grades):
    with localcontext() as ctx:
        ctx.prec = 45
        log_two = Decimal(2).ln()
        return sum(Decimal(2**g - 1) * log_two / Decimal(i + 2).ln() for i, g in enumerate(grades))


def fusion_truth(sources, constant):
    ids = {name for rows in sources for name, _ in rows}
    totals = {}
    for name in ids:
        total = Fraction(0)
        for rows in sources:
            candidates = [s for d, s in rows if d == name]
            if candidates:
                # Count distinct documents strictly above this document's best score.
                rank = 1 + len({d for d, score in rows if score > max(candidates)})
                total += Fraction(1, constant + rank)
        totals[name] = total
    return sorted(totals.items(), key=lambda row: (-row[1], row[0]))


def fusion_compare(out, truth):
    expect(type(out) is list and len(out) == len(truth), "wrong number of fused documents")
    for row, (doc, score) in zip(out, truth, strict=True):
        expect(type(row) is tuple and len(row) == 2, "expected a document and score pair")
        exact_equal(row[0], doc)
        close(is_number(row[1]), float(score), atol=1e-12)


@check(req="R1,R3", proves="standard graded ranking produces four distinct metrics", obvious=True)
def ordinary_ranking(sol):
    got = sol.rank_metrics(["x", "a", "b", "q"], {"a": 2, "b": 1, "q": 0}, 3)
    compare(got, (1, Fraction(2, 3), Fraction(1, 2), dcg([0, 2, 1]) / dcg([2, 1])))


@check(req="R1,R2", proves="short lists still use k and a hit beyond k does not affect metrics")
def cutoff_and_short_lists(sol):
    compare(sol.rank_metrics(["a"], {"a": 1}, 4), (1, Fraction(1, 4), 1, 1))
    compare(sol.rank_metrics(["x", "a"], {"a": 1}, 1), (0, 0, 0, 0))
    compare(sol.rank_metrics(["a"], {"a": 1}, 0), (0, 0, 0, 0))


@check(req="R2", proves="duplicate non-relevant and relevant IDs consume only one rank slot")
def duplicate_slots(sol):
    got = sol.rank_metrics(("x", "x", "a", "a", "b", "x"), {"a": 1, "b": 2}, 3)
    compare(got, (1, Fraction(2, 3), Fraction(1, 2), dcg([0, 1, 2]) / dcg([2, 1])))


@check(
    req="R1,R3",
    proves="ideal sees unretrieved results, gains are exponential, grade 60 is accepted",
)
def ideal_sees_unretrieved(sol):
    got = sol.rank_metrics(["a", "b"], {"a": 2, "b": 1, "hidden": 40}, 2)
    compare(got, (Fraction(2, 3), 1, 1, dcg([2, 1]) / dcg([40, 2])))
    got = sol.rank_metrics(["a", "b"], {"a": 2, "b": 1, "hidden": 7}, 2)
    compare(got, (Fraction(2, 3), 1, 1, dcg([2, 1]) / dcg([7, 2])))
    # Grade 60 is the largest allowed grade: it must be accepted and its gain 2**60 - 1 exact.
    got = sol.rank_metrics(["b", "a"], {"a": 60, "b": 1}, 2)
    compare(got, (1, 1, 1, dcg([1, 60]) / dcg([60, 1])))


@check(
    req="R4", proves="undefined rows are excluded and empty rankings with judgments are included"
)
def macro_abstentions(sol):
    for k in (0, 2):
        compare(sol.rank_metrics(["x"], {"x": 0}, k), (nan,) * 4)

    def macro(rankings, labels, want, count, k=2):
        out = sol.macro_metrics(rankings, labels, k)
        expect(type(out) is tuple and len(out) == 2, "expected metrics and sample count")
        compare(out[0], want)
        exact_equal(out[1], count)

    macro([["a"], ["x"], []], [{"a": 1}, {"x": 0}, {"b": 2}], (0.5, 0.25, 0.5, 0.5), 2)
    macro([["a"], ["x"]], [{"a": 1}, {}], (0, 0, 0, 0), 1, k=0)
    macro([], [], (nan,) * 4, 0)
    macro([["x"], []], [{"x": 0}, {}], (nan,) * 4, 0)


@check(
    req="R5",
    proves="competition ranks skip a slot after ties and missing documents contribute zero",
)
def fusion_rank_gaps(sol):
    lists = [[("d", -1.0), ("z", 9.0), ("a", 9.0)], [("z", -2.0), ("u", 3.0)], []]
    fusion_compare(sol.rrf(lists), fusion_truth(lists, 60))
    fusion_compare(sol.rrf([]), [])
    fusion_compare(sol.rrf([[], []], 0), [])


@check(req="R5", proves="deduplication uses the highest raw score before finding competition ranks")
def fusion_best_duplicate(sol):
    lists = [[("c", -1.0), ("a", 9.0), ("c", 10.0), ("b", 10.0), ("a", -8.0)], [("a", 5.0)]]
    fusion_compare(sol.rrf(lists, 2), fusion_truth(lists, 2))
    # Repeated IDs are one document: c holds rank 1, so a is rank 2 and b rank 3, not 4 and 5.
    lists = [[("c", 10.0), ("c", 10.0), ("c", 9.5), ("a", 9.0), ("b", 5.0)], [("b", 1.0)]]
    fusion_compare(sol.rrf(lists, 2), fusion_truth(lists, 2))


@check(req="R5", proves="output order uses exact sums for true ties and near ties")
def fusion_exact_order(sol):
    mid = [(f"x{i}", 2.0) for i in range(9)]
    lists = [
        [("b", 3.0), *mid[:8], ("a", 1.0)],
        [*mid, ("a", 1.0), ("b", 1.0)],
        [*mid, ("a", 1.0), ("b", 1.0)],
        [("a", 3.0), *mid[:8], ("b", 1.0)],
    ]
    # A and B both have 1 + 3/10, but binary accumulation differs in opposite orders.
    fusion_compare(sol.rrf(lists, 0), fusion_truth(lists, 0))
    lists = [[("z", 2.0), ("a", 1.0)]]
    # The two reciprocal scores round to the same float, yet rank 1 wins.
    fusion_compare(sol.rrf(lists, 10**20), fusion_truth(lists, 10**20))


@check(req="R6", proves="invalid ranks, grades or scores fail even on empty-result paths")
def invalid_inputs(sol):
    raises(ValueError, sol.rank_metrics, [], {}, -1)
    raises(ValueError, sol.rank_metrics, [], {"a": -1}, 0)
    raises(ValueError, sol.rank_metrics, [], {"a": 61}, 0)
    raises(ValueError, sol.macro_metrics, [[]], [], 1)
    raises(ValueError, sol.macro_metrics, [], [], -1)
    # Validation covers every query, including ones whose metrics would be undefined.
    raises(ValueError, sol.macro_metrics, [["x"]], [{"x": 0}], -1)
    raises(ValueError, sol.macro_metrics, [["a"]], [{"a": -1}], 2)
    raises(ValueError, sol.macro_metrics, [["a"], ["b"]], [{"a": 1}, {"b": 61, "c": 0}], 2)
    raises(ValueError, sol.macro_metrics, [["a"], []], [{"a": 1}, {"b": 0, "c": -1}], 2)
    raises(ValueError, sol.rrf, [], -1)
    for bad in (float("nan"), float("inf"), float("-inf")):
        raises(ValueError, sol.rrf, [[("a", 1.0), ("a", bad)]])
