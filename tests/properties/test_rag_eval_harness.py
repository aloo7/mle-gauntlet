"""Coverage and score invariants for independently generated cases."""

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("rag_eval_harness")
endpoints = st.tuples(st.integers(0, 30), st.integers(0, 30)).map(sorted)
spans = st.lists(endpoints.map(lambda p: ("x", *p)), max_size=12)


def case(gold, retrieved, answers=("one",), baseline="one", arm=None):
    return {
        "gold": gold,
        "retrieved": retrieved,
        "answers": list(answers),
        "prediction": baseline,
        "oracle": arm,
        "closed_book": None,
    }


@given(spans, spans)
def test_interval_coverage_equals_character_sets(gold, retrieved):
    row = ref.evaluate({"x": "🧪" * 30}, [case(gold, retrieved)])["rows"][0]
    g = {i for _, start, stop in gold for i in range(start, stop)}
    r = {i for _, start, stop in retrieved for i in range(start, stop)}
    assert row["recall"] == (len(g & r) / len(g) if g else 1.0)
    assert row["precision"] == (len(g & r) / len(r) if r else 1.0)


@given(spans, spans)
def test_replaying_spans_is_idempotent(gold, retrieved):
    docs = {"x": "x" * 30}
    assert ref.evaluate(docs, [case(gold, retrieved)]) == ref.evaluate(
        docs, [case(gold[::-1] * 2, retrieved[::-1] * 2)]
    )


@given(st.lists(st.tuples(st.booleans(), st.booleans()), max_size=20))
def test_swapping_paired_arms_swaps_wins_and_losses(flags):
    def run(pairs):
        cases = [
            case([], [], baseline="one" if a else "one one", arm="one" if b else "one one")
            for a, b in pairs
        ]
        return ref.evaluate({}, cases)["ablations"]["oracle"]

    forward, backward = run(flags), run([(b, a) for a, b in flags])
    assert forward["wins"] == backward["losses"]
    assert forward["losses"] == backward["wins"]
    assert forward["p_value"] == backward["p_value"]
    assert forward["delta_em"] == -backward["delta_em"]
    assert forward["delta_f1"] == -backward["delta_f1"]
