from math import isclose

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("rag_rank_metrics")
docs = st.sampled_from(["a", "b", "c", "d", "e", "f"])


@given(st.lists(docs), st.integers(0, 10))
def test_repeated_occurrences_do_not_change_metrics(ranking, k):
    labels = {"a": 1, "c": 2, "d": 4}
    expanded = [doc for name in ranking for doc in (name, name, name)]
    assert ref.rank_metrics(ranking, labels, k) == ref.rank_metrics(expanded, labels, k)


@given(st.lists(st.integers(0, 60), min_size=1, max_size=20), st.integers(1, 30))
def test_ideal_ranking_has_unit_ndcg(grades, k):
    ordered = sorted([*grades, 1], reverse=True)
    labels = {str(i): g for i, g in enumerate(ordered)}
    assert isclose(ref.rank_metrics(list(labels), labels, k)[3], 1.0, abs_tol=1e-12)


@given(st.lists(st.lists(st.tuples(docs, st.integers(-5, 5)))), st.integers(0, 100))
def test_fusion_invariant_to_document_record_and_source_order(sources, constant):
    reversed_sources = [rows[::-1] for rows in sources[::-1]]
    assert ref.rrf(sources, constant) == ref.rrf(reversed_sources, constant)
