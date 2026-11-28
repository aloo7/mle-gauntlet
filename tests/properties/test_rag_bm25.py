from collections import Counter
from math import isclose, log1p

from _support import reference
from hypothesis import given
from hypothesis import strategies as st

ref = reference("rag_bm25")
words = st.sampled_from(["a", "b", "c", "z"])
token_lists = st.lists(words, max_size=10)
corpora = st.lists(token_lists, max_size=12)


def build(rows):
    index = ref.BM25()
    for i, row in enumerate(rows):
        index.add(str(i), row)
    return index


@given(corpora, token_lists)
def test_scores_agree_with_direct_scan(rows, query):
    index = build(rows)
    got = index.score(query)
    n = len(rows)
    total = sum(map(len, rows))
    expected = {}
    for i, row in enumerate(rows):
        terms = Counter(row)
        parts = []
        for term in query:
            if term in terms:
                tf = terms[term]
                df = sum(term in other for other in rows)
                idf = log1p((n - df + 0.5) / (df + 0.5))
                parts.append(idf * 2.2 * tf / (tf + 0.3 + 0.9 * len(row) * n / total))
        if parts:
            expected[str(i)] = sum(parts)
    assert got.keys() == expected.keys()
    assert all(isclose(got[key], expected[key], rel_tol=1e-12, abs_tol=1e-12) for key in expected)


@given(corpora, token_lists, token_lists)
def test_add_remove_round_trip(rows, query, transient):
    index = build(rows)
    before = index.score(query)
    index.add("temporary", transient)
    index.remove("temporary")
    assert index.score(query) == before


@given(corpora, token_lists, st.integers(1, 5))
def test_repeating_query_multiplies_scores(rows, query, repeats):
    index = build(rows)
    single = index.score(query)
    repeated = index.score(query * repeats)
    assert single.keys() == repeated.keys()
    assert all(
        isclose(repeated[doc], value * repeats, abs_tol=1e-12) for doc, value in single.items()
    )
