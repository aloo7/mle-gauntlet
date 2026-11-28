"""Recompute live corpus statistics and BM25 from scratch using Decimal."""

from decimal import Decimal, localcontext

from gauntlet import Check, checker, close, exact_equal, expect, is_number, median_time, raises, rng

CHECKS: list[Check] = []
check = checker(CHECKS)


def model(sol, corpus, **kwargs):
    index = sol.BM25(**kwargs)
    for doc, tokens in corpus.items():
        index.add(doc, tokens)
    return index


def truth(corpus, query, k1=1.2, b=0.75):
    if not any(corpus.values()):
        return {}
    with localcontext() as ctx:
        ctx.prec = 45
        n = len(corpus)
        a, blend = Decimal(str(k1)), Decimal(str(b))
        avg = Decimal(sum(len(tokens) for tokens in corpus.values())) / n
        half = Decimal("0.5")
        output = {}
        for doc, tokens in corpus.items():
            score = Decimal(0)
            for term in query:
                tf = tokens.count(term)
                if tf:
                    df = sum(term in row for row in corpus.values())
                    idf = (1 + (n - df + half) / (df + half)).ln()
                    saturation = tf * (a + 1) / (tf + a * (1 - blend + blend * len(tokens) / avg))
                    score += idf * saturation
            if score:
                output[doc] = score
        return output


def scores(got, want):
    expect(type(got) is dict, "expected score dictionary")
    exact_equal(sorted(got), sorted(want))
    for name, value in want.items():
        close(is_number(got[name]), float(value), rtol=1e-12, atol=1e-12, name=name)


def ranked(got, want):
    expect(type(got) is list and len(got) == len(want), "wrong number of search results")
    for row, (name, value) in zip(got, want, strict=True):
        expect(type(row) is tuple and len(row) == 2, "expected a document and score tuple")
        exact_equal(row[0], name)
        close(is_number(row[1]), float(value), rtol=1e-12, atol=1e-12, name=name)


def search_truth(corpus, query, k, **params):
    return sorted(truth(corpus, query, **params).items(), key=lambda row: (-row[1], row[0]))[:k]


@check(
    req="R1",
    proves="Lucene idf and term saturation match independently recomputed scores",
    obvious=True,
)
def ordinary_score(sol):
    corpus = {
        "a": ["term", "term", "common"],
        "b": ["term", "common", "b"],
        "c": ["common", "c", "z"],
    }
    index = model(sol, corpus)
    for query in (["term"], ["common"]):
        scores(index.score(query), truth(corpus, query))


@check(req="R2", proves="query term multiplicities weight the score and unseen terms do not")
def repeated_query_terms(sol):
    corpus = {"a": ["t", "t", "x"], "b": ["t"], "c": ["x", "y", "z"]}
    index = model(sol, corpus)
    query = ("t", "x", "t", "missing", "t")
    scores(index.score(query), truth(corpus, query))
    ranked(index.search(query, 2), search_truth(corpus, query, 2))


@check(req="R2", proves="terms are literal and nonmatching documents receive no score")
def literal_and_unseen(sol):
    corpus = {"upper": ["Fox", "rare", "Fox"], "lower": ["fox"], "space": [" fox "], "empty": []}
    index = model(sol, corpus)
    for query in (["Fox", "missing"], ["fox"], [" fox "], [], ["missing"]):
        scores(index.score(query), truth(corpus, query))
        ranked(index.search(query), search_truth(corpus, query, 10))


@check(req="R3", proves="adding empty and nonempty documents updates all normalizers")
def length_and_empty_documents(sol):
    corpus = {"one": ["t"], "long": ["t", "t", "a", "b", "c", "d"], "none": ["x", "y"]}
    index = model(sol, corpus)
    query = ["t"]
    for name, tokens in (("empty", []), ("longer", ["y"] * 9), ("match", ["t", "t", "t"])):
        index.add(name, tokens)
        corpus[name] = tokens
        scores(index.score(query), truth(corpus, query))


@check(
    req="R3",
    proves="removing long and matching documents changes token totals and document frequencies",
)
def removal_updates(sol):
    corpus = {"a": ["t", "x"], "b": ["x"] * 5, "c": ["t", "z"] * 5, "d": ["z"]}
    index = model(sol, corpus)
    query = ["t", "x", "z"]
    for doc in ("c", "b", "a"):
        index.remove(doc)
        del corpus[doc]
        scores(index.score(query), truth(corpus, query))
        ranked(index.search(query, 3), search_truth(corpus, query, 3))


@check(req="R2,R3", proves="empty corpora, zero total length and re-added IDs have clean semantics")
def empty_and_reuse(sol):
    index = sol.BM25()
    scores(index.score(["a"]), {})
    index.add("empty", [])
    scores(index.score(["a"]), {})
    index.add("id", ["a", "a"])
    index.remove("id")
    scores(index.score(["a"]), {})
    index.remove("empty")
    scores(index.score(["a"]), {})
    index.add("id", ["b"])
    scores(index.score(["b", "a"]), truth({"id": ["b"]}, ["b", "a"]))


@check(req="R1", proves="valid endpoint values for saturation and length normalization are honored")
def parameter_edges(sol):
    corpus = {"a": ["t", "t", "x"], "b": ["t"], "c": ["x", "x", "y", "z"]}
    for params in ({"k1": 0, "b": 1}, {"k1": 100, "b": 1}, {"k1": 2.4, "b": 0}):
        index = model(sol, corpus, **params)
        scores(index.score(["t", "x"]), truth(corpus, ["t", "x"], **params))


@check(req="R4", proves="top-k counts, zero cutoff, default cutoff and lexical ties are exact")
def top_k_order(sol):
    corpus = {f"d{i:02}": ["tie"] for i in reversed(range(13))}
    index = model(sol, corpus)
    for k in (0, 3, 15):
        ranked(index.search(["tie"], k), search_truth(corpus, ["tie"], k))
    ranked(index.search(["tie"]), search_truth(corpus, ["tie"], 10))


@check(req="R5", proves="invalid operations fail with the specified exceptions and preserve state")
def validation_and_atomicity(sol):
    for k1, b in ((-1, 0), (101, 0), (float("inf"), 0), (1, -0.1), (1, 1.1), (1, float("nan"))):
        raises(ValueError, sol.BM25, k1=k1, b=b)
    corpus = {"x": ["red"], "y": ["red", "red"]}
    index = model(sol, corpus)
    raises(ValueError, index.add, "x", ["blue"])
    raises(KeyError, index.remove, "missing")
    raises(ValueError, index.search, [], -1)
    scores(index.score(["red", "blue"]), truth(corpus, ["red", "blue"]))


@check(req="R6", proves="sparse top-k comfortably outruns a scan of all document dictionaries")
def sparse_search_speed(sol):
    n = 12_000
    corpus = {str(i): ("shared", f"rare{i}") for i in range(n)}
    dictionaries = [dict.fromkeys(tokens, 1) for tokens in corpus.values()]
    index = model(sol, corpus)
    selection = rng(721).choice(n, size=24, replace=False)
    queries = [(f"rare{i}",) for i in selection]
    # All documents have the same length and each rare term occurs in just one document.
    with localcontext() as ctx:
        ctx.prec = 40
        rare_idf = (1 + (Decimal(n) - Decimal("0.5")) / Decimal("1.5")).ln()
    for i, query in zip(selection, queries, strict=True):
        ranked(index.search(query, 8), [(str(i), rare_idf)])

    def search_batch():
        for query in queries:
            index.search(query, 8)

    def scan_batch():
        matches = 0
        for (term,) in queries:
            for doc in dictionaries:
                if doc.get(term):
                    matches += 1
        return matches

    baseline = median_time(scan_batch, repeats=3, warmup=1)
    elapsed = median_time(search_batch, repeats=3, warmup=1)
    expect(elapsed <= baseline / 5, f"sparse search {elapsed:.6f}s, scan {baseline:.6f}s")
