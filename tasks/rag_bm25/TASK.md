# rag_bm25: incremental BM25 with sparse top-k search

Camp: retrieval. Difficulty: hard. Estimated expert time: 50 minutes.

Implement this class in `solution.py` using the standard library.

```python
class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None
    def add(self, doc_id: str, tokens: Sequence[str]) -> None
    def remove(self, doc_id: str) -> None
    def score(self, query: Sequence[str]) -> dict[str, float]
    def search(self, query: Sequence[str], k: int = 10) -> list[tuple[str, float]]
```

Document IDs and tokens are strings, compared literally and case-sensitively. Token sequences may contain duplicates. Scores are real numbers and must agree within relative error 1e-12 plus absolute error 1e-12. Search returns a plain list of plain pairs with exact document IDs in the required order. Scoring returns a plain dictionary.

* **R1 (score).** For each query term present in a document, let tf be its frequency in that document and df the number of live documents containing it. Let N be the live document count, dl the document's token count and avgdl the mean token count across all live documents. Its contribution is `log(1 + (N - df + 0.5)/(df + 0.5)) * tf*(k1 + 1) / (tf + k1*(1 - b + b*dl/avgdl))`. Sum contributions across the query. Endpoints k1=0, b=0 and b=1 are valid.
* **R2 (query frequency).** A term that appears q times in the query contributes q times. Unseen terms contribute nothing. Return scores for matching documents only. An empty query, entirely unseen query, or corpus with only empty documents gives an empty dictionary.
* **R3 (updates).** Add and remove update document frequencies, token frequencies, N, and avgdl for the next call. Empty documents contribute to N and avgdl with length zero. After the last removal the state behaves like a new index. A removed ID can be added again with different content.
* **R4 (top-k).** Return up to k matching documents sorted by score descending. For equal scores, use lexicographically ascending document ID. With k=0 or no matches, return an empty list. In successful searches use the same scores as `score`.
* **R5 (errors).** Raise ValueError unless `0 <= k1 <= 100` and `0 <= b <= 1`, including nonfinite parameters. Raise ValueError for duplicate live IDs on add or negative k on search, and KeyError for removing an unknown ID. Failed updates leave the index unchanged.
* **R6 (sparse throughput).** On a corpus of 12,000 two-token documents with a shared token and a unique token each, run 24 separate single-term top-8 searches for distinct unique tokens. Excluding construction, the median of three runs after one warmup must take at most one fifth of the corresponding median for a Python scan that tests membership for each token in every document dictionary using `dict.get`. Query inputs are prepared before timing. An inverted index is one way to meet this requirement.
