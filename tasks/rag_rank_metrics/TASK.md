# rag_rank_metrics: cutoff metrics and reciprocal rank fusion

Camp: retrieval. Difficulty: hard. Estimated expert time: 45 minutes.

Implement these functions in `solution.py` using the standard library.

```python
def rank_metrics(ranking: Sequence[str], relevance: Mapping[str, int], k: int
                 ) -> tuple[float, float, float, float]
def macro_metrics(rankings: Sequence[Sequence[str]], relevances: Sequence[Mapping[str, int]],
                  k: int) -> tuple[tuple[float, float, float, float], int]
def rrf(rankings: Sequence[Sequence[tuple[str, float]]], rank_constant: int = 60
       ) -> list[tuple[str, float]]
```

Document IDs are strings. Use plain tuples for metric outputs and a plain list of two-element tuples for fusion. Numeric metrics and fusion scores must match within absolute error 1e-12. Counts and document order must agree exactly.

* **R1 (binary metrics).** Return metrics in the order recall, precision, reciprocal rank, nDCG. Relevance grades are integers from 0 to 60, and missing IDs have grade 0. A grade above 0 is relevant. Recall is hits in the cutoff divided by the total number of relevant IDs. Precision is hits divided by k even if fewer than k documents are available. Reciprocal rank is the reciprocal of the first relevant rank within the cutoff, or zero if absent.
* **R2 (cutoff and duplicates).** Preserve the first occurrence of each ranked ID and remove its later occurrences before taking the first k distinct IDs. Rank starts at 1. When a query has at least one relevant ID and k is zero, all four metrics are zero.
* **R3 (nDCG).** DCG sums `(2**grade - 1) / log2(rank + 1)` through the cutoff. Normalize using the ideal top k grades from the entire relevance mapping, including documents the ranking never retrieved.
* **R4 (macro).** If a query has zero relevant documents, return four NaNs, including at k=0. Exclude these queries from the macro mean. A query with relevant documents and an empty ranking still contributes four zeros. Return the four equal-weight macro averages and the number of included queries. With none included, return four NaNs and count 0.
* **R5 (fusion).** Each scored input list may be unsorted. Within a list, retain only the maximum score per ID, then rank by decreasing score. Tied scores share competition rank, so scores `[9, 9, 4]` have ranks `[1, 1, 3]`. A document contributes `1 / (rank_constant + rank)` per list where present, and zero for other lists. Return all documents that appear, sorted by exact rational total descending and then by ID ascending for exactly equal totals. This applies even if distinct exact totals round to the same float. Returned scores can be floating-point approximations. An empty input or input consisting of only empty lists returns an empty list.
* **R6 (errors).** Raise ValueError for negative k, negative rank_constant, unequal macro input lengths, relevance grades outside [0,60], or nonfinite fusion scores. Validate the argument ranges even when the requested result would be empty. Integers k and rank_constant may be zero.
