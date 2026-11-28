# knl_topk_throughput: exact top-k inner product search in blocks

Camp: kernel. Difficulty: hard. Estimated expert time: 50 minutes.

Write `solution.py`, using NumPy only, with one function:

```python
def topk_inner_product(
    queries: np.ndarray,      # (Q, D) float32 or float64
    corpus: np.ndarray,       # (n, D) same dtype as queries
    k: int,                   # how many neighbours per query, k >= 0
    block: int,               # corpus rows scored at a time, block >= 1
    exclude=None,             # None, or one collection of corpus indices per query
) -> tuple[np.ndarray, np.ndarray]    # indices (Q, kk) int64, scores (Q, kk) in the input dtype
```

Retrieval systems rank a huge corpus by inner product with a query vector. The full `Q x n` score matrix does
not fit, and a Python loop over the corpus is far too slow, so the corpus is scored `block` rows at a time
with one matrix product per block, and a running top-k is kept per query. The answer must be exact, with a
fully specified order, so that two correct implementations return identical arrays.

The score of query `i` against corpus row `j` is `s[i, j] = sum_d queries[i, d] * corpus[j, d]`, computed in
float64 (float32 inputs are first converted to float64). A score that is NaN (a NaN in the query or in the
corpus row, or `inf * 0`, or `inf - inf`) makes that pair *not a candidate*, exactly as if it were excluded.

## Requirements

* **R1 (order).** For each query the result lists the `kk` best candidates ordered by score, largest first,
  and among candidates whose float64 scores are exactly equal, lowest corpus index first. `kk = min(k, n)`
  is the number of columns. Which corpus rows a tie at the k-th place keeps is therefore decided: the lowest
  indices. `+inf` is the best score; `-inf` is a valid score that ranks below every finite one (and `-0.0`
  equals `0.0`). The grader tests exact ties only on data whose dot products are integers below `2**53`
  (every summation order then gives the same bits), and tests random real data only where the scores near
  any rank boundary differ by more than `1e-9` of `sum_d |queries[i, d] * corpus[j, d]|`.
* **R2 (shapes and padding).** `indices` is `int64` of shape `(Q, kk)`, `scores` has the input dtype and
  the same shape, and `scores[i, r]` is the score of `indices[i, r]`. If a query has fewer than `kk`
  candidates (exclusions, NaN scores), the missing slots are at the end of its row, with index `-1` and
  score `-inf`. `k = 0`, `n = 0` (then `kk = 0`), `Q = 0` and `D = 0` (every score is `0.0`) are all valid
  and return arrays of the right shape. `k > n` is valid and gives `n` columns.
* **R3 (NaN and infinity).** NaN scores are never returned in `indices`, in any position, and never beat or
  displace a real candidate. A query row containing NaN has no candidates, so its whole result row is
  padding. A corpus row containing NaN is never returned for any query. `inf` entries follow IEEE
  arithmetic: a corpus row `(inf, 0)` has score `inf` for the query `(1, 1)` and NaN for `(0, 1)`.
* **R4 (exclusions).** `exclude` is `None` or a `list`, `tuple` or `np.ndarray` of length `Q`. Entry `i` is
  any iterable of corpus indices (list, tuple, set, range, 1-D integer array; possibly empty; an index may
  repeat) that query `i` must not return. Excluded rows are not candidates: they are skipped before the
  top-k is taken, so later candidates move up to fill the row (the result is not the top-k with some
  entries deleted), and a row left with fewer than `kk` candidates is padded as in R2. Excluded indices
  are plain indices in `[0, n)`; a negative index is an error, not a wrap-around.
* **R5 (blocks).** The result may not depend on `block` for any `block >= 1`: a block of one row, a block
  larger than `n`, a block smaller or larger than `k`, a `block` that does not divide `n`. Ties between rows
  that fall in different blocks follow R1 as well. `block` must be an `int` (numpy integers are fine, `bool`
  is not): another type raises `TypeError`, and `block < 1` raises `ValueError`.
* **R6 (dtypes).** `queries` and `corpus` are float32 or float64 arrays of the same dtype. Ranking uses
  the float64 scores of the (possibly float32) values, never float32 arithmetic: the grader supplies float32
  rows whose true scores differ by about one float32 rounding error. Returned scores are the float64 score
  rounded once to the input dtype. Returned float64 scores must be within `1e-12 * sum_d |q_d * c_d|`
  of the exact inner product, float32 scores within `1.2e-7 * sum_d |q_d * c_d|`.
* **R7 (memory).** Peak extra memory, as measured by `tracemalloc` over the call (which sees NumPy buffers),
  must not exceed `8 * Q * (block + kk) * 8 + 2 * (Q + block) * D * 8 + 1 MiB` bytes: eight float64 buffers
  of `Q x (block + kk)`, plus float64 copies of the queries and of one block of the corpus. The grader runs
  `Q = 256`, `n = 20000`, `D = 32`, `k = 10`, `block = 500`, where the budget is about 9.8 MiB and the full
  float64 score matrix is 39 MiB. The result must still be correct.
* **R8 (speed).** On `Q = 32` queries, `n = 4000`, `D = 16`, `k = 10`, `block = 1000`, float64, the call
  must be at least 10 times faster (median of 5 timed calls, after one warm-up call) than the grader's own
  reference loop, which for each query computes `float(np.dot(q, c))` for every corpus row and sorts the
  pairs `(-score, index)` in Python. The loop is timed on the same machine in the same process.
* **R9 (inputs and outputs).** All array arguments may be non-contiguous or read-only, and neither they nor
  the `exclude` collections are modified (a `list` of lists stays as it was, in the same order). The two
  returned arrays are new, share no memory with the inputs or with each other, and are not shared between
  calls. NaN or infinities in the inputs never raise and never emit a warning.
* **R10 (errors).** `TypeError` for: `queries` or `corpus` that is not a float32 or float64 `np.ndarray`, a
  dtype mismatch between them, a `k` that is not an `int` (numpy integers fine, `bool` not), a bad `block`
  (R5), an `exclude` that is not `None`, a list, a tuple or an array, an entry that is not an iterable of
  integers (a string, an int, a float list, a list containing a `bool`). `ValueError` for: arrays that are
  not 2-D, different `D`, `k < 0`, `block < 1`, an `exclude` whose length is not `Q`, and an excluded index
  outside `[0, n)`.

## What a good solution looks like

Score one block with one matrix product, keep the best `kk` of each query row (a partition is cheaper than
a full sort, but it does not know about ties), merge them with the running list so that ties keep the lowest
index, and move on. No `Q x n` array and no Python loop over corpus rows.
