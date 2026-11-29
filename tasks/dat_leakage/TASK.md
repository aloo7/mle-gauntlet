# dat_leakage: audit a train/test split for leakage

Camp: data. Difficulty: frontier. Estimated expert time: 100 minutes.

Implement in `solution.py` using the Python standard library.

```python
from fractions import Fraction


def audit_leakage(
    train: list[dict],
    test: list[dict],
    *,
    numeric: tuple[str, ...] = (),
    categorical: tuple[str, ...] = (),
    shingle_size: int = 3,
    similarity: Fraction = Fraction(4, 5),
    target_auc: Fraction = Fraction(9, 10),
) -> dict: ...
```

Every row has `text` (str), `keys` (dict mapping namespaces to a str or None), `time` (int or None), and `features` (dict). Train rows also have `target` (int 0 or 1) and `fold` (int; any fold labels are allowed). Configured numeric features contain ints, finite floats, or None. Configured categorical features contain strings or None. An omitted feature is missing, just like None. Feature names are unique across the two configured tuples. Assume inputs obey these types, `shingle_size >= 1`, `0 < similarity <= 1`, and `1/2 < target_auc <= 1`. Either split can be empty. Ignore other row keys, including any target or fold keys on test rows.

* **R1 (exact text).** Normalize text by NFKC, then Unicode casefold, then join whitespace-separated runs with a single ASCII space using Python's `str.split()`. Emit every cross-split pair of row indices with equal normalized text, including empty text. Indices are zero-based within each split.
* **R2 (near text).** Form sets of all contiguous, overlapping character shingles of the specified length from normalized text, including internal spaces. Text shorter than that length has no shingles. For each non-exact cross-split pair with nonempty shingle union, emit its Jaccard score `|intersection| / |union|` if it is at least `similarity`. Compute the score and boundary comparison exactly as rational numbers.
* **R3 (connected groups).** Rows from both splits are vertices. Add an undirected edge whenever two rows share the same non-None key value in the same namespace. Empty strings are valid key values. Emit one pair of index tuples per connected component that touches both splits, including same-split and transitive links. A key value in different namespaces creates no edge.
* **R4 (time).** Among test rows with a known time, find the earliest. Emit the indices of train rows with known times at or after that time. When all test times are missing or test is empty, emit no indices.
* **R5 (numeric and missingness AUC).** Use only train rows. For each numeric feature, score nonmissing rows by the feature's value using mode `numeric`. For each configured feature of either kind, also score every train row by its missingness indicator (1 if missing, 0 if observed) using mode `missing`. For scored positive/negative pairs, give one point when the positive score is greater, half when tied, zero otherwise. AUC is points divided by the number of pairs. An AUC with no pairs is undefined and never flagged. For all modes, flag when `max(auc, 1 - auc) >= target_auc`, and report the original, unoriented AUC. Use exact rational scores and comparisons.
* **R6 (categorical AUC).** For each categorical feature, encode each row with the mean target for its feature value using rows strictly outside its fold. Missing is a category. If a value is unseen outside the fold, use the overall target mean outside the fold, or `1/2` when no rows remain. Compare positive/negative encoded scores only within each fold. Pool the points and pair counts across folds before dividing, then apply R5's flag rule with mode `categorical`. Categories unique to individual rows must therefore produce no categorical flag even when fold target prevalences differ.
* **R7 (report).** Return exactly these keys in any order. List entries are in lexicographic order. Within each group the indices are ascending. Use plain dict, list, tuple, str, int and `Fraction` values as below. Return empty lists for categories with no findings. Preserve all input data.

```text
{
  "exact": [(train_index, test_index), ...],
  "near": [(train_index, test_index, Fraction), ...],
  "groups": [(tuple_of_train_indices, tuple_of_test_indices), ...],
  "temporal": [train_index, ...],
  "targets": [(feature_name, mode, Fraction), ...]
}
```
