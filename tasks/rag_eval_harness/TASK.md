# rag_eval_harness: attribute retrieval and answer failures

Camp: retrieval. Difficulty: frontier. Estimated expert time: 90 minutes.

Implement the following in `solution.py` using the Python standard library.

```python
Span = tuple[str, int, int]


def evaluate(documents: dict[str, str], cases: list[dict]) -> dict: ...
```

Each case has exactly the following keys. The list can be empty.

| Key | Value |
|---|---|
| `gold`, `retrieved` | Lists of spans `(document_id, start, stop)` |
| `answers` | Nonempty list of acceptable answer strings |
| `prediction` | Answer string with retrieved context |
| `oracle` | Answer string with gold context, or `None` if unrun |
| `closed_book` | Answer string without context, or `None` if unrun |

* **R1 (validation).** Spans are half-open Python Unicode code point offsets in the original document. Both offsets must be plain integers, with `0 <= start <= stop <= len(document)`. Raise `ValueError` for an invalid span tuple, unknown document, or invalid offset, even for zero-length spans or a case whose ablations are unrun. All other input fields can be assumed valid. Do not mutate any input.
* **R2 (coverage).** Report `recall = shared / gold_size` and `precision = shared / retrieved_size` per case. Sizes are the cardinalities of the unions of their character positions keyed by document ID. Shared means the size of the intersection of those unions. Overlaps, duplicates, nested spans and adjacent endpoints must not inflate counts. A zero denominator yields `1.0`. Zero-length spans add no coverage.
* **R3 (answers).** Apply NFKC, then Unicode casefold. Split into runs of characters for which Python `str.isalnum()` is true, then remove tokens exactly equal to `a`, `an`, or `the`. EM is `1.0` if the resulting token sequence equals any reference sequence and `0.0` otherwise. Compute token F1 with multiset intersection, as twice the shared token count divided by the sum of token counts. Two empty sequences have F1 `1.0`. Report the maximum F1 across references, independently of EM.
* **R4 (attribution).** Evidence is sufficient when the entire gold union is covered, including vacuously for empty gold. With sufficient evidence, label an EM-correct answer `both_fine` and an EM-incorrect answer `generation_miss`. With insufficient evidence, label a correct answer `right_without_evidence` and an incorrect answer `retrieval_miss`. Use EM even when F1 is positive. Precision does not affect this label.
* **R5 (ablation).** Compare each arm against the baseline prediction on its own subset of cases where the arm is a string, including the empty string. Return `n`, mean arm-minus-baseline `delta_em` and `delta_f1`, and EM `wins` (arm alone correct) and `losses` (baseline alone correct). Return the two-sided exact paired sign-test `p_value`: for `d = wins + losses`, take `min(1, 2 * sum(comb(d, k) for k in 0..min(wins, losses)) / 2**d)`. Ties are excluded from this test and included in the means. Empty cohorts have zero counts, zero deltas, and p-value one.
* **R6 (report).** Return exactly the structure below using plain dicts, lists, strings, floats for scores, and ints for counts. Rows are in input order. Means average rows with equal weight and are all `0.0` for no rows. All scores must be within absolute error `1e-12` of the mathematical result.

```text
{
  "rows": [{"recall": float, "precision": float, "em": float, "f1": float, "label": str}, ...],
  "means": {"recall": float, "precision": float, "em": float, "f1": float},
  "ablations": {
    "oracle": {"n": int, "delta_em": float, "delta_f1": float, "wins": int, "losses": int,
               "p_value": float},
    "closed_book": {same keys and types}
  }
}
```
