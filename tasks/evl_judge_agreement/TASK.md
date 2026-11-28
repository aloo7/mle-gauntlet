# evl_judge_agreement: ordinal agreement and paired position bias

Camp: evaluation. Difficulty: hard. Estimated expert time: 45 minutes.

Implement these functions in `solution.py` using the standard library.

```python
def cohen_kappa(a: Sequence[int], b: Sequence[int], levels: int, *,
                weighted: bool = False) -> float
def swap_test(ab: Sequence[int], ba: Sequence[int]) -> tuple[
    tuple[int, int, int, int, int, int], float, float, float, float
]
```

Inputs are lists or tuples of integers. Outputs are real scalars and plain tuples. Except for the binomial p-value and exact counts, compare scalars with absolute tolerance 1e-12.

* **R1 (agreement).** Labels range from 0 to levels-1. Compute Cohen's kappa as one minus observed disagreement divided by expected disagreement. Observed disagreement is the mean cost over matched labels. Expected disagreement is the mean cost from independent draws from the two separate empirical label distributions. Unweighted cost is 0 for equal labels and 1 otherwise.
* **R2 (ordinal costs).** With `weighted=True`, use squared distance between the original integer labels as disagreement cost. Keep the ordinal distances across unused labels. Dividing all costs by the same positive constant does not change the answer. For either metric, if expected disagreement is zero return exactly 1.0, including when levels = 1.
* **R3 (swap accounting).** Each example is judged with A first (ab) and with B first (ba). In either orientation, 1 means first wins, -1 means second wins, and 0 means a tie. Return `(counts, a_win_rate, low, high, p)`. The six integer counts are in this order: A wins both, B wins both, both tie, exactly one ties, first wins both, second wins both. Every example appears exactly once.
* **R4 (position test).** Use only the first-wins-both and second-wins-both counts as votes. For f first votes and s second votes, return the exact two-sided fair-coin binomial p-value `min(1, 2 * sum(C(f+s,i), i=0..min(f,s)) / 2**(f+s))`. Zero votes give 1. For nonzero true p-values match within relative error 1e-12 and zero absolute error, comparing to the correctly rounded float64 probability.
* **R5 (corrected win rate).** Translate each orientation's verdict into A credit: 1 for A, 0 for B, and 0.5 for a tie. Average the two credits for each example and then average over all examples. Positional switches and double ties give 0.5. When exactly one verdict is a tie the example gives 0.75 if the other verdict favors A or 0.25 if it favors B.
* **R6 (interval).** Report the two-sided Wilson score interval with z = 1.959963984540054 for the corrected win rate w. Use the number of examples n, including ties, as the sample size and allow fractional credit. The center is `(w + z*z/(2*n)) / (1 + z*z/n)`, and the radius is `z*sqrt((w*(1-w)+z*z/(4*n))/n) / (1 + z*z/n)`. Return center minus and plus radius as low and high. This defines a descriptive interval for the fractional scores.
* **R7 (errors).** Raise ValueError for mismatched or zero lengths in either function, nonpositive levels, out-of-range labels, or swap verdicts outside {-1, 0, 1}.
