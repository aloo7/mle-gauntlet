# rev_loose_top_p: nucleus filtering

Camp: inference. Difficulty: medium. Estimated expert time: 20 minutes.

Write `nucleus(probs, top_p)` in `solution.py`. `probs` is a 1-D float64 array that sums to 1, and `0 < top_p <= 1`.

* **R1 (set).** Keep the smallest set of most likely tokens whose total probability is at least `top_p`. The token that crosses `top_p` is kept. Ties go to the lower index.
* **R2 (renormalise).** The kept probabilities are divided by their sum, all others are exactly 0. Tolerance: absolute 1e-12.
