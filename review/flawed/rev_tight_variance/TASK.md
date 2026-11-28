# rev_tight_variance: population variance

Camp: data. Difficulty: medium. Estimated expert time: 20 minutes.

Write `variance(x)` in `solution.py`. It returns the population variance of a 1-D float64 array as a float.

* **R1 (value).** The result is the population variance within relative error 1e-16.
* **R2 (shift).** Adding 1e6 to every entry changes the result by less than 1e-6 relative.
* **R3 (degenerate).** A single entry has variance 0.0.
