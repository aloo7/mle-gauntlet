# evl_pass_at_k: unbiased pass@k and paired inference

Camp: evaluation. Difficulty: hard. Estimated expert time: 45 minutes.

Implement these functions in `solution.py` using the standard library and NumPy.

```python
def pass_at_k(n: int, c: int, k: int) -> float
def mean_pass_at_k(problems: Sequence[tuple[int, int]], k: int) -> float
def paired_bootstrap(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]],
                     k: int, *, seed: int | Sequence[int], replicates: int = 2000,
                     confidence: float = 0.95) -> tuple[float, float, float, float]
```

Counts and k are integers. Each pair is (attempts, correct attempts). Sequences may be lists or tuples. Scalar outputs are real numbers and must be within absolute error 1e-12. Exact endpoint values 0 and 1 for pass_at_k must be returned exactly.

* **R1 (sampling).** Return the probability of at least one correct result when choosing k of n distinct attempts uniformly. This is `1 - C(n-c,k)/C(n,k)`, including an exact 1 if `k > n-c` and an exact 0 if `c == 0` or `k == 0`. Support `0 <= n <= 1_000_000`, including n = 0.
* **R2 (validation).** Raise ValueError for any count with n outside that range, c outside [0,n], or k outside [0,n]. Raise ValueError for empty problem sequences, unequal paired lengths, nonpositive integer replicate counts, or confidence outside (0,1), including NaN. Validate every pair even if a shortcut would determine the result. Seeds are valid nonnegative integers or nonempty sequences of them.
* **R3 (aggregation).** Average the individual problem scores with equal weight, regardless of the number of attempts. In paired inference the observed difference d is mean A minus mean B, pairing by supplied order.
* **R4 (bootstrap).** To get B replicate differences, create a fresh `np.random.default_rng(seed)` and make one call to `rng.integers(0, m, size=(replicates, m))`, with the default dtype, for m problems. Use every row of indices for both models, taking the mean of the indexed per-problem differences. Return `(d, low, high, p)` as a tuple. Sort the replicate differences. For quantile q use linear interpolation at index `(B-1)*q` between adjacent sorted values. Use q = (1-confidence)/2 and 1-q. Include B = 1. Identical calls must give the same result.
* **R5 (p-value).** Center each bootstrap difference d* by subtracting d. The two-sided p-value is `(1 + count(abs(d* - d) + 1e-12 >= abs(d))) / (B + 1)`. The comparison cushion is part of the definition. The interval uses the original differences, including any ties.
* **R6 (coverage).** For batches of 32 independent problems where paired differences are independently +1 or -1 with equal probability, the 95% interval should contain zero in at least 95 of 128 independently sampled batches, using 511 replicates per batch. This is a check of population coverage for the stated bootstrap algorithm.
