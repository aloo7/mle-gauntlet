# knl_logsumexp: logsumexp and log_softmax within 0.75 ulp

Camp: kernel. Difficulty: frontier. Estimated expert time: 120 minutes.

Implement two functions in `solution.py` using NumPy and the Python standard library only. The starter is a working-looking version with several numerical bugs.

```python
def logsumexp(x: np.ndarray, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> np.ndarray
def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray
```

`x` is a float32 or float64 array with at least one dimension. Entries may be any finite value, `-inf` or `+inf`, but never NaN.

## Requirements

* **R1 (value).** `logsumexp` equals `log(sum(exp(x)))` over `axis`. `log_softmax` equals `x - logsumexp(x, axis)`, mathematically.
* **R2 (range).** No overflow, underflow to the wrong value, or NaN for finite entries with magnitude up to `1e300`. The functions must not emit floating point warnings for any allowed input: they are called under `np.errstate(all="raise")`, with `under="ignore"`.
* **R3 (shape and dtype).** `axis` may be an int (negative allowed), a tuple of ints, or `None` (all axes). `keepdims` behaves as in `np.sum`. The result is always an `np.ndarray` (0-d when everything is reduced) with the dtype of the input: float32 in, float32 out. The input array is never modified.
* **R4 (accuracy).** Take the entries of `x` as exact numbers and let `r` be the exact real result. Let `ulp(r)` be `np.spacing(abs(r))` in the dtype of the input. For slices whose entries are all finite or `-inf`, with a finite maximum:
  * `log_softmax`: the error is at most `0.75 * ulp(r)` whenever `abs(r) >= 1e-280` (float64) or `abs(r) >= 1e-37` (float32). For smaller `r` a relative error of `1e-10` (float64) or an absolute error of `1e-37` (float32) is enough, down to `abs(r) = 1e-305`. This includes the tiny negative values of a dominant entry, such as `-4e-18` or `-1e-200`, which must not become `0.0`.
  * `logsumexp`: the error is at most `0.75 * ulp(r) + 1e-26 * (1 + abs(max(x)))`, where the maximum is taken over the slice. There is no exemption for results near zero: for `x = log_softmax(z)` the exact result is around `1e-17`, and it must be right to about nine digits.
  * When the dominant entry of a slice is exactly `0.0`, the second term of the `logsumexp` bound is dropped for `r >= 1e-280`.
* **R5 (infinities).** A slice of `-inf` only: `logsumexp` is `-inf`, and `log_softmax` is `-inf` everywhere in the slice. A `-inf` entry in a slice with a finite maximum gets `log_softmax = -inf` and does not affect the others. A slice with `n >= 1` entries equal to `+inf`: `logsumexp` is `+inf`, each `+inf` entry has `log_softmax = -log(n)` within relative error `1e-12`, and every other entry is `-inf`.
* **R6 (empty).** `logsumexp` over an empty axis is `-inf`, as for the sum of no terms. `log_softmax` of an array with size 0 is an empty array with the same shape.
* **R7 (speed).** On a float64 array of shape `(10, 4000)` and `axis=1`, the median time of each function is at most 1000 times the median time of `m = x.max(axis=1, keepdims=True); m[:, 0] + np.log(np.exp(x - m).sum(axis=1))` measured on the same machine. A loop over the entries with arbitrary precision arithmetic does not fit into that budget.
