# inf_sampling: temperature, top-k, top-p, min-p and repetition penalty, then inverse-CDF sampling

Camp: inference. Difficulty: hard. Estimated expert time: 60 minutes.

Implement two functions in `solution.py` using NumPy only. The starter is a typical first attempt and is wrong in several places.

```python
def filtered_probs(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0,
                   repetition_penalty=1.0, prev_tokens=None) -> np.ndarray
def sample(probs, u) -> np.ndarray
```

`logits` is a `(B, V)` array of float64. Entries are finite with magnitude at most `1e6`, or `-inf` (a token that is not allowed). They are never NaN and never `+inf`. `temperature` is `0` or in `[1e-3, 1e3]`. `repetition_penalty` is in `[0.1, 10]`. `prev_tokens` is `None` or a sequence of `B` sequences of ints (the tokens each row has produced so far, possibly empty, possibly with repeats).

## The pipeline, in this exact order

Work per row, in float64. Each step uses the output of the previous one.

1. **Penalty.** For every *distinct* token id `t` in `prev_tokens[row]`: if `x[t] > 0` then `x[t] = x[t] / repetition_penalty`, else `x[t] = x[t] * repetition_penalty` (zero stays zero, `-inf` stays `-inf`).
2. **Temperature.** If `temperature == 0`, return the one-hot row at the index of the largest penalised logit (the lowest index among ties) and stop: no later step applies. Otherwise `x = x / temperature`.
3. **Softmax**, stabilised by subtracting the row maximum: `p = exp(x - max) / sum(exp(x - max))`. A `-inf` logit has probability exactly 0.
4. **Top-k.** If `0 < top_k < V`, keep exactly the `top_k` tokens with the largest `p`, breaking ties by the lower index, set the others to 0 and divide the row by its new sum. Otherwise skip the step.
5. **Top-p.** If `top_p < 1`, order the tokens by `p` descending (ties: lower index first), and keep a token when the sum of the probabilities of the tokens before it in that order is `< top_p`. The token whose probability makes the running sum reach or pass `top_p` (the crossing token) is therefore kept, and the first token is always kept. Set the others to 0 and divide by the new sum. The running sum is the plain left to right float64 cumulative sum of the current (already renormalised) row.
6. **Min-p.** If `min_p > 0`, keep the tokens with `p >= min_p * max(p)` (compare against the current row), set the others to 0 and divide by the new sum. `min_p = 1` keeps every token tied for the maximum.

The result is a new `(B, V)` float64 array. Tokens with probability 0 after step 3 stay 0 in every later step.

## `sample`

`sample(probs, u)` takes a `(B, V)` array of probabilities (non-negative, each row summing to 1 up to float rounding, at least one positive entry) and a `(B,)` array `u` of uniform draws in `[0, 1)`, and returns a `(B,)` int64 array of token ids by inverse CDF: with `c` the left to right float64 cumulative sum of the row, the token is the smallest index `i` with `c[i] > u`. If no such index exists because rounding left `c[-1] <= u`, the token is the largest index whose probability is positive.

## Requirements

* **R1 (values).** With the filters off, `filtered_probs` returns the stable softmax of `logits / temperature`, and in general every returned probability matches the pipeline above to relative error `1e-12` plus absolute error `1e-15`. No floating point warning may be raised for allowed inputs: the functions are called under `np.errstate(all="raise", under="ignore")`. `-inf` logits get probability 0 and never produce NaN, including rows where they are the majority, and logits as large as `1e6` apart do not overflow.
* **R2 (temperature zero).** `temperature == 0` gives an exact one-hot (a `1.0` and zeros) at the lowest index of the maximum penalised logit, with ties and with `-inf` entries present. It does not divide by zero and ignores top-k, top-p and min-p.
* **R3 (top-k).** `top_k <= 0` and `top_k >= V` disable the step. Otherwise exactly `top_k` tokens survive when that many have positive probability, chosen as described, even when several tokens tie at the boundary.
* **R4 (top-p).** As in step 5: the crossing token is kept, ties are ordered by lower index, `top_p = 1` disables the step, and the sum it uses is the one after top-k has been applied and the row renormalised.
* **R5 (min-p).** As in step 6, with the comparison `>=` and the maximum taken after top-k and top-p.
* **R6 (repetition penalty).** As in step 1, applied before temperature, each distinct previous token once however often it repeats, with the sign rule, and with `repetition_penalty < 1` raising the probability of previous tokens. The caller's `logits` array and `prev_tokens` are never modified.
* **R7 (validation).** `filtered_probs` raises `ValueError` for: a `logits` array that is not 2-D, a negative `temperature`, `top_p <= 0` or `top_p > 1`, `min_p` outside `[0, 1]`, `repetition_penalty <= 0`, `prev_tokens` whose length is not `B`, a previous token id outside `[0, V)`, and any row whose logits are all `-inf`. Every returned row sums to 1 within `1e-12`. `sample` raises `ValueError` for a `u` that is not of shape `(B,)` or has a value outside `[0, 1)`, and for a row of `probs` with no positive entry.
* **R8 (sampling).** `sample` follows the inverse-CDF rule above for every `u`: exactly at a cumulative boundary the next token is chosen, `u = 0` never returns a leading zero-probability token, a zero-probability token is never returned anywhere in the row, and a `u` at or above the rounded total returns the last positive token and never an out of range index.
