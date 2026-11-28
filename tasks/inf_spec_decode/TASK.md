# inf_spec_decode: one speculative decoding step that samples exactly the target distribution

Camp: inference. Difficulty: frontier. Estimated expert time: 90 minutes.

Write `solution.py` with one function, using NumPy only. The starter is a typical first attempt and is wrong in several places.

```python
def speculative_step(target_fn, draft_fn, prefix, gamma, rng, stop_token=None) -> list
```

A cheap draft model proposes `gamma` tokens, the expensive target model scores all of them in one batched call, and a rejection rule keeps the output distributed exactly as if the target had generated every token itself. This function is one such step.

## Inputs

* `prefix`: a list of Python ints (possibly empty). It is never modified.
* `gamma`: an int, the number of draft tokens. `gamma == 0` is allowed.
* `draft_fn(context)`: `context` is a list of Python ints. Returns a 1-D float64 array `q` of length `V`, the draft probability of the next token.
* `target_fn(contexts)`: `contexts` is a list of lists of Python ints. Returns a float64 array of shape `(len(contexts), V)`; row `j` is the target probability of the next token after `contexts[j]`.
* Rows are non-negative and sum to 1 up to float rounding. `V` is the same for every call.
* `rng` has one method, `rng.random()`, which returns a Python float in `[0, 1)`. Use no other method or attribute of `rng` and no other source of randomness.
* `stop_token` is `None` or an int.

## The draw rule

`draw(w, t)` turns a weight vector `w` and a threshold `t` into a token. Let `c` be the left to right float64 cumulative sum of `w`. The token is the smallest index `i` with `c[i] > t`. If there is none, because rounding left `c[-1] <= t`, the token is the largest index with `w[i] > 0`. A token with zero weight is never returned. The result is a Python int.

## The step, in this exact order

1. **Draft.** For `i = 0 .. gamma - 1`: call `draft_fn(prefix + x[:i])` to get `q_i`, then take one `u = rng.random()` and set `x_i = draw(q_i, u)`. All `gamma` draft tokens are drawn first.
2. **Score.** Call `target_fn` exactly once, with the `gamma + 1` contexts `prefix + x[:i]` for `i = 0 .. gamma`, in that order. Row `i` is `p_i`. This call is always made: also when `gamma == 0` (one context, the prefix), also when the first draft token is about to be rejected and also when a draft token is the stop token.
3. **Verify.** For `i = 0 .. gamma - 1`, in order, take one `u = rng.random()` and accept `x_i` if and only if `u * q_i[x_i] < p_i[x_i]` (strict).
   * If `x_i` is accepted, append it to the output. If `x_i == stop_token`, return the output now: nothing is appended after the stop token and no further `rng.random()` call is made.
   * If `x_i` is rejected, let `r = max(p_i - q_i, 0)` elementwise and let `s` be the last element of the left to right cumulative sum of `r`. Take one more `u' = rng.random()`. The correction token is `draw(r, u' * s)` if `s > 0`, and `draw(p_i, u')` if `s == 0`. Append it and return. Later draft tokens are discarded.
4. **Bonus.** If all `gamma` draft tokens were accepted and the step has not returned at a stop token, take one `u = rng.random()`, append `draw(p_gamma, u)` and return.

The result is a list of Python ints of length 1 to `gamma + 1`: the accepted draft tokens, then at most one more token.

## Requirements

* **R1 (output).** The result is a list of Python ints of length 1 to `gamma + 1`, in the order of step 3 and 4. `prefix` is never modified. `gamma < 0` raises `ValueError` before `draft_fn`, `target_fn` or `rng` is used. Every context passed to `draft_fn` or `target_fn` is a separate plain list of Python ints, never the caller's `prefix` object.
* **R2 (draft).** `draft_fn` is called `gamma` times, in order, with the contexts of step 1, and nothing else is called in between. Each draft token uses exactly one draw and the draw rule: a draw exactly at a cumulative boundary picks the next token, `u = 0` never picks a leading zero-probability token, and a `u` at or above the rounded total picks the last positive token and never an out of range index.
* **R3 (batch).** `target_fn` is called exactly once per step, with exactly the contexts of step 2 as one list, whatever happens afterwards (even when the first draft token is rejected, when a stop token was drafted, or when `gamma == 0`).
* **R4 (accept).** The acceptance test is `u * q_i[x_i] < p_i[x_i]`, strict. A draft token with `q > 0` and `p = 0` is rejected for every `u`, including `u = 0`. If `p_i == q_i` for every position, every draft token is accepted for every `u` in `[0, 1)` and a bonus token follows. A token with `p >= q` is always accepted.
* **R5 (correction).** The correction comes from the residual of the rejected position `i` only, as in step 3, with the threshold `u' * s` (the residual is not renormalised before the draw). If `s == 0` (this happens through rounding, for example when `p_i` differs from `q_i` by one unit in the last place) the correction is drawn from `p_i` instead, and no division by zero occurs.
* **R6 (bonus).** The bonus token is drawn from the last row `p_gamma` with one fresh draw. After a rejection there is no bonus and the rest of the draft is dropped. With `gamma == 0` the step is one draw from `p_0`.
* **R7 (stop).** An accepted draft token equal to `stop_token` ends the step with that token as the last one: no bonus, no more draws, nothing after it. A draft token that is rejected is never special, even if it equals `stop_token`; a correction or bonus token equal to `stop_token` is simply the last token. `stop_token=None` never matches. The score call of step 2 is still made with all `gamma + 1` contexts.
* **R8 (draws).** `rng.random()` is called exactly as the steps above say, and in that order: `gamma` draft draws, then one acceptance draw per verified position up to and including the rejected or stop position, then one correction or bonus draw if the step did not end at a stop token. There is no eager, spare or repeated draw: a rejection draw is not reused for the correction.
* **R9 (exact).** The step is exact. Take the output, and continue it by sampling from `target_fn` until it has `gamma + 1` tokens: the result then has exactly the joint distribution that the target alone would give for `gamma + 1` tokens, whatever the draft distribution is. In particular a Markov target gives the joint probabilities of consecutive tokens, and the first output token is distributed as `p_0`.
