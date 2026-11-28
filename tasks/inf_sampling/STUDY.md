# Study notes: inf_sampling

## The concept
A language model returns logits. Turning them into a token is a pipeline: penalise tokens already used, divide by a temperature, softmax, then cut the tail with top-k, top-p and min-p, and finally draw one token with a uniform random number. Every stage is a few lines. Every stage also has a tie, a boundary or an order that production libraries have each decided differently, and the answer changes with the decision.

## Why the naive approach fails
* **Top-k with a threshold.** Keeping `p >= kth_largest` keeps more than `k` tokens when values tie. Real logits tie often (padding, quantised heads, masked rows). The spec says exactly `k`, lower index first.
* **Top-p with `cumsum <= top_p`.** That drops the token that crosses the line, and with a small `top_p` it can drop every token. The rule is to keep a token while the sum of the tokens before it is below `top_p`.
* **Top-p before renormalising.** After top-k the row sums to less than 1 until divided. Using the old mass keeps a different set.
* **Descending order by reversing an ascending sort.** It puts the higher index first among ties, so tie handling flips.
* **Penalty per occurrence.** A token seen five times is penalised once, not five times. The sign rule matters: dividing a negative logit by a penalty above 1 makes the token more likely.
* **Temperature zero as a tiny epsilon.** `x / 1e-9` overflows or produces NaN. Zero must be an exact one-hot argmax and must skip the later filters.
* **Normalising with one global sum.** `p /= p.sum()` works on one row and silently couples rows for a batch.
* **Sampling with `searchsorted(side="left")`.** At `u` equal to a cumulative value it picks the earlier token, which is the wrong end of every boundary. At `u = 0` it can return a leading token of probability 0. With rounding, `u` can also pass the last cumulative value and index out of range.

## What each check proves
* `plain_softmax`: the easy case, a batch of rows with no filter. A single global normaliser or a wrong axis fails here.
* `extreme_logits`: `-inf` entries give exact zeros, spreads of `1e6` do not overflow, no NaN, and no floating point warning is raised.
* `temperature_zero`: exact one-hot at the lowest index of the maximum penalised logit, with ties and `-inf`, and later filters ignored.
* `top_k_ties`: exactly `k` tokens survive when several tie at the boundary, and `k <= 0` or `k >= V` disables the step.
* `top_p_crossing_token`: the crossing token is kept, the first token is always kept, and `top_p = 1` disables the step.
* `top_p_tie_order`: many-way ties on a larger vocabulary are ordered by lower index, so the kept set is a prefix of the index order inside a tie.
* `top_p_after_top_k`: the cumulative sum is taken on the renormalised row after top-k.
* `top_p_one_is_off`: at `top_p = 1` the step is skipped, so tokens too small to move the running sum survive.
* `min_p_threshold`: the comparison is `>=` against the current maximum, and `min_p = 1` keeps every tied maximum.
* `repetition_penalty`: sign rule, once per distinct token however often it repeats, applied before temperature, and the caller's arrays are left unchanged.
* `full_pipeline_random`: every stage together on random logits and random settings against an independent per-row oracle.
* `validation`: every listed bad argument raises `ValueError`, and each returned row sums to 1.
* `sample_boundaries`: inverse CDF with strict boundaries, including `u` exactly at a cumulative value and just below it.
* `sample_never_zero`: a zero-probability token is never drawn, at `u = 0`, at the top of the cdf, or when rounding leaves the total below `u`.

## Five likely questions
1. **Why must top-p keep the crossing token?** Because the goal is the smallest set whose mass reaches `top_p`. Dropping the token that makes it reach the line leaves a set whose mass is below `top_p`, and with a small `top_p` leaves nothing at all.
2. **Why does tie order matter if the probabilities are equal?** The kept set differs, so the output distribution differs, and the result must be reproducible across machines. An unstable sort or a reversed sort picks different tokens on different platforms.
3. **Why apply the penalty before temperature, and why the sign rule?** The penalty is defined on raw logits. Dividing a positive logit and multiplying a negative one both push the token down for a penalty above 1. Dividing a negative one would pull it up.
4. **Why is temperature 0 a special case and not a limit?** The limit of softmax as temperature goes to 0 is a one-hot argmax, but computing `x / 0` gives infinities and NaN. A tiny epsilon only moves the problem to overflow.
5. **Why can `u` pass the last cumulative value?** The row sums to 1 only up to rounding, so the float cumulative sum can end below a `u` very close to 1. The fallback is the largest token with positive probability, never an out of range index and never a zero-probability token.
