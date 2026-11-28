# Study notes: knl_logsumexp

## The concept
`log(sum(exp(x)))` appears in every softmax, every CTC loss and every mixture model. Computed as written it overflows at about `x = 710` (float64) or `x = 89` (float32). The usual fix subtracts the maximum first: `m + log(sum(exp(x - m)))`. That fixes overflow and nothing else.

## Why the naive approach fails
After subtracting the maximum, the sum is `1 + t`, where `t` is the total of every other term. If the model is confident, `t` might be `4e-18`. Floating point numbers near 1 are spaced `2e-16` apart, so `1 + 4e-18` is stored as exactly `1`, and the log is exactly `0`. The loss of a confident correct prediction, and the gradient signal in it, becomes zero.

The fix is to never form `1 + t`. Remove one copy of the maximum, sum the rest into `t`, and call `log1p(t)`, which is accurate for tiny `t`. For `log_softmax`, also keep the order `(x_i - m) - log1p(t)`. Subtracting a finished `logsumexp` adds `m` first, and adding `m = 64` to `4e-18` rounds it away again.

## What each check proves
* `matches_decimal_on_ordinary_values`: the function is right on easy numbers (the test everyone writes).
* `survives_large_magnitudes`, `survives_huge_gaps`: no overflow, and log probabilities as small as `-1.5e300` are not clipped.
* `axis_and_keepdims`: tuples, negatives, `None`, and only the reduced axes are squeezed. The default axis is the last one.
* `single_entry`: one class has probability one. An early return for small arrays gets this wrong.
* `float32_contract`: output dtype is kept, but the work is done in float64 and rounded once.
* `input_not_modified`: no in-place clamping of the caller's data.
* `dominant_entry_relative_accuracy`, `dominant_entry_moves_between_slices`: tiny results keep 10 correct digits, for every slice.
* `ties_at_the_maximum`: exactly one copy of the maximum is removed, not all of them.
* `all_negative_infinity`, `positive_infinity`, `empty_inputs`: the limits are defined and free of NaN.

## Five likely questions
1. **Why is `log(1 + t)` worse than `log1p(t)`?** Because `1 + t` rounds before the log sees it. Near 1 the spacing is `2.2e-16`, so any `t` below half of that disappears. `log1p` takes `t` itself.
2. **Is subtracting the max enough for stability?** Enough to avoid overflow. Not enough for relative accuracy when one term dominates, which is the normal state of a trained classifier.
3. **Why not call `torch.log_softmax`?** It uses the textbook shift and returns `0` for the dominant entry at a gap of 40. That is fine for cross entropy in training, and wrong if you compare or rank very confident log probabilities.
4. **Why remove one copy of the max and not all?** With ties, every other copy still contributes `exp(0) = 1` to the tail. Masking `x == max` loses `log(n)`.
5. **How did you get ground truth?** 60-digit decimal arithmetic. Even there the tail must be kept apart: `1 + exp(-700)` is exactly 1 at 60 digits. An early version of this grader had that bug, and the alternate solution caught it.
