# Study notes: knl_logsumexp

## The concept
`log(sum(exp(x)))` appears in every softmax, every CTC loss and every mixture model. Computed as written it overflows at about `x = 710` (float64) or `x = 89` (float32). The usual fix subtracts the maximum first: `m + log(sum(exp(x - m)))`. That fixes overflow and nothing else.

This task asks for more: the returned float must be within 0.75 ulp of the exact answer. An ulp is the gap between neighbouring floats. Rounding the exact answer perfectly costs at most 0.5 ulp, so there is room for exactly one rounding and almost nothing else.

## Why the naive approach fails
There are three separate failures, and fixing one hides the next.

1. After subtracting the maximum, the sum is `1 + t`. If the model is confident, `t` might be `4e-18`. Floats near 1 are `2e-16` apart, so `1 + 4e-18` is stored as `1` and the log is `0`. The fix is to remove one copy of the maximum, sum the rest into `t`, and use `log1p(t)`.
2. Even then, `x - m`, `exp`, the sum, `log1p` and the last addition each round once. Five roundings of up to half an ulp do not fit in 0.75 ulp. The relative error of `exp(d)` is also the absolute error of `d`, so a rounding of `x - m` at 40 costs about 32 ulp in the exponential.
3. When `m` is negative and cancels `log1p(t)`, for example when `x` is already a vector of log probabilities, the true answer is about `1e-17` and every digit of the float64 result is noise.

The reference carries each intermediate as a pair of doubles, `hi + lo`, with about 32 digits ("double-double"). Two building blocks make that possible. `two_sum` gives the exact rounding error of an addition using only additions. `two_prod` gives the exact error of a product by splitting each factor into halves of 26 bits. The exponential uses `exp(d) = 2^k * 2^(j/256) * exp(r)` with a table of pairs and a short series. The logarithm takes the float64 log as a guess and corrects it with one Newton step in pairs. All of it is array code, so it costs tens of times the naive version instead of thousands.

## What each check proves
* `matches_decimal_on_ordinary_values`: the function is right to 12 digits on easy numbers (the test everyone writes).
* `survives_large_magnitudes`, `survives_huge_gaps`: no overflow, and log probabilities as small as `-1.5e300` are not clipped.
* `axis_and_keepdims`: tuples, negatives, `None`, and only the reduced axes are squeezed. The default axis is the last one.
* `single_entry`: one class has probability one. An early return for small arrays gets this wrong.
* `float32_contract`: output dtype is kept, but the work is done in float64 and rounded once. It also holds float32 to the 0.75 float32 ulp bound on a dominant entry with gaps 10 to 80, where the tail is 1e-5 to 1e-35: a float32 branch that does the textbook max shift in float64 and casts down is invisible on O(1) results and wrong by hundreds of ulps here.
* `input_not_modified`: no in-place clamping of the caller's data.
* `dominant_entry_relative_accuracy`, `dominant_entry_moves_between_slices`: tiny results keep 10 correct digits, for every slice.
* `ties_at_the_maximum`: exactly one copy of the maximum is removed, not all of them.
* `all_negative_infinity`, `positive_infinity`, `empty_inputs`: the limits are defined and free of NaN.
* `log_softmax_within_ulp`, `logsumexp_within_ulp`: 0.75 ulp across scales, offsets and lengths. The 120 gaps near 36.7 aim at a narrow window where `t` is about `1e-16` and a logarithm that starts from `1 + t` loses digits even in pairs.
* `logsumexp_under_cancellation`: normalised log probabilities go in, and the answer near `1e-17` must be real.
* `speed`: exact decimal arithmetic in a loop is accurate and thousands of times slower than the naive version. It does not count.

## Five likely questions
1. **Why is `log(1 + t)` worse than `log1p(t)`?** Because `1 + t` rounds before the log sees it. Near 1 the spacing is `2.2e-16`, so any `t` below half of that disappears. `log1p` takes `t` itself.
2. **How can you know the exact rounding error of `a + b` without extra precision?** The error of a float addition is itself a float, and `two_sum` recovers it with six additions. This relies on round-to-nearest and breaks under fast-math flags that let the compiler reorder additions.
3. **Why does double-double not slow things down a thousand times?** Every pair operation is a fixed number of ordinary float operations on whole arrays. Decimal arithmetic runs a software loop per entry.
4. **Is this worth it in production?** Usually not. It matters when you compare very confident log probabilities, check that a distribution is normalised, or build a reference to test a faster kernel against, which is what a grader does.
5. **How did you get ground truth?** 60-digit decimal arithmetic, with the tail kept apart because `1 + exp(-700)` is exactly 1 even at 60 digits. An early version of this grader had that bug, and the alternate solution caught it.
