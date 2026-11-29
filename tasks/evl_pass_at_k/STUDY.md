# Study notes: evl_pass_at_k

## The concept
A problem with n generated attempts and c correct ones contributes the probability that a uniform set of k distinct attempts contains a correct one. A paired experiment measures both models on the same problems, so the problem is the unit of aggregation and uncertainty.

## Why the naive approach fails
The with-replacement approximation overcounts the chance of repeated failed attempts. Pooling all attempts also gives heavily sampled problems a larger vote. Resampling models independently destroys covariance, so a constant improvement can appear uncertain. Subtracting a rounded miss probability from 1 loses precision for small improvements.

## What each check proves
* `one_draw` checks the empirical probability for a single draw.
* `without_replacement` compares the unbiased probability to exact integer counts, including large populations.
* `endpoints` checks empty selections and cases where success is guaranteed.
* `rejects_invalid_inputs` covers validation on shortcut paths and malformed bootstrap configurations, including unequal nonempty paired lengths that a truncating zip would silently accept.
* `macro_weight` checks equal problem weights and the sign of the paired effect.
* `joint_resampling` uses a constant improvement to expose independent resampling.
* `enumerated_bootstrap` maps every index row of a tiny example to one of four exact outcomes.
* `varied_percentiles` tests interpolation, fresh seeded randomness, and the single-replicate interval.
* `p_value_extremes` checks the correction, inclusive ties and the comparison cushion.
* `frequentist_coverage` measures how often independent repeated experiments bracket the population effect.

## Five likely questions
1. **Why count misses?** A miss counts combinations drawn entirely from failed attempts. Its complement is the required probability.
2. **How do you avoid losing a small probability?** Sum log factors with log1p and use expm1 to form the complement accurately.
3. **Why do models share indices?** They were measured on the same units. Shared indices retain the within-problem association.
4. **Why center replicates for the p-value?** Centering supplies a null distribution around zero while preserving the sampled variation.
5. **Why add one to both counts?** The finite Monte Carlo calculation has a positive minimum and cannot claim a zero p-value from a sample with no extremes.
