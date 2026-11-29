# Study notes: knl_ce_memory

## The concept
A language model head computes `z = hidden @ weight.T` with a vocabulary of 100 000 or more entries, and trains on the cross entropy of `z`. For a batch of 4096 tokens that matrix is 1.6 GB in float32, larger than the rest of the step. The fix is to walk over the tokens `chunk` at a time. For each chunk compute its logits, take the loss, form `dz = softmax(z) - onehot` right away, and turn it into the two gradients with `dz @ weight` (for `hidden`) and `dz.T @ hidden` (added into `weight`). Then throw the chunk away. Because each token's loss depends only on its own row of logits, the chunks do not interact, and memory is one chunk of logits plus the gradients.

## Why the naive approach fails
* Writing all the logits at once is the whole problem: the memory budget exists to forbid it, even "just for the forward pass".
* `exp(z)` overflows at 709. Subtracting the row maximum is the standard fix and must happen in every chunk.
* A prediction that is certain and right has `p_t = 1 - 1e-20`. `log(sum exp) - z_t` and `p_t - 1` both subtract two numbers that are equal to 16 digits, return `0.0`, and the loss and gradient lose every digit. Splitting the target off (`tail = sum of the other exponentials`, loss `log1p(tail / e_t)`, gradient `-tail / (tail + e_t)`) keeps them.
* Label smoothing has two conventions. Torch spreads `eps` over all `V` classes, target included. Spreading it over the other `V - 1` classes looks equally natural and is wrong here, and it only shows up when `eps > 0`.
* The mean divides by the number of counted tokens, not by `N`. When every token is ignored that number is 0, and the answer must be exactly 0, not NaN.
* Ignored tokens must also get zero gradient rows, not only a zero loss. Their target may be `-100`, which as an index wraps to the last class.
* float32 inputs are the common case in practice. A float32 matrix product, or a float32 `grad_weight` running over a thousand chunks, drifts by more than a few ulps. Compute in float64 and round once at the end.

## What each check proves
* `matches_torch_autograd`: loss and both gradients agree with `torch` autograd on a plain float64 batch (the test everyone writes).
* `decimal_small_cases`: the grader's own float64 truth agrees with 90-digit decimal arithmetic, and the solution agrees with it on tiny vocabularies.
* `label_smoothing_matches_torch`: eps in {0.1, 0.5, 1} follows torch's convention, including `eps = 1`.
* `ignored_tokens`: ignored tokens drop out of the loss, the divisor and both gradients, including an `ignore_index` that is a valid class.
* `degenerate_inputs`: all tokens ignored, `N = 0`, `V = 1` and `D = 0` give exact zeros, no NaN and no warning. With `V = 1` the loss and both gradients must be exactly zero for every `eps` in {0, 0.1, 0.3, 0.4, 0.7, 0.9, 1}: writing the target gradient as `(p_t - (1 - eps)) - eps / V` leaves `-2.8e-17` at `eps = 0.1`.
* `every_chunk_size`: chunk 1, sizes that do and do not divide `N`, and sizes beyond `N` give the same answer.
* `memory_budget`: `N = V = 4096` in float32 fits in 13 MiB, which the 64 MiB logits break; the result is also checked for value.
* `extreme_logits`: logits near 3e4 do not overflow or raise under `errstate(all="raise")`, in float64 and float32.
* `saturated_tokens_keep_digits`: tails between 1e-35 and 1e-17, alone and mixed with ordinary tokens, keep 8 digits in the loss and in the saturated gradient rows.
* `float32_contract`: float32 inputs over 1250 chunks meet the stated tolerances and come back as float32.
* `inputs_and_outputs`: strided, read-only inputs and every integer dtype for targets work, outputs are fresh, nothing is modified. `ignore_index` is compared by value: one outside the dtype (`-100` with `uint8`, `1000` with `int8`) ignores nothing, a `uint64` target of `2**64 - 1` is ignored when `ignore_index` is `2**64 - 1`, and is a `ValueError` (not an ignored token) when `ignore_index` is `-1`.
* `rejects_bad_arguments`: the stated `TypeError` and `ValueError` cases.

## Five likely questions
1. **Why does the loss of a certain, correct token need `log1p`?** The exact loss is `log(1 + tail / e_t)` with `tail / e_t` around 1e-20. Computing `log(total)` rounds `1 + 1e-20` to 1 and returns 0. `log1p` takes the small number directly. The same holds for the gradient: `p_t - 1` is `-tail / total`, which is computed with no subtraction.
2. **Why compute in float64 for float32 inputs?** Float32 has 24 bits. A logit of size 50 already carries an absolute error near 4e-6, which the exponent turns into the same relative error in the probability, and summing a thousand chunk contributions in float32 adds its own drift. Float64 inside and one rounding at the end gives the answer a float32 can hold.
3. **What is the memory bound, and where does it come from?** One chunk of logits and probabilities is `chunk * V` entries, a handful of buffers of that size. The gradients and working copies of the inputs are `(N + V) * D`. Nothing else may scale with `N * V`. The loop over tokens is what makes `N * V` disappear.
4. **Why does `grad_weight.sum(axis=0)` equal zero?** Softmax ignores adding a constant to a row of logits, so `dz` sums to zero over classes for every token. `sum_j grad_weight[j] = sum_i (sum_j dz_ij) h_i = 0`. It is a free check on any implementation.
5. **How does torch smooth labels, and why does the convention matter?** Torch uses `(1 - eps) * nll + eps * mean_j(-log p_j)`, the mean over all `V` classes. The gradient on a logit is then `p_j - eps / V - (1 - eps) [j = t]`. Using `V - 1` gives a different loss and a different gradient, and the two agree only at `eps = 0`.
