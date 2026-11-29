# Study notes: mlo_grad_accum

## The concept
Gradient accumulation trains with a batch that does not fit in memory: run several micro-batches, add their gradients, take one optimizer step. For equal-sized micro-batches that is "divide each loss by the number of micro-batches". Language-model data is never equal-sized. Sequences are padded, labels are ignored, and some micro-batches have few or no labelled tokens. The step must still be the step of the one big batch, with a loss that gives every labelled token the same weight.

## Why the naive approach fails
* The mean of per-micro-batch means over-weights tokens in small micro-batches. With micro-batches of 28, 9 and 6 tokens the loss is off by percent, not by the last digit.
* `F.cross_entropy(..., reduction="mean")` on a micro-batch whose labels are all ignored is `0 / 0 = NaN`, and the NaN goes straight into the weights. Empty micro-batches (`B == 0`) are the same trap.
* `N`, the total number of labelled tokens, is only known after the last micro-batch, and the micro-batches may come from a one-shot generator. The usual escapes are to `list()` the data (fine, tensors only) or to backpropagate the un-normalised sum and divide the gradient once at the end (what the reference does). Counting in one pass and training in a second pass silently trains on nothing.
* Summing all the micro-batch losses and calling `backward()` once is numerically perfect and defeats the point: every graph is alive at the same time.
* Weight decay written as an `l2` term belongs to the step, not to each micro-batch. Adding it per micro-batch multiplies it by the accumulation count. Dividing it by `N` with everything else shrinks it by the batch size.
* Clipping each micro-batch clips a different quantity than clipping the accumulated gradient. The clip coefficient is `max_norm / (norm + 1e-6)`, applied only below 1, and the number worth logging is the norm before clipping.
* Gradients left over from the previous call, and gradients zeroed after `step()` (so the caller cannot look at them), are the two classic state bugs.

## What each check proves
* `equal_micro_batches` (the obvious one): equal micro-batches reproduce the single full-batch step for loss, norm, gradients and weights.
* `uneven_micro_batches`: micro-batches of different rows and lengths are weighted by tokens.
* `ignore_index_semantics`: positions equal to `ignore_index` are dropped for `-100`, for `-1`, and for a value that is also a legal class.
* `empty_and_all_ignored`: empty, all-ignored and single-token micro-batches, in any order, change nothing and produce no NaN.
* `nothing_to_learn`: when no token is labelled, the loss, norm and gradients are defined (the `l2` term only) and the optimizer is still stepped once.
* `regulariser_once`: `l2` counted once, unscaled, on every trainable parameter including an unused one, and on no frozen one. At `l2 = 0` the unused parameter keeps `grad = None`.
* `clips_the_global_gradient`: one clip on the accumulated gradient, the epsilon in the coefficient, no scale-up, pre-clip norm returned. Thresholds half a micro-unit either side of the norm separate `norm + 1e-6` from `norm`.
* `gradient_state_contract`: stale gradients (a planted 123.0, and the leftovers of the previous step) are discarded, and the gradient the optimizer consumed is the one still in `.grad`.
* `optimizer_owns_a_subset`: the optimizer holds only part of the model, so `optimizer.zero_grad()` is not enough to drop stale gradients, and the norm still covers everything.
* `one_graph_alive_at_a_time`: bytes saved for backward, tracked with `saved_tensors_hooks` and weak finalizers, do not grow with the number of micro-batches.
* `generator_consumed_once`: a one-shot generator is fully consumed exactly once and gives the right answer, and the model sees the micro-batches in the order the generator yielded them (the sum cannot show a reversal, the recorded forward calls can).
* `training_mode`: the model is switched to training mode and left there.
* `float32_model`: a float32 model keeps float32 parameters and gradients and matches float64 truth to 1e-5, with Python floats returned.
* `full_trajectory`: four steps with every feature on (ignored tokens, dead micro-batches, `l2`, clipping, generator input, momentum) stay within 1e-10 of the full-batch run.
* `invalid_arguments`: a bad `max_norm` or `l2` raises `ValueError` with the model, gradients and optimizer untouched, and the model's mode unchanged (the model starts in eval mode, so switching it to train before validating is seen).

## Five likely questions
1. **Why is the mean of micro-batch means wrong?** Each micro-batch mean divides by its own token count, so a token in a small micro-batch carries a larger weight. The full-batch mean divides everything by the total, which is a different weighting unless the counts are equal.
2. **How do you normalise when the total is unknown until the end?** Backpropagate the sum of token losses per micro-batch and divide the accumulated gradient by `N` once, or materialise the (x, y) tensors first and count. Both keep one graph alive. The regulariser's gradient must be added after that division.
3. **Why clip once on the accumulated gradient?** Clipping caps the norm of the update. That is a statement about the whole gradient. Clipping each piece clips each piece by a different factor and changes the direction of the sum.
4. **How do you prove only one graph is alive?** Install `saved_tensors_hooks`, wrap each saved tensor in a box with a finalizer, and measure the peak. A step over 8 micro-batches must peak near the same level as a step over one.
5. **What breaks if you zero gradients after the step?** The caller loses the gradient it may want to log, and any code that reads `.grad` after the step sees nothing. Zeroing on entry is the safe place, because it protects against whatever came before.
