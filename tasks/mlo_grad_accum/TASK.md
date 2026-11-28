# mlo_grad_accum: one exact optimizer step from uneven micro-batches

Camp: mlops. Difficulty: hard. Estimated expert time: 60 minutes.

Write `solution.py` using the standard library, NumPy and torch only. It holds one function. The starter is a typical first attempt with several bugs.

```python
def train_step(model, batches, optimizer, max_norm=None, *, ignore_index=-100, l2=0.0) -> tuple[float, float]
```

It takes one optimizer step on the objective `J` defined below, using gradient accumulation over the micro-batches in `batches`, and returns `(loss, grad_norm)`, two Python `float`s.

## Definitions

* `model(x)` takes a `LongTensor` of token ids with shape `(B, T)` and returns logits of shape `(B, T, V)` in the model's dtype. Rows are independent: the logits of row `b` depend only on row `b` of `x`.
* `batches` is any iterable (a list, a tuple or a one-shot generator) of micro-batches `(x, y)`. `y` is a `LongTensor` of shape `(B, T)` holding labels in `[0, V)` or `ignore_index`. `B` may be 0, and `B` and `T` differ between micro-batches.
* `N` is the number of positions over all micro-batches with `y != ignore_index`. `CE_sum` is the sum over those positions of `-log softmax(logits)[label]`.
* `J = CE_sum / N + l2 * sum(p ** 2)`, the sum running over every parameter `p` in `model.parameters()` with `requires_grad` true. The first term is `0` when `N == 0`. The second is `0` when `l2 == 0`.
* `optimizer` is any object with `zero_grad(set_to_none=True)` and `step()` (every torch optimizer qualifies). It reads the `.grad` of the model's parameters. Nothing else about it may be assumed.

## Requirements

* **R1 (token weighting).** The returned `loss` equals `J` and the gradients are the gradients of `J`. Every labelled position has the same weight whichever micro-batch it is in. It is not the mean of per-micro-batch means, and it is not divided by the number of micro-batches or of rows.
* **R2 (ignored and empty).** Positions with `y == ignore_index` contribute nothing, including to `N`, for any integer `ignore_index` (a valid label value too, for example `3`, then means label 3 is ignored). A micro-batch with `B == 0`, or with every label ignored, contributes exactly zero to the loss and to the gradients. No NaN or infinity appears anywhere.
* **R3 (regulariser).** The `l2` term is counted exactly once for the whole step, not once per micro-batch, and is not divided by `N`. It covers every parameter with `requires_grad` true, including one that the forward pass never uses (its gradient is then `2 * l2 * p`), and no parameter with `requires_grad` false. When `l2 == 0`, a parameter that the forward pass never reached keeps `.grad` equal to `None`.
* **R4 (nothing to learn).** If `N == 0` the cross-entropy part is `0`: the loss is the `l2` term (so `0.0` when `l2 == 0`), the gradients are those of the `l2` term alone (`None` or zeros when `l2 == 0`), and the step is still taken once.
* **R5 (norm and clipping).** `grad_norm` is the global L2 norm of the gradient of `J` over all parameters whose `.grad` is not `None`, measured before clipping. When `max_norm` is not `None` let `coef = max_norm / (grad_norm + 1e-6)`. If `coef < 1` every gradient is multiplied by `coef`, once, on the whole accumulated gradient (not per micro-batch, not per parameter). If `coef >= 1` the gradients are left untouched: clipping never scales up.
* **R6 (gradient state).** On entry every `.grad` of the model's parameters is discarded: values left over from earlier calls must not leak into the step. On return each `.grad` holds exactly the gradient (after clipping) that `optimizer.step()` consumed, so the caller can inspect it. It is not zeroed after the step.
* **R7 (optimizer).** `optimizer.step()` is called exactly once per call, after the final, clipped gradient is in place. It is not called if the call raises.
* **R8 (single pass, memory).** `batches` is consumed exactly once, in order. You may keep the `(x, y)` tensors, but never the autograd graphs: at most one micro-batch's graph may be alive at any time. Measured with `torch.autograd.graph.saved_tensors_hooks`, the peak bytes of tensors saved for backward during a step over 8 equal micro-batches is at most 1.5 times that of a step over one of them.
* **R9 (mode).** Call `model.train()` before the first forward pass and leave the model in training mode.
* **R10 (dtypes).** Forward and backward run in the model's dtype, and each `.grad` keeps its parameter's dtype. For a float64 model, `loss` and `grad_norm` match the exact full-batch values to relative error `1e-10` (absolute `1e-10` near zero), and parameters after several steps match to `1e-10`. For a float32 model the same holds to `1e-5`.
* **R11 (validation).** `max_norm` that is not `None` and is `<= 0` or NaN, and `l2 < 0` or NaN, raise `ValueError` before anything else happens: no forward pass, no gradient is touched, no optimizer call.
