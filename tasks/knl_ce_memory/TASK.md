# knl_ce_memory: cross entropy and its gradients without materialising the logits

Camp: kernel. Difficulty: hard. Estimated expert time: 60 minutes.

Write `solution.py`, using NumPy only (no torch), with one function:

```python
def chunked_cross_entropy(
    hidden: np.ndarray,            # (N, D) float32 or float64
    weight: np.ndarray,            # (V, D) same dtype as hidden
    targets: np.ndarray,           # (N,) integer array, any integer dtype
    ignore_index: int = -100,
    chunk: int = 256,              # tokens processed at a time
    reduction: str = "mean",       # "mean" or "sum"
    label_smoothing: float = 0.0,  # in [0, 1]
) -> tuple[float, np.ndarray, np.ndarray]    # loss, grad_hidden (N, D), grad_weight (V, D)
```

A language model head turns N hidden vectors into logits `z = hidden @ weight.T` of shape `(N, V)`, where
the vocabulary `V` can be huge, and trains on the cross entropy of those logits. Writing out all N * V logits
is the memory bottleneck of training. The function returns the loss and the exact gradients of that loss with
respect to `hidden` and to `weight`, and must never hold more than `chunk` tokens of logits at once.

Throughout, `p = softmax(z_i)` is the distribution of token `i`. A token is *ignored* when
`targets[i] == ignore_index`, otherwise it is *counted*, and `n` is the number of counted tokens.

## Requirements

* **R1 (value).** The loss of a counted token with target `t` is `-log p[t]`. `loss` is the mean of those
  over the counted tokens (`reduction="mean"`) or their sum (`"sum"`). `grad_hidden` and `grad_weight` are the
  exact derivatives of the returned loss with respect to `hidden` and `weight` (`weight` is used only through
  `hidden @ weight.T`; there is no bias). This is `torch.nn.functional.cross_entropy` on the same logits. For
  float64 inputs the loss must satisfy `|got - exact| <= 1e-11 * |exact|`, and every *row* of each gradient
  (a token for `grad_hidden`, a class for `grad_weight`) must satisfy `max|got - exact| <= 1e-9 * max|exact|`
  over that row, where `exact` is the true value and the maxima are over the row only (there is no absolute
  slack beyond `1e-300`). Inputs are finite; behaviour for NaN or infinite inputs is not specified.
* **R2 (label smoothing).** With `label_smoothing = e`, the loss of a counted token is
  `(1 - e) * (-log p[t]) + e * mean_j(-log p[j])`, the mean being over all `V` classes, target included
  (torch's convention). `e = 0` is the plain loss and `e = 1` is allowed. Ignored tokens contribute nothing,
  and the reduction divides by `n` (not by `N`). The tolerances of R1 apply.
* **R3 (ignored tokens, reductions and empty inputs).** Ignored tokens have all-zero rows in `grad_hidden`
  and contribute nothing to `grad_weight`. `ignore_index` may be any integer, including one that is a valid
  class: tokens with that target are ignored. `ignore_index` and the targets are compared by value, whatever the integer dtype of `targets`: an
  `ignore_index` that no value of that dtype can hold (`-100` for `uint8`, `2**64 - 1` for `int64`) ignores nothing, and a `uint64` target of `2**64 - 1` is neither the ignore index `-1` nor a class (it raises `ValueError`, R10). When `n == 0` (all tokens ignored, or `N == 0`) the loss is
  exactly `0.0` for both reductions, and both gradients are zero arrays of the right shape, with no NaN and no
  floating point warning. A vocabulary of a single class (`V = 1`) gives loss `0.0` and zero gradients, and
  `D = 0` is allowed (all logits are zero).
* **R4 (chunks).** `chunk` is a number of tokens: the result may not depend on it beyond the tolerances of R1,
  for any `chunk >= 1`, including `chunk = 1`, a `chunk` that does not divide `N`, and a `chunk` larger than
  `N`. `chunk` must be an `int` (numpy integers are fine, `bool` is not): another type raises `TypeError`,
  and `chunk < 1` raises `ValueError`.
* **R5 (memory).** Peak extra memory, as measured by `tracemalloc` over the call (which sees NumPy buffers),
  must not exceed `8 * chunk * V * 8 + 4 * (N + V) * D * 8 + 1 MiB` bytes (the first term is eight float64
  buffers of `chunk * V` entries, the second is working copies of the inputs and gradients in float64). The
  grader runs `N = 4096`, `V = 4096`, `D = 16`, `chunk = 32`, float32, where the budget is 13 MiB and a
  single float32 copy of the full logits is 64 MiB. The result must still be correct.
* **R6 (stability).** Logits may be huge (up to about `3e4` in absolute value in float64, where `exp` of the
  raw value overflows from 709). Under `np.errstate(all="raise", under="ignore")` the call must not raise
  `FloatingPointError`, and the results must still meet R1.
* **R7 (saturated tokens).** Let `tail_i = sum over j != t of exp(z_ij - z_it)`. When `label_smoothing = 0`
  and `tail_i` is tiny (say `1e-18`, a model that is certain and right), the exact loss of the token is
  `log1p(tail_i)` and the exact gradient on its target logit is `-tail_i / (1 + tail_i)`. These must be
  delivered with relative accuracy: for a batch whose tokens all have `tail_i` between `1e-35` and `1e-17`,
  the loss must satisfy `|got - exact| <= 1e-8 * |exact|`, and the gradient rows of R1 must hold with
  `1e-8` instead of `1e-9`. In a mixed batch the gradient rows of the saturated tokens must meet the same
  `1e-8` relative to their own row, whatever the other tokens do. `logsumexp(z) - z[t]` and `softmax - onehot`
  both lose these digits completely.
* **R8 (float32).** For float32 `hidden` and `weight` the results must equal what float64 arithmetic gives on
  those float32 values: the loss within `1e-10` relative, and the gradients returned as float32, rounded
  once from the float64 value, with every row within `2e-7` of the row maximum (about three float32 ulps).
  The exact gradient is first rounded to float32, so a row smaller than the float32 range (below about
  `1e-45`) must come back as exact zeros, not as a different tiny number.
  This rules out float32 matrix products, float32 sums over tokens, and accumulating `grad_weight` in float32
  across chunks.
* **R9 (inputs and outputs).** `hidden` and `weight` are 2-D `np.ndarray`s of the same dtype, float32 or
  float64, with matching `D`; `targets` is a 1-D integer `np.ndarray` of length `N`. All may be
  non-contiguous or read-only, and are never modified. The return value is the tuple `(loss, grad_hidden,
  grad_weight)`: `loss` a Python `float` (a `np.float64` is accepted too, also for `float32` inputs), the gradients new arrays that share no
  memory with the inputs or with each other, with the dtype of the inputs and shapes `(N, D)` and `(V, D)`.
* **R10 (errors).** `TypeError` for: `hidden` or `weight` that is not a float32 or float64 `np.ndarray`, a
  dtype mismatch between them, `targets` that is not an integer `np.ndarray`, an `ignore_index` that is not an
  `int` (numpy integers fine, `bool` not), a `reduction` that is not a `str`, a `label_smoothing` that is not
  a real number (`bool` is not), and a bad `chunk` (R4). `ValueError` for: arrays of the wrong rank or with
  inconsistent shapes (`hidden.shape[1] != weight.shape[1]`, `targets.shape != (N,)`), `V == 0`, a
  `reduction` other than `"mean"` or `"sum"`, `label_smoothing` outside `[0, 1]` or NaN, and any counted
  token whose target is outside `[0, V)`.
