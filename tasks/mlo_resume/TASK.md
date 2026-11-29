# mlo_resume: bit-for-bit resumable training under hidden global randomness

Camp: mlops. Difficulty: frontier. Estimated expert time: 90 minutes.

Write `solution.py` using the standard library, NumPy and torch only. It holds one class. A training run that is checkpointed to bytes and resumed anywhere, on another object, with other global random state, must continue exactly as if it had never stopped. The starter is a typical first attempt with several bugs.

```python
class Run:
    def __init__(self, model, dataset, loss_fn, *, seed, batch_size, lr,
                 warmup_steps=0, shuffle=True, num_workers=1)
    step: int                              # optimizer steps taken so far (0 at construction)
    def advance(self, n: int) -> list[float]
    def state_bytes(self) -> bytes
    def load_state_bytes(self, blob: bytes) -> None
```

## Definitions

* `model` is a `torch.nn.Module`. It may contain `nn.Dropout`, which draws from the global torch generator. `dataset` has `__len__` and `__getitem__(i)` returning a pair `(x, y)` of tensors. `__getitem__` may draw augmentation noise from **all three global generators**: Python's `random`, NumPy's legacy `np.random` and `torch`. `loss_fn(output, y)` returns a scalar tensor. `Run` trains `model` in place.
* Samples are stacked with `torch.stack` into `X` and `Y` (a new first dimension), in the order of the batch. `model(X)` is called with the model in training mode.
* `S = ceil(len(dataset) / batch_size)` is the number of steps in an epoch. Global step `t` (0-based) belongs to epoch `e = t // S` and is batch number `t % S` of that epoch. Batch `b` holds positions `b * batch_size` to `min((b + 1) * batch_size, len(dataset))` of the epoch's order, so the last batch of an epoch is smaller when `batch_size` does not divide `len(dataset)`. It is never dropped.
* The order of epoch `e` is a permutation of `range(len(dataset))` that is a function of `(seed, e)` alone when `shuffle` is true, and `range(len(dataset))` itself when it is false.
* Adam, written out. At step `t` let `s = t + 1`, `g` the gradient of `loss_fn(model(X), Y)`, and `lr_t = lr * min(1.0, s / warmup_steps)` if `warmup_steps > 0`, else `lr`. Then `m = 0.9 * m + 0.1 * g`, `v = 0.999 * v + 0.001 * g * g`, and `p -= lr_t * (m / (1 - 0.9 ** s)) / (sqrt(v / (1 - 0.999 ** s)) + 1e-8)`. `m` and `v` start at zero. There is no weight decay. You may use `torch.optim.Adam` or write it yourself.

## Requirements

* **R1 (training).** `advance(n)` takes `n` optimizer steps as defined above, reading each sample of a batch with exactly one call `dataset[i]` and reading nothing ahead of the batches it consumes, and returns the `n` losses (the values of `loss_fn` in each step before its update) as Python floats. `advance(0)` returns `[]` and changes nothing. For a deterministic dataset and a model without dropout the losses and the parameters agree with an independent implementation of the definitions to relative error `1e-9`. Epoch orders are permutations: each index appears exactly once per epoch, with the partial last batch kept.
* **R2 (determinism).** All randomness used by training is a pure function of `seed` and the position in training, never of the current global generator states, of what ran before, or of `num_workers`. Concretely: the augmentation noise a sample receives, from whichever of the three generators `__getitem__` uses, depends only on `(seed, epoch, sample index)`; the dropout masks of step `t` depend only on `(seed, t)`; the epoch orders depend only on `(seed, epoch)`. Two runs with the same arguments produce bit-for-bit identical losses and parameters, whatever the three global generators held before and during the calls. The results are also bit-for-bit identical for `num_workers` equal to 1, 2 and 3 (the argument is accepted and validated and must not change any result).
* **R3 (fresh noise).** The noise is not repeated: with `lr = 0`, in two consecutive epochs of the same data and in consecutive steps, augmentation noise and dropout masks are different (their losses differ), and different seeds give different noise.
* **R4 (caller's generators).** `__init__`, `advance`, `state_bytes` and `load_state_bytes` leave the three global generators in exactly the state they had on entry: `random.getstate()`, `np.random.get_state()` and `torch.get_rng_state()` are equal before and after, bit for bit. This also holds when the call raises, including when `dataset` or `loss_fn` raised (that exception propagates unchanged) and when `load_state_bytes` raises `ValueError`. Calling `state_bytes` never changes the run: the continuation is identical with or without it.
* **R5 (resume anywhere).** `state_bytes()` returns `bytes`. If run `A` is saved at any step `k` (including 0, the last step of an epoch, the first step of an epoch, a step inside warmup, and mid-epoch), a *different* `Run` object `B` is built with a different `seed`, a differently initialised model of the same architecture (same dtype), an equal dataset with the same `batch_size` and `shuffle`, and other global generator states, and then `B.load_state_bytes(blob)` gives `B.step == k` and afterwards `B.advance(m)` returns bit for bit the losses that `A.advance(m)` would, with bit for bit equal parameters. Loading into the same object rewinds it. A chain of save and load operations at arbitrary steps is equivalent to one uninterrupted run.
* **R6 (what the checkpoint carries).** The blob restores the step, the model's whole `state_dict()` (parameters, including frozen ones, and buffers), the full Adam state and everything that determines the data order and the noise, **including the seed**: the seed that `B` was constructed with is replaced by the saved one. `lr`, `warmup_steps` and `num_workers` are not part of the checkpoint: they come from the loading `Run`, so a `B` built with another `lr` or `warmup_steps` continues with its own, at the global step number it was loaded to (`s = t + 1` as defined above). Parameters with `requires_grad = False` are never trained. Every other parameter takes part in every forward pass.
* **R7 (bad blobs).** `load_state_bytes` raises `ValueError`, and changes nothing (not the step, not a single parameter, not the optimizer state, not the continuation of training), for: empty or random bytes, a truncated blob, a valid blob in which any single byte was changed, a blob saved with a different `batch_size`, `len(dataset)` or `shuffle`, and a blob saved from a model with a different set of parameter names or shapes.
* **R8 (validation).** The constructor raises `ValueError` for `batch_size < 1`, `lr < 0` or not finite, `warmup_steps < 0`, `num_workers < 1`, an empty dataset, and a `seed` that is not an `int` in `[0, 2**63)`. `advance(n)` raises `ValueError` for `n < 0`.
