# mlo_lr_schedule: warmup plus cosine with restarts, as a function and as a resumable scheduler

Camp: mlops. Difficulty: medium. Estimated expert time: 30 minutes.

Write `solution.py` using the standard library, NumPy and torch only. It holds one pure function and one scheduler class. The starter is a typical first attempt with several bugs.

```python
def lr_at(step: int, base_lr: float, total_steps: int, warmup_steps: int = 0,
          min_lr_ratio: float = 0.0, cycles: int = 1) -> float

class WarmupCosine:
    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.0, cycles=1)
    def step(self) -> None
    def get_last_lr(self) -> list[float]
    last_step                      # int attribute or read-only property
    def state_dict(self) -> dict
    def load_state_dict(self, state: dict) -> None
```

`step` counts optimizer updates already taken, so `lr_at(0, ...)` is the learning rate of the very first update. All arithmetic is IEEE double. Write `lo = base_lr * min_lr_ratio` (one float multiplication) and `d = total_steps - warmup_steps`. `lr_at` returns a `float`.

## Requirements

* **R1 (warmup).** For `step < warmup_steps` the exact value is `base_lr * (step + 1) / warmup_steps`. Step 0 therefore already has a nonzero rate and the ramp reaches `base_lr` at step `warmup_steps - 1`. The result is within relative error `1e-12` of the exact value.
* **R2 (cosine).** The `d` steps `warmup_steps .. total_steps - 1` are split into `cycles` cycles. Cycle `k` (0-based) runs from step `warmup_steps + (k * d) // cycles` up to, not including, step `warmup_steps + ((k + 1) * d) // cycles` (integer arithmetic). Inside a cycle of length `L`, at local index `j = 0 .. L - 1`, the exact value is `lo + (base_lr - lo) * (1 + cos(pi * j / L)) / 2`. Every step must be within relative error `1e-12` of the exact real value. That includes `min_lr_ratio = 0` with `j` close to `L`, where the value is tiny and literally evaluating `1 + cos(...)` in double precision loses most of its digits.
* **R3 (exact peak).** `lr_at` returns `base_lr` bit for bit (the identical float, not merely close) at every step whose exact value is `base_lr`: the last warmup step (`step = warmup_steps - 1`) and the first step of every cycle (`j = 0`), which includes step `warmup_steps` and every restart. This must hold for any `base_lr` and `min_lr_ratio`.
* **R4 (end).** For every `step >= total_steps`, however large, `lr_at` returns `lo` bit for bit (`0.0` when `min_lr_ratio` is `0`). Step `total_steps - 1` is not special: it follows R2, so it is above `lo` unless its cycle has length 1.
* **R5 (restarts).** With `cycles >= 2` every cycle restarts at `base_lr` and follows R2 with its own length. Cycle lengths come only from the integer boundaries in R2 (they differ by at most 1). The last step of a cycle is not forced to `lo`.
* **R6 (degenerate shapes).** `warmup_steps == 0` is valid. `warmup_steps == total_steps` means the whole schedule is warmup (R1), there is no cosine phase, and any `cycles >= 1` is accepted and ignored. `min_lr_ratio = 1.0` gives exactly `base_lr` at every step from `warmup_steps` on (steps below `warmup_steps` still follow R1, whatever the ratio). `total_steps = 1` is valid.
* **R7 (validation).** `lr_at` and the constructor raise `ValueError` for: `step < 0` (`lr_at` only), `total_steps < 1`, `warmup_steps < 0`, `warmup_steps > total_steps`, `cycles < 1`, `cycles > d` when `d > 0`, `min_lr_ratio` outside `[0, 1]` or NaN, `base_lr` not finite or not positive. In the scheduler these apply to every group's base rate and ratio, and a sequence `min_lr_ratio` whose length differs from the number of param groups also raises `ValueError`.
* **R8 (scheduler).** `optimizer` is any object with a `param_groups` attribute, a list of dicts that each have an `"lr"` key (every torch optimizer qualifies). Nothing else about it may be assumed. `WarmupCosine(optimizer, ...)` reads each param group's current `"lr"` as that group's `base_lr`. `min_lr_ratio` is a float for all groups or a sequence with one ratio per group; the scheduler copies a sequence at construction, so changing the caller's list afterwards changes nothing. At construction it sets every group's `"lr"` to the rate of step 0. Each `step()` call adds 1 to `last_step` (0 at construction) and sets every group's `"lr"` to exactly `lr_at(last_step, ...)` for that group (bit for bit, including far beyond `total_steps`). It never builds a rate from the previous rate. `get_last_lr()` returns a new list of floats holding the rates currently set, in group order.
* **R9 (state).** `state_dict()` returns a plain `dict` snapshot: picklable, free of references to the optimizer, and unaffected by later `step()` calls. `load_state_dict(state)` on a scheduler built over a different optimizer, with different constructor arguments and groups whose `"lr"` was changed to arbitrary values, restores `last_step`, every base rate, every ratio and every schedule parameter from `state`, then sets each group's `"lr"` to the rate of `last_step`. Afterwards the scheduler behaves bit for bit like the saved one. The loaded scheduler keeps no references into `state` (mutating `state` afterwards changes nothing). A `state` with a different number of param groups raises `ValueError` and changes nothing.
