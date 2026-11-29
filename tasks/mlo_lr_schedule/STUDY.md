# Study notes: mlo_lr_schedule

## The concept
A learning-rate schedule is a pure function of the step number. Warmup ramps the rate up from nothing so early updates do not blow up. A cosine then walks it down to a floor. Restarts jump it back to the peak a few times (warm restarts). The scheduler object only applies that function to the optimizer, and its `state_dict` lets a killed job continue exactly where it stopped. Every one of those pieces has an off-by-one, a rounding trap, or an aliasing trap.

## Why the naive approach fails
* The popular recipe warms up as `base * step / warmup`, which makes the first update run at rate 0. This spec counts `(step + 1)`, so the ramp reaches the peak on the last warmup step.
* `base * (step + 1) / warmup` is not always exactly `base` at `step + 1 == warmup`, because `base * w / w` can round away from `base`. Dividing first, or returning `base` at the end of the ramp, fixes it. The same goes for `lo + (base - lo) * 1.0`, which is not always `base`.
* `0.5 * (1 + cos(x))` loses almost all its digits when `x` is close to `pi`: `cos` is within `1e-16` of `-1`, the sum is a difference of nearly equal numbers, and with a zero floor the last steps of a cycle come out as noise or exactly `0`. The identity `(1 + cos t) / 2 = sin(pi/2 - t/2) ** 2` gives full relative accuracy, provided the angle is built from the integer `L - j`.
* Splitting the steps into `d // cycles` equal chunks and dumping the remainder into the last one is a different schedule from `floor(k * d / cycles)` boundaries. Both look reasonable and only one is specified.
* A scheduler that computes the next rate from the optimizer's current rate compounds errors, and breaks the moment the optimizer was changed or restored.
* `state_dict()` that returns `self.__dict__` pickles fine and still aliases the live scheduler. `load_state_dict` that keeps the dict it was handed does the same in the other direction. After a resume the optimizer's own rates are not a trustworthy source for the base rates.

## What each check proves
* `warmup_ramp`: the ramp is `base * (step + 1) / warmup`, step 0 is nonzero, to relative error `1e-12`.
* `last_warmup_step_is_base`: the last warmup step is bit for bit `base_lr`, over many awkward base values and warmup lengths.
* `cosine_matches_closed_form` (the obvious one): the cosine is right on ordinary steps with ratio as a fraction of the base rate.
* `cosine_offset_by_warmup`: progress runs from the end of warmup to `total_steps`, not from step 0.
* `tail_keeps_relative_accuracy`: with a zero floor, the last steps of cycles up to a million steps long keep 12 correct digits against a 60-digit decimal cosine. This is what separates the careful `sin(pi * (L - j) / (2 * L))` from the lookalike `sin(pi/2 - pi * j / (2 * L))`, which cancels.
* `cycle_start_is_base`: the first step of every cycle is exactly `base_lr` for any floor.
* `end_is_exact_floor`: every step at or after `total_steps` is exactly `lo`, including very large steps.
* `restart_boundaries`: cycle boundaries are `floor(k * d / cycles)`, each cycle restarts at the peak, and the last step of a cycle is not forced to the floor.
* `degenerate_shapes`: zero warmup, warmup equal to the whole run (cycles ignored), ratio 1.0 (constant after warmup, but the warmup ramp is still the ramp), and a one-step run.
* `defaults`: with the optional arguments left out, there is no warmup, a zero floor and one cycle.
* `invalid_arguments`: every listed bad argument raises `ValueError` in the function and the constructor, per group and for a ratio sequence of the wrong length. A bad base rate or ratio in a later group (not the first) must raise too, and a schedule that is all warmup (no cosine phase, `cycles` ignored) must be accepted by the constructor as well as by `lr_at`.
* `scheduler_tracks_function`: the scheduler writes exactly `lr_at(last_step)` to each group (per-group base and ratio, bit for bit, far past the end), at construction and after every `step()`, and the caller's ratio list was copied, not kept.
* `resume_is_bitwise`: a loaded scheduler on a different optimizer, with different arguments and scrambled rates, continues bit for bit like the original.
* `state_is_a_snapshot`: `state_dict` is detached from later steps, editing it does not reach back into the scheduler, and loading neither aliases the state nor half-applies a bad one. A state with the wrong group count is rejected by a scheduler whose every number differs from the state's, and the scheduler must then follow the same trajectory as an untouched twin for 70 steps, so a field copied before the check cannot hide.

## Five likely questions
1. **Why does the warmup use `step + 1`?** So the first update does not run at rate 0 (a wasted step) and the ramp ends exactly on the peak. Any convention is fine if it is stated and tested at both ends.
2. **Why is `1 + cos(x)` a precision problem?** Near `x = pi` it subtracts two almost equal numbers. At `j = L - 1` with `L = 5000` the true value is about `1e-7`, and the double sum `1 + cos` keeps only 9 of its 16 digits there, fewer for longer cycles. `sin(...) ** 2` has no subtraction, so the relative error stays at a few ulps.
3. **Why compute the rate from the step and not from the previous rate?** A function of the step is idempotent: calling it twice, after a resume, or after the optimizer was rebuilt gives the same answer. A recurrence carries every earlier error and every earlier mutation of the optimizer.
4. **What belongs in the scheduler's `state_dict`?** Everything that determines future rates: the step, each base rate, each ratio, and the schedule parameters. Not a reference to the optimizer, and not the optimizer's current rates, which the loader must overwrite anyway.
5. **How were the tail values verified?** With a hand-written Taylor-series cosine at 60 decimal digits on `pi * j / L` with `j` and `L` integers, so the grader's truth shares no rounding with the float library. At 60 digits the cancellation in `1 + cos` still costs only about 16 of them.
