# Study notes for knl_triton_softmax

## The concept

A fused softmax reads logits, computes each row's stable maximum and denominator, and writes the probabilities in one launch. For short rows a single tile holds all logits. For wide rows a program can scan tiles to compute row statistics and scan them again to emit probabilities.

## Why the naive approach fails

Raw exponentials overflow on large positive logits and underflow together on large negative logits. Padding with zeros adds probability mass even when the outputs for those lanes are masked. Omitting the store mask can corrupt neighboring data in the caller's buffer. A row that spans several tiles still has a single denominator: when the maximum rises, the previous denominator must be rescaled to the new maximum.

## What each check proves

* `ordinary_rows` compares independent row probabilities against PyTorch.
* `masked_negative_tail` uses negative logits so even a single zero padding lane would absorb most of the probability.
* `large_logits` checks overflow resistance and normalization after large positive and negative row offsets.
* `single_column` checks that each row with one entry gets probability one.
* `float32_reduction` exposes float16 rounding of the reduction inputs.
* `output_guard_cells` checks output identity and untouched storage around a strided view.
* `input_layouts` checks storage offsets and positive and zero input strides.
* `wide_rows` checks normalization across tiles with the row maxima placed far apart.
* `wide_strided_rows` repeats the stride and guard-cell tests on rows of 8199 elements, where a program that loops over tiles takes a different code path from the short rows.
* `empty_inputs` checks both types of empty axes and caller output identity.
* `one_fused_launch` counts kernel launches: exactly one at widths 1, 33 and 5000, none for an empty input. Without it, a call to `torch.softmax` would pass every other check.
* `rejects_invalid_metadata` checks input rank and float32 dtype and output shape, dtype and device.

## Five likely questions

1. **Why subtract a row maximum?** It is a common offset, so the softmax probabilities are unchanged and the largest exponential is one.
2. **Why use negative infinity for padding?** Its exponential is zero after a finite shift, so padding contributes no weight.
3. **How do you combine tile denominators?** Express both relative to the same new maximum by multiplying each contribution by the exponential of its old maximum minus the new one.
4. **Why check storage outside an output view?** Its logical elements can look correct while an unmasked lane overwrites adjacent data.
5. **What does the bandwidth ratio mean?** Effective softmax bandwidth counts the logical input and output bytes. It is divided by the measured bandwidth of a copy of the same shape, using CUDA events for both.
