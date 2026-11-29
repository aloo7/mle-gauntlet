# Study notes: cmp_int8

## The concept
An int8 inference engine stores weights and activations as small integers plus a floating point scale, and does the layer itself in integers: `int8 x int8` products summed in an `int32` accumulator, a bias added in the accumulator's units, and then one multiplication by the real number `m = (x_scale * w_scale) / y_scale` to bring the sum into the output's int8 range. The engine has no floating point unit in that last step, so `m` is stored as a 31-bit integer `mult` and a right shift. The same numbers must come out of every runtime, bit for bit, so every rounding rule is part of the contract.

## Why the naive approach fails
Nothing here is hard individually. The task fails people through the interactions.

* NumPy's `int8 @ int8` accumulates in `int8` and wraps, silently. A float32 matmul looks exact and is exact only below `2**24`, which a 4096-term dot product of codes can pass many times over.
* There are two rounding rules, on purpose. Weights and bias round half to even (`np.rint`). The requantisation rounds half away from zero, as TFLite and gemmlowp do. Using one rule for both, or `(v + half) >> shift` on a signed product (which rounds negative ties up), is wrong on exactly the half-integers, and a power-of-two multiplier makes half of all accumulators land on one.
* The range is `[-127, 127]`, not `[-128, 127]`. Symmetric quantisation keeps zero at zero and negation exact.
* `acc * mult` needs about 62 bits. In int32 it wraps, and in float32 or float64 it is not the integer recipe.
* The 31-bit multiplier is only accurate to about `2**-32`. That is invisible on random data and visible on the one accumulator that sits within `2**-32` of a rounding edge. A float requantisation with the real `m` is the natural shortcut and differs from the specified integers there.
* The scale of a zero channel is `0 / 127 = 0`, and `w / 0` is NaN. The usual repair, `max(amax, eps)`, zeroes out a channel that is merely tiny.
* `axis` in `quantize_weight` is any axis of an n-d array. Code that reshapes instead of moving the axis is only right for axis 0.

## What each check proves
* `weights_match_exact_rationals`: the ordinary case, against exact rational rounding. The test everyone writes.
* `weight_ties_round_half_even`: exact half-integers of both signs, at scale 1 and at scale `1/8`, round to even, so `2.5` becomes `2` and `126.5` becomes `126`.
* `weight_axes_and_dtypes`: every axis of a 4-d array, negative axes, float32 and float64 input, channels of very different magnitude.
* `zero_and_tiny_channels`: zero channels get scale 1, channels of size `1e-12` and `1e-300` keep their own scale, and no warning is raised under `errstate(all="raise")`.
* `activation_codes_and_saturation`: a given scale, ties, `127.5` and `-127.5`, huge values, n-d shapes; nothing reaches `-128`.
* `activation_dynamic_scale`: `amax / 127` bit for bit, `1.0` for zeros and empty arrays, and `ValueError` for bad scales.
* `multiplier_decomposition`: 70 multipliers including the two ties in the 31-bit rounding, the carry into `2**31` that needs renormalising, both ends of the range, and eight inputs that must raise.
* `accumulator_is_exact`: 65536 terms of `127 * 127`, plus dot products just above `2**24` cancelled by a bias so the exact accumulator is `1`: only an exact integer accumulator gives the answer.
* `bias_is_quantised_to_int32`: bias ties round half to even, a bias beyond the int32 range clips instead of wrapping or failing.
* `requant_ties_round_away`: with power-of-two multipliers every other accumulator is a tie, and hand values `+-1, +-3, +-5` give `+-1, +-2, +-3`.
* `requant_is_fixed_point_not_float`: the grader searches, with exact fractions, for accumulators where the real multiplier and the 31-bit one round differently, and requires the integer answer.
* `requant_float64_with_quantised_multiplier`: six hardcoded accumulator and multiplier pairs where the product needs 55 to 62 bits and sits just below a rounding edge, so float64 rounds it onto the edge and gives one more than the integer recipe. This catches a float requantisation that uses the 31-bit multiplier, which agrees with the integer recipe everywhere the product fits in 53 bits. The grader re-verifies each pair against its own float model before using it.
* `output_saturates_symmetrically`: outputs beyond the range clip to `+-127`, and a sum of dot product and bias beyond int32 saturates instead of changing sign.
* `bad_inputs_raise`: wrong dtypes raise `TypeError`, wrong shapes, scales and multipliers raise `ValueError`, inputs are left alone, `N = 0` works.
* `dequantised_output_tracks_float`: the scales are applied in the right direction, within the bound in the spec.

## Five likely questions
1. **Why two rounding rules?** Quantising a tensor is an offline, one-time step and uses the numerically default `rint`. The requantiser sits on the hot path of an integer-only runtime, where adding half and shifting the magnitude is cheap and sign-symmetric, so that is what runtimes standardise on. A reviewer should insist on both and on writing them down.
2. **Why is the range `-127..127` and not `-128..127`?** A symmetric range keeps `quantize(-x) == -quantize(x)`, zero exactly zero, and lets the scale be `amax / 127` for both signs. `-128` is one more code that nothing can reach by scaling, and it makes `abs` overflow.
3. **Why `acc * mult` in int64?** `acc` is up to `2**31` and `mult` is up to `2**31`, so the product needs 62 bits. In int32 it wraps. In float64 it is exact only below `2**53`, and the rounding of a float multiply is not the rounding the spec writes down.
4. **Why store the multiplier as an integer and a shift?** The target hardware has an integer multiplier and a barrel shifter and no floating point on the inference path, and the result must be reproducible across devices. `frexp` normalises `m` into `[0.5, 1)`, 31 bits of mantissa keep a relative error of `2**-32`, and the shift carries the exponent.
5. **How do you know the int32 accumulator is safe?** `127 * 127 = 16129`, so `K` terms reach `16129 * K`. That stays under `2**31` for `K <= 133,000`, which is why the spec caps `K` at 65536. The bias addition can still leave the range, which is why the accumulator saturates.
