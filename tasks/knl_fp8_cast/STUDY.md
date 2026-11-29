# Study notes: knl_fp8_cast

## The concept
Low precision training stores tensors in 8 and 16 bit formats. Two of them matter here. bfloat16 is the top half of a float32: the same 8 exponent bits, 7 mantissa bits. FP8 E4M3 (the OCP `e4m3fn` flavour) has 4 exponent bits, 3 mantissa bits, no infinities, and spends the top code of the top exponent on NaN, so its largest value is 448 and not 480. A cast to either format is a rounding problem on the bit pattern, and a kernel that is "close" is wrong: two machines that disagree on one tie in a billion produce different checkpoints.

## Why the naive approach fails
The obvious versions each break on a rule that random data never exercises.
* Truncating the float32 to 16 bits is not rounding. Adding `0x8000` is round half up, not half to even. Adding `0x7FFF` plus the lowest kept bit is correct, but it carries a NaN with a small payload into the infinity pattern unless NaN is handled first.
* Going float32 to float16 to FP8 rounds twice. The first rounding can land exactly on a tie of the second.
* `round(x / 2^e * 8)` in Python rounds the mantissa to even, but the FP8 subnormal range (spacing `2^-9`) and the carry from `7 * 2^-9` into `2^-6` need their own treatment, and the tie at `2^-10` goes to zero.
* Clipping at 448 is wrong in two directions: the real overflow boundary is the midpoint 464 (a tie that goes to the even code 448), and with `saturate=False` an overflow must give NaN, not 448.
* The NaN code has no sign: `0x7F` for every NaN, and for overflow of either sign. A sign bit OR-ed on last produces `0xFF`.
* `x < 0` is false for `-0.0`, so the sign of zero is lost. Negative values that round to zero must keep the sign.
* `ravel()` in memory order (`order="K"`) is silent corruption on transposed, Fortran-ordered or negative-stride views. `np.clip(x, out=x)` changes the caller's array and fails on read-only data.

## What each check proves
* `typical_values`: ordinary values round correctly, and every finite FP8 code survives a round trip. The test everyone writes.
* `decode_exhaustive`: all 256 FP8 codes and all 65536 bfloat16 patterns decode exactly (bitwise), `0x80` is `-0.0`, and only `0x7F` and `0xFF` are NaN.
* `fp8_ties_and_neighbours`: hand values (every kind of tie), then every midpoint between adjacent codes and its two float32 neighbours, for both signs and both `saturate` values.
* `fp8_random_with_near_ties`: random patterns across 24 binades with mantissas chosen to sit on or next to ties, against exact Fraction arithmetic.
* `fp8_overflow_and_saturate`: 447 to 480, the 464 tie and its neighbours, infinities, both flags and both signs, NaN for overflow, `TypeError` for a non-bool flag, and an unmodified input.
* `nan_handling`: every NaN sign and payload gives `0x7F` (FP8) or `0x7FC0` (bfloat16), and its neighbours are unharmed.
* `signed_zero`: `-0.0` and negative values that round to zero keep the sign in both formats.
* `bf16_rounding`: tie to even, carries into the exponent and into infinity at the float32 maximum, subnormals kept, checked on all 65536 upper halves against six different low halves.
* `torch_oracle_fp8`, `torch_oracle_bf16`: a second, independent implementation (torch's casts) agrees where its conventions match ours. NaN inputs are never compared with torch, because its NaN bits depend on the CPU path (scalar 0x7FC0, AVX2 vector 0xFFFF, AVX512-BF16 sign and payload kept); in the bfloat16 oracle batch they are checked against the R4 constant 0x7FC0 instead.
* `layouts_and_types`: 0-d, empty, strided, negative-stride, Fortran, read-only and broadcast inputs, new outputs, untouched inputs, and a `TypeError` for every wrong dtype.
* `speed_floor`: three million elements per function in half a second, which rules out a Python loop.

## Five likely questions
1. **Why does adding `0x7FFF + lsb` round to nearest even?** The low 16 bits are the dropped part. Adding `0x7FFF` carries exactly when the dropped part is above half. At exactly half it carries only if the kept part is odd, which is what the extra `lsb` supplies. The carry flows into the exponent field, so the largest finite values round up to infinity by themselves.
2. **Why is 464 an overflow tie and not an overflow?** In `e4m3fn` the code that would hold 480 is NaN. 464 sits halfway between 448 and that missing 480. A tie goes to the even code, and `0x7E` is even, so 464 stays 448. Anything above 464 is nearer to the missing value, so it overflows.
3. **Why is double rounding dangerous?** A float16 intermediate has 11 bits, FP8 has 4. A float32 just below an FP8 tie can round up to exactly the tie in float16, and then round the wrong way in FP8. The error needs the two roundings to line up, so random data hides it.
4. **What should a NaN encode as, and why does it matter?** One canonical code. If the code depends on the sign or payload, two bit-identical tensors can hash differently after a cast, and a negative NaN becomes the code `0xFF`, which some decoders treat as a different NaN.
5. **How did you get ground truth?** Exact `Fraction` arithmetic over the 256 E4M3 values for FP8, float64 distances to the two neighbours for bfloat16, and torch's casts as a second opinion. Torch saturates and keeps the NaN sign, so it is used only where its conventions match ours. An early version of the grader lost `-0.0` in the truth table because a Fraction has no negative zero.
