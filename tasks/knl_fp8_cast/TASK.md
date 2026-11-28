# knl_fp8_cast: bit exact float32 to FP8 E4M3 and bfloat16 casts in NumPy

Camp: kernel. Difficulty: frontier. Estimated expert time: 75 minutes.

Write `solution.py`, using NumPy only (no `ml_dtypes`, no torch), with four vectorised functions:

```python
def float32_to_fp8_e4m3(x: np.ndarray, saturate: bool = False) -> np.ndarray      # uint8 codes
def fp8_e4m3_to_float32(codes: np.ndarray) -> np.ndarray                           # float32
def float32_to_bfloat16_bits(x: np.ndarray) -> np.ndarray                          # uint16 bit patterns
def bfloat16_bits_to_float32(bits: np.ndarray) -> np.ndarray                       # float32
```

Both formats are stored as their bit patterns in unsigned integers. FP8 E4M3 here is the OCP `e4m3fn`
format: 1 sign bit, 4 exponent bits with bias 7, 3 mantissa bits. Exponent field 0 is subnormal: the
value is `mantissa * 2^-9` (so the smallest positive value is `2^-9`, the largest subnormal is
`7 * 2^-9`, and the smallest normal is `2^-6`). There are no infinities. The largest finite value is
`448 = 1.75 * 2^8` (code `0x7E`). The codes `0x7F` and `0xFF` are NaN. bfloat16 is the top 16 bits of a
float32: 1 sign bit, 8 exponent bits, 7 mantissa bits, with infinities and NaN as in float32.

The starter is a working-looking version with several bugs.

## Requirements

* **R1 (decode).** `fp8_e4m3_to_float32` returns the exact value of every one of the 256 codes: `0x7F` and
  `0xFF` give NaN (any float32 NaN), `0x80` gives `-0.0` (sign bit set), every other code its exact value.
  `bfloat16_bits_to_float32` returns the float32 whose top 16 bits are `bits` and whose low 16 bits are zero,
  for all 65536 patterns: infinities, subnormals and signed zeros are exact, and every NaN pattern decodes to a
  NaN. Decoding is exact, so the comparison is bitwise for non-NaN values.
* **R2 (rounding).** `float32_to_fp8_e4m3` rounds the exact float32 value to the nearest E4M3 value, ties to
  the code with an even low mantissa bit, with no intermediate format. This includes the subnormal range
  (spacing `2^-9`), carries from the largest mantissa into the next exponent, and the carry from the largest
  subnormal into the smallest normal (the tie at `7.5 * 2^-9` goes to `0x08`, which is even). The tie at
  `2^-10` goes to zero, and anything smaller in magnitude, including float32 subnormals, rounds to zero.
* **R3 (overflow).** Finite inputs with `|x| <= 464` round to at most 448: 464 is the midpoint between 448
  and the unrepresentable next step 480, and a tie goes to the even code `0x7E`. Inputs with `|x| > 464` and
  both infinities overflow. With `saturate=False` an overflow gives the NaN code (R4). With `saturate=True` it
  gives `0x7E` (positive) or `0xFE` (negative), the largest finite value with the input's sign.
  `saturate` must be a `bool` or `np.bool_`, otherwise `TypeError`.
* **R4 (NaN and signed zero).** Every NaN input to either encoder, whatever its sign and payload, gives
  `0x7F` for FP8 (never `0xFF`) and `0x7FC0` for bfloat16. A NaN produced by overflow is also `0x7F`, for
  both signs of the input. For bfloat16 a NaN must not be rounded into an infinity or into a number: the
  rounding step is skipped for NaN, and its sign is not kept. `+0.0` encodes to `0`; `-0.0` encodes to `0x80` (FP8) or `0x8000` (bfloat16); every
  negative input that rounds to zero keeps the negative sign and encodes to `0x80`.
* **R5 (bfloat16 rounding).** `float32_to_bfloat16_bits` rounds the float32 bit pattern to its upper 16 bits,
  to nearest, ties to even (the result whose lowest bit is 0). Subnormals are kept, not flushed. A value
  within half a bfloat16 step of the float32 maximum rounds to infinity (`0x7F80` or `0xFF80`); infinities
  stay infinities.
* **R6 (shapes and types).** Every function accepts arrays of any number of dimensions, including 0-d and
  empty, in any memory layout (non-contiguous, negative strides, Fortran order, read-only), and returns a new
  array of the same shape that shares no memory with the input, with dtype `uint8`, `float32`, `uint16`,
  `float32` respectively. Inputs are never modified. A `TypeError` is raised when an encoder input is not an
  `np.ndarray` of dtype float32 (float64, integers, lists and Python scalars are all rejected), when
  `fp8_e4m3_to_float32` input is not `uint8`, or when `bfloat16_bits_to_float32` input is not `uint16`.
* **R7 (speed).** Each of the four functions handles `3 * 10**6` elements in at most 0.5 seconds (median of
  three timed calls, after one warm-up), so a Python loop per element does not qualify.
