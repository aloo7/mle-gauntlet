# knl_online_softmax: FlashAttention-style tiled attention in NumPy

Camp: kernel. Difficulty: frontier. Estimated expert time: 90 minutes.

Write `solution.py`, using NumPy only, with one function:

```python
def tiled_attention(
    q: np.ndarray,                      # (B, H, Nq, D)
    k: np.ndarray,                      # (B, H, Nk, D)
    v: np.ndarray,                      # (B, H, Nk, Dv)
    block_q: int,
    block_k: int,
    causal: bool = False,
    key_padding_mask: np.ndarray | None = None,   # (B, Nk) bool, True = the key may be attended
    scale: float | None = None,         # default 1 / sqrt(D)
) -> np.ndarray                         # (B, H, Nq, Dv)
```

It computes softmax attention, `softmax(scale * q @ k^T) @ v`, one query block against one key block at a
time, the way a fused attention kernel does. The full `Nq x Nk` score matrix must never exist. The starter
is a working-looking version that materialises it and is wrong in several other ways.

`q`, `k`, `v` share one dtype, float32 or float64. Entries of `q`, `k`, `v` are finite, except at the key
positions that R5 allows to hold garbage. `Nq` and `Nk` may differ and may be 0. `block_q` and `block_k`
are the tile sizes: ints that are at least 1, unrelated to `Nq`, `Nk` or each other, and possibly larger
than the sequence.

## Requirements

* **R1 (value).** For float64 input, every output entry is within `|got - want| <= 1e-12 + 1e-10 * |want|`
  of the exact attention, where `want` is the softmax over the allowed keys of the row (R4, R5) in float64.
  Row `i` of head `(b, h)` is `sum_j w_ij * v_j` with `w_ij = exp(s_ij - m_i) / sum_j' exp(s_ij' - m_i)`,
  `s_ij = scale * dot(q_i, k_j)`.
* **R2 (every tile size).** The R1 bound holds for every `block_q >= 1` and `block_k >= 1`: sizes that do
  not divide `Nq` or `Nk`, sizes of 1, and sizes larger than the sequence. A call with a block size below 1
  or not an integer (`True` and floats such as `2.5` are not integers here) raises `ValueError`.
* **R3 (stability).** Logits of any magnitude up to `1e4` after scaling must give the R1 result, with no
  overflow, no NaN and no floating point warning: the function is called under `np.errstate(all="raise")`
  with `under="ignore"` (underflow of `exp` to 0 is expected). The row maximum may move to a later tile, or
  stay in the first one. When the maximum changes between key tiles, the running denominator and the running
  numerator must both be rescaled to the new maximum.
* **R4 (causal).** With `causal=True`, query `i` may attend to key `j` only if `j <= i + (Nk - Nq)`: the
  query positions are aligned to the end of the key positions, as when `Nq` new tokens follow `Nk - Nq`
  cached ones. For `Nq > Nk` the first `Nq - Nk` queries see no key at all (R5). With `causal=False` every
  key is allowed.
* **R5 (masking).** With `key_padding_mask`, key `j` of batch row `b` is allowed only if
  `key_padding_mask[b, j]` is True, for every query and every head, in combination with `causal`. A query
  row with no allowed key (everything masked, or `Nk == 0`) gives an output row of exactly `0.0`, never NaN,
  and without a warning. `Nq == 0` returns an array of shape `(B, H, 0, Dv)`. The `k` and `v` entries at
  positions where the mask is False may hold NaN or `+-inf` (padding is often uninitialised); they must not
  influence the output or raise a warning. Whole key tiles may be masked, including the first ones.
* **R6 (memory).** Peak memory is O(output + tile), not O(Nq * Nk). The grader measures
  `tracemalloc` peak allocation during the call, above the level at entry, on float64 inputs, and requires
  `peak <= 4 * out_bytes + 16 * tile_bytes + 256 KiB`, where `out_bytes = B * H * Nq * Dv * 8` and
  `tile_bytes = B * H * block_q * block_k * 8`. The shape used is one head with `Nq = 1024`, `Nk = 8192`,
  `D = Dv = 8`, `block_q = block_k = 128`, `causal=True` and a padding mask: the budget is 2.5 MiB,
  the full score matrix would be 64 MiB, and a full row strip of one query block would be 8 MiB. Masks and
  anything else of size `Nq * Nk` count, so they too must be built per tile.
* **R7 (dtype and precision).** The result is a new `np.ndarray` (it does not share memory with any input)
  of the dtype of `q`, shape `(B, H, Nq, Dv)`. Float32 input gives float32 output within
  `|got - want| <= 1e-6 + 1e-6 * |want|` of the float64 attention computed from the same float32 values.
  The inputs, including the mask, are never modified.
* **R8 (scale and arguments).** `scale=None` means `1 / sqrt(D)`; any other float is used as given,
  including `0.0` (uniform weights over the allowed keys) and negative values. These raise `ValueError`:
  any of `q`, `k`, `v` not a 4-D `np.ndarray`; `B` or `H` differing between them; `D` differing between `q`
  and `k`; `Nk` differing between `k` and `v`; a mask whose shape is not `(B, Nk)` or whose dtype is not
  bool. A dtype that is not one shared float32 or float64 raises `TypeError`.
