# inf_kv_cache: a KV cache for batched attention with left padding, rotary positions, a sliding window and rollback

Camp: inference. Difficulty: frontier. Estimated expert time: 120 minutes.

Implement `CachedAttention` in `solution.py` using PyTorch (CPU, float64). It is one multi-head self-attention layer with a key/value cache, as used when a language model decodes token by token. The starter runs on simple cases and is wrong in several ways.

```python
class CachedAttention:
    def __init__(self, wq, wk, wv, wo, n_heads, window=None, rollback=0, rope_base=10000.0): ...
    def prefill(self, x, pad_mask) -> torch.Tensor      # (B, T, D) -> (B, T, D)
    def decode(self, x_chunk) -> torch.Tensor           # (B, L, D) -> (B, L, D)
    def truncate(self, n) -> None
    def lengths(self) -> list[int]                      # real tokens per row
    def cache_sizes(self) -> list[int]                  # cached tokens per row
```

`wq, wk, wv, wo` are `(D, D)` float64 tensors, used as `x @ w`. `x` and `x_chunk` are float64 tensors. `pad_mask` is a `(B, T)` bool tensor, `True` for a real token. `window` is `None` or an int `>= 1`. `rollback` is an int `>= 0`.

## The model that every output must equal

Take one row with `n` real tokens `x_0 ... x_{n-1}` (padding removed) and `dh = D / n_heads`. Token `i` has position `i`.

1. `q_i = x_i @ wq`, `k_i = x_i @ wk`, `v_i = x_i @ wv`. Head `h` uses columns `h*dh : (h+1)*dh` of each.
2. Rotary embedding on `q_i` and `k_i` (not on `v_i`), per head. For pair index `m` in `0 .. dh/2 - 1` let `angle = i * rope_base ** (-2*m/dh)`. The pair `(a, b) = (t[2m], t[2m+1])` becomes `(a*cos(angle) - b*sin(angle), a*sin(angle) + b*cos(angle))`. Neighbouring entries form a pair (interleaved, not split halves).
3. Query `i` may attend to key `j` when `j <= i` and, if `window` is not `None`, also `i - j < window`. So a window of 1 attends to the token itself only.
4. `score_ij = q_i . k_j / sqrt(dh)`, softmax over the allowed `j`, head output = sum of `p_ij * v_j`. Concatenate the heads and multiply by `wo`.

## Requirements

* **R1 (prefill).** `prefill(x, pad_mask)` returns a new `(B, T, D)` float64 tensor. Rows are independent and **left padded**: in each row of `pad_mask`, all `False` entries come before all `True` entries (a row may be all `False`). The value at every real position equals the model above applied to that row's real tokens only. The value at every padded position is exactly `0.0`, never NaN. Padded input values are arbitrary finite junk (magnitude up to `1e3`) and must not influence any real output. With a window, every output uses the full input of the call: the cache may be shortened afterwards (R5), but never before the outputs are computed. Outputs must match the model to absolute plus relative error `1e-10`. `prefill` starts a new sequence: whatever was cached before is discarded, and the batch size may change between calls.
* **R2 (positions).** The position of a real token is its index among the real tokens of its own row, so padding does not shift it. This holds across calls: the first token of a `decode` call has the position equal to that row's current `lengths()` entry. Rows with different padding have different positions at the same column. A row with no real tokens starts at position 0 on its first `decode`.
* **R3 (chunked decode).** `decode(x_chunk)` takes `L >= 1` new real tokens per row (no padding), for all rows, appends them to the cache and returns the model's outputs for exactly those `L` tokens, within `1e-10`. Queries in the chunk attend to the cached keys and to the earlier tokens of the same chunk, and never to later chunk tokens (the mask is rectangular, `L` by cached plus `L`). `L = 0` is allowed: it changes nothing and returns an empty `(B, 0, D)` tensor. Any split of a sequence into chunks gives the same outputs as feeding it in one piece.
* **R4 (window).** With `window = w` the attention rule of step 3 applies with absolute positions, however long the sequence has grown and however many keys were evicted. A decode chunk longer than `w` is allowed.
* **R5 (eviction and sizes).** `lengths()` is the number of real tokens each row has seen and not rolled back. `cache_sizes()` is the number of keys each row currently holds. Without a window nothing is ever evicted, so it equals `lengths()`. With a window, a cache holds a suffix of the row's tokens: after `prefill` the size is `min(n, window + rollback)` for a row with `n` real tokens, after `decode` of `L` tokens it is `min(old size + L, window + rollback)`, and after `truncate(n)` it is `old size - n`. Keys that were evicted are gone for good. The surplus of `rollback` tokens beyond `window` is what makes rolling back possible.
* **R6 (truncate).** `truncate(n)` removes the last `n` tokens of every row, as when a speculative draft is rejected. The next `decode` continues at the position `lengths()[row]` after the removal, and its outputs equal the model applied to the surviving tokens followed by the new ones. `truncate(0)` does nothing. It raises `ValueError`, leaving the state unchanged, when `n < 0`, when some row has fewer than `n` tokens, or (with a window) when it would leave some row holding fewer than `min(window, new length)` keys, since a later query would then miss keys it is entitled to. Truncate and decode may alternate any number of times.
* **R7 (state and inputs).** The constructor raises `ValueError` when `D` is not divisible by `n_heads`, when `dh` is odd, when `window` is not `None` and below 1, or when `rollback < 0`. `prefill` raises `ValueError` for a `pad_mask` of the wrong shape or one that is not left padded, and `decode` raises `ValueError` for a batch size or feature size that differs from the cache, and `RuntimeError` when no `prefill` has happened yet. A call that raises leaves the cache exactly as it was. Two instances share nothing. The caller's tensors (inputs and weights) are never modified, and returned tensors do not share memory with the cache and do not require grad.
