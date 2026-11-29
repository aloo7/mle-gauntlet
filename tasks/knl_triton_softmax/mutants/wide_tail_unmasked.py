# MUTANT: With a caller buffer, the last tile of a wide row is stored without a mask.
# WHY: The next row overwrites the damage, so only guard cells after the row reveal it.
"""Vector softmax for ordinary widths and an online row reduction for wide inputs."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _row_softmax(
        X,
        Y,
        n,
        x_row_stride,
        x_col_stride,
        y_row_stride,
        y_col_stride,
        TILE: tl.constexpr,
        SINGLE: tl.constexpr,
        CALLER_BUFFER: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, TILE).to(tl.int64)
        x = X + row * x_row_stride
        y = Y + row * y_row_stride

        if SINGLE:
            valid = lane < n
            values = tl.load(x + lane * x_col_stride, mask=valid, other=-float("inf"))
            weights = tl.exp(values - tl.max(values, axis=0))
            probs = weights / tl.sum(weights, axis=0)
            tl.store(y + lane * y_col_stride, probs, mask=valid)
        else:
            row_max = tl.full((1,), -float("inf"), tl.float32)
            row_sum = tl.full((1,), 0.0, tl.float32)
            for start in range(0, n, TILE):
                col = start + lane
                values = tl.load(x + col * x_col_stride, mask=col < n, other=-float("inf"))
                combined_max = tl.maximum(row_max, tl.max(values, axis=0))
                # Express the existing denominator relative to the new maximum.
                row_sum = row_sum * tl.exp(row_max - combined_max) + tl.sum(
                    tl.exp(values - combined_max), axis=0
                )
                row_max = combined_max

            for start in range(0, n, TILE):
                col = start + lane
                valid = col < n
                values = tl.load(x + col * x_col_stride, mask=valid, other=-float("inf"))
                probs = tl.exp(values - row_max) / row_sum
                if CALLER_BUFFER:
                    tl.store(y + col * y_col_stride, probs)
                else:
                    tl.store(y + col * y_col_stride, probs, mask=valid)


def softmax(x, *, out=None):
    if x.ndim != 2 or x.dtype != torch.float32:
        raise ValueError("expected a two-dimensional float32 input")
    caller_buffer = out is not None
    if out is None:
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    elif out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have the same shape, dtype and device as x")
    batch, n = x.shape
    if x.numel() == 0:
        return out
    if triton is None:
        raise RuntimeError("Triton is required for nonempty input")
    single = n <= 4096
    tile = triton.next_power_of_2(n) if single else 1024
    _row_softmax[(batch,)](
        x, out, n, *x.stride(), *out.stride(), TILE=tile, SINGLE=single, CALLER_BUFFER=caller_buffer
    )
    return out
