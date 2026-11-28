# MUTANT: One kernel writes the unnormalised weights and a second kernel divides them by their sum.
# WHY: The textbook split is easier to write, and its values are right, but every row crosses memory twice.
"""Softmax as two kernels with the weights stored in between."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _weights(X, Y, n, xr, xc, yr, yc, TILE: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, TILE).to(tl.int64)
        valid = col < n
        values = tl.load(X + row * xr + col * xc, mask=valid, other=-float("inf"))
        weights = tl.exp(values - tl.max(values, axis=0))
        tl.store(Y + row * yr + col * yc, weights, mask=valid)

    @triton.jit
    def _normalise(Y, n, yr, yc, TILE: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, TILE).to(tl.int64)
        valid = col < n
        weights = tl.load(Y + row * yr + col * yc, mask=valid, other=0.0)
        tl.store(Y + row * yr + col * yc, weights / tl.sum(weights, axis=0), mask=valid)


def softmax(x, *, out=None):
    if x.ndim != 2 or x.dtype != torch.float32:
        raise ValueError("expected a two-dimensional float32 input")
    if out is None:
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    elif out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have the same shape, dtype and device as x")
    batch, n = x.shape
    if x.numel() == 0:
        return out
    if triton is None:
        raise RuntimeError("Triton is required for nonempty input")
    tile = triton.next_power_of_2(n)
    _weights[(batch,)](x, out, n, *x.stride(), *out.stride(), TILE=tile)
    _normalise[(batch,)](out, n, *out.stride(), TILE=tile)
    return out
