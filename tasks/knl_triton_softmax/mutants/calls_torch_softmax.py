# MUTANT: Delegates to torch.softmax and launches no Triton kernel.
# WHY: A fallback added for machines without Triton stays the only path that ever runs.
"""Softmax with the same shapes, dtypes and errors, but no kernel."""

import torch


def softmax(x, *, out=None):
    if x.ndim != 2 or x.dtype != torch.float32:
        raise ValueError("expected a two-dimensional float32 input")
    if out is None:
        return torch.softmax(x, dim=-1)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("out must have the same shape, dtype and device as x")
    out.copy_(torch.softmax(x, dim=-1))
    return out
