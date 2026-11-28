"""Reduce per-lane maxima across stripes before computing the normalized values."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _striped(
        Source,
        Dest,
        width,
        sr,
        sc,
        dr,
        dc,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        lane = tl.arange(0, BLOCK).to(tl.int64)
        source = Source + row * sr
        dest = Dest + row * dr
        lane_max = tl.full((BLOCK,), -float("inf"), tl.float32)
        for offset in range(0, width, BLOCK):
            col = offset + lane
            v = tl.load(source + col * sc, mask=col < width, other=-float("inf"))
            lane_max = tl.maximum(v, lane_max)
        peak = tl.max(lane_max, axis=0)
        lane_sum = tl.full((BLOCK,), 0.0, tl.float32)
        for offset in range(0, width, BLOCK):
            col = offset + lane
            v = tl.load(source + col * sc, mask=col < width, other=-float("inf"))
            lane_sum += tl.exp(v - peak)
        denom = tl.sum(lane_sum, axis=0)
        for offset in range(0, width, BLOCK):
            col = offset + lane
            keep = col < width
            v = tl.load(source + col * sc, mask=keep, other=-float("inf"))
            tl.store(dest + col * dc, tl.exp(v - peak) / denom, mask=keep)


def softmax(x, *, out=None):
    if x.ndim != 2 or x.dtype != torch.float32:
        raise ValueError("expected a matrix of float32 logits")
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise ValueError("invalid output view")
    if x.numel():
        if triton is None:
            raise RuntimeError("Triton is required for nonempty input")
        rows, columns = x.shape
        block = min(512, triton.next_power_of_2(columns))
        _striped[(rows,)](x, out, columns, *x.stride(), *out.stride(), BLOCK=block)
    return out
