"""Measure effective softmax bandwidth against a same-shape device copy on CUDA."""

import argparse
import json
from pathlib import Path

import torch
from reference import softmax


def _elapsed_seconds(operation, iterations):
    for _ in range(12):
        operation()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / (1000 * iterations)


def measure(rows=4096, columns=4093, iterations=100):
    if not torch.cuda.is_available():
        return None
    x = torch.randn((rows, columns), device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    used = 2 * x.numel() * x.element_size()  # Input bytes and output bytes per invocation.
    copy_seconds = _elapsed_seconds(lambda: out.copy_(x), iterations)
    softmax_seconds = _elapsed_seconds(lambda: softmax(x, out=out), iterations)
    return {
        "rows": rows,
        "columns": columns,
        "iterations": iterations,
        "bytes_per_call": used,
        "copy_bytes_per_second": used / copy_seconds,
        "softmax_effective_bytes_per_second": used / softmax_seconds,
        "copy_bandwidth_fraction": copy_seconds / softmax_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--columns", type=int, default=4093)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("softmax_bandwidth.json"))
    options = parser.parse_args()
    if min(options.rows, options.columns, options.iterations) < 1:
        parser.error("rows, columns and iterations must be positive")
    results = measure(options.rows, options.columns, options.iterations)
    if results is None:
        print("Skipped: CUDA is unavailable.")
        return
    options.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
