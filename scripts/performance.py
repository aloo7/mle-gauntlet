"""Measure the reference solutions of the memory and throughput tasks on this machine.

Usage: python scripts/performance.py [--write]
Memory is the tracemalloc peak of the call (NumPy reports its buffers to tracemalloc). Times are the
median of warmed-up repeats. With --write the result goes to results/performance.json.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from gauntlet import median_time, peak_bytes
from gauntlet.report import write_json
from gauntlet.spec import repo_root

ROOT = repo_root()
MIB = 2**20


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"perf_{path.parent.name}_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference(task: str) -> ModuleType:
    return load(ROOT / "tasks" / task / "reference.py")


def row(task: str, what: str, result: str, **raw: float) -> dict[str, Any]:
    return {"task": task, "what": what, "result": result, "raw": raw}


def online_softmax() -> list[dict[str, Any]]:
    g = np.random.default_rng(0)
    nq, nk, d = 2048, 8192, 16
    q, k, v = (g.normal(size=(1, 1, n, d)) for n in (nq, nk, nk))

    def full() -> np.ndarray:
        s = q @ k.swapaxes(-1, -2) / np.sqrt(d)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        out: np.ndarray = (s / s.sum(axis=-1, keepdims=True)) @ v
        return out

    sol = reference("knl_online_softmax")
    naive, want = peak_bytes(full)
    tiled, got = peak_bytes(lambda: sol.tiled_attention(q, k, v, 128, 128))
    err = float(np.abs(got - want).max())
    return [
        row(
            "knl_online_softmax",
            f"Tiled attention, {nq} x {nk} scores: peak memory",
            f"{tiled / MIB:.2f} MiB against {naive / MIB:.0f} MiB for full attention "
            f"({naive / tiled:.0f} times less), largest difference {err:.1e}",
            tiled_bytes=tiled,
            full_bytes=naive,
            max_abs_difference=err,
        )
    ]


def ce_memory() -> list[dict[str, Any]]:
    g = np.random.default_rng(0)
    n, v, d, chunk = 4096, 4096, 16, 32
    h = g.normal(size=(n, d)).astype(np.float32)
    w = g.normal(size=(v, d)).astype(np.float32) * np.float32(0.3)
    t = g.integers(0, v, size=n)

    def full() -> tuple[float, np.ndarray, np.ndarray]:
        z = h @ w.T
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        loss = float(-np.log(p[np.arange(n), t]).mean())
        p[np.arange(n), t] -= 1
        p /= n
        return loss, p @ w, p.T @ h

    sol = reference("knl_ce_memory")
    naive, (want, _, _) = peak_bytes(full)
    lean, (got, _, _) = peak_bytes(lambda: sol.chunked_cross_entropy(h, w, t, chunk=chunk))
    return [
        row(
            "knl_ce_memory",
            f"Cross entropy and gradients, {n} tokens x {v} classes: peak memory",
            f"{lean / MIB:.2f} MiB against {naive / MIB:.0f} MiB with full logits "
            f"({naive / lean:.0f} times less), losses differ by {abs(got - want):.1e}",
            chunked_bytes=lean,
            full_bytes=naive,
            loss_difference=abs(got - want),
        )
    ]


def fp8() -> list[dict[str, Any]]:
    g = np.random.default_rng(0)
    n = 3 * 10**6
    x = (g.normal(size=n) * 30).astype(np.float32)
    sol = reference("knl_fp8_cast")
    t = median_time(lambda: sol.float32_to_fp8_e4m3(x), repeats=7, warmup=2)
    return [
        row(
            "knl_fp8_cast",
            "float32 to FP8 E4M3 in NumPy: throughput",
            f"{n / t / 1e6:.0f} million elements per second",
            elements_per_second=n / t,
        )
    ]


def logsumexp() -> list[dict[str, Any]]:
    x = np.random.default_rng(0).normal(0, 5, size=(10, 4000))
    sol = reference("knl_logsumexp")
    slow = load(ROOT / "tasks" / "knl_logsumexp" / "mutants" / "decimal_loop.py")
    fast_t = median_time(lambda: sol.logsumexp(x, axis=1), repeats=7, warmup=2)
    slow_t = median_time(lambda: slow.logsumexp(x, axis=1), repeats=3, warmup=0)
    return [
        row(
            "knl_logsumexp",
            "logsumexp within 0.75 ulp, double-double arrays against a Decimal loop: time",
            f"{fast_t * 1e3:.1f} ms against {slow_t * 1e3:.0f} ms, "
            f"{slow_t / fast_t:.0f} times faster",
            reference_seconds=fast_t,
            decimal_seconds=slow_t,
        )
    ]


def topk() -> list[dict[str, Any]]:
    g = np.random.default_rng(0)
    q, c = g.normal(size=(32, 16)), g.normal(size=(4000, 16))
    sol = reference("knl_topk_throughput")

    def loop() -> list[list[int]]:
        out = []
        for row_q in q:
            pairs = sorted((-float(np.dot(row_q, row_c)), j) for j, row_c in enumerate(c))
            out.append([j for _, j in pairs[:10]])
        return out

    fast_t = median_time(lambda: sol.topk_inner_product(q, c, 10, 1000), repeats=9, warmup=2)
    slow_t = median_time(loop, repeats=3, warmup=1)
    same = bool(np.array_equal(sol.topk_inner_product(q, c, 10, 1000)[0], np.array(loop())))
    return [
        row(
            "knl_topk_throughput",
            "Exact blocked top-10, 32 queries x 4000 rows, against a Python loop: time",
            f"{fast_t * 1e3:.2f} ms against {slow_t * 1e3:.0f} ms, {slow_t / fast_t:.0f} times "
            f"faster, same indices: {same}",
            reference_seconds=fast_t,
            loop_seconds=slow_t,
            same_indices=float(same),
        )
    ]


def minhash_rates() -> list[dict[str, Any]]:
    """Recall and false positive rate of the banding itself, before exact verification.

    Every pair is two sets of 300 hashes that share exactly `shared` of them, so its Jaccard
    similarity is known by construction.
    """
    sol = reference("dat_minhash")
    g = np.random.default_rng(0)
    threshold, num_perm, size, trials = 0.8, 128, 300, 400
    a, b = sol.make_params(num_perm, 0)
    bands, rows = sol.choose_bands(threshold, num_perm)

    def rate(jaccard: float) -> tuple[float, float]:
        shared = round(2 * size * jaccard / (1 + jaccard))
        hits = 0
        for _ in range(trials):
            pool = g.integers(0, sol.MERSENNE_P, size=2 * size - shared, dtype=np.uint64)
            x, y = pool[:size], pool[size - shared :]
            sigs = np.stack([sol.minhash(x, a, b), sol.minhash(y, a, b)])
            hits += bool(sol.candidate_pairs(sigs, bands, rows))
        return hits / trials, shared / (2 * size - shared)

    above = [rate(j) for j in (0.85, 0.9, 0.95)]
    below = [rate(j) for j in (0.5, 0.6, 0.7)]
    text = ", ".join(f"{r:.3f} at {j:.2f}" for r, j in above)
    text_fp = ", ".join(f"{r:.3f} at {j:.2f}" for r, j in below)
    return [
        row(
            "dat_minhash",
            f"LSH candidates at Jaccard threshold {threshold} ({bands} bands of {rows}), "
            f"{trials} pairs per point",
            f"recall {text}; false positive rate {text_fp}; exact verification then drops "
            "every false positive",
            **{f"recall_at_{j:.3f}": r for r, j in above},
            **{f"false_positive_rate_at_{j:.3f}": r for r, j in below},
        )
    ]


SUITE: list[Callable[[], list[dict[str, Any]]]] = [
    online_softmax,
    ce_memory,
    fp8,
    logsumexp,
    topk,
    minhash_rates,
]


def main() -> int:
    rows = [r for fn in SUITE for r in fn()]
    machine = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
    machine += f"NumPy {np.__version__}"
    for r in rows:
        print(f"{r['task']:<22}{r['what']}: {r['result']}")
    print(machine)
    if "--write" in sys.argv:
        write_json(
            ROOT / "results" / "performance.json", {"machine": machine, "measurements": rows}
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
