"""Reference values come from PyTorch softmax on the same device."""

from contextlib import contextmanager, suppress

import torch

from gauntlet import Check, checker, close, exact_equal, expect, is_tensor, raises, rng

# Triton loads its compiler at the first kernel launch. Load it before the solution is watched.
with suppress(ImportError):
    import triton.compiler.code_generator
    import triton.runtime.interpreter  # noqa: F401

CHECKS: list[Check] = []
check = checker(CHECKS)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def tensor(values):
    return torch.tensor(values, dtype=torch.float32, device=device())


def verify(sol, x, out=None):
    original = x.clone()
    expected = torch.softmax(original, dim=-1)
    result = sol.softmax(x) if out is None else sol.softmax(x, out=out)
    result = is_tensor(result, tuple(x.shape), torch.float32)
    expect(result.device == x.device, "output must remain on the input device")
    if out is not None:
        expect(result is out, "return the original out tensor")
    close(result, expected, atol=2e-7, rtol=5e-6, name="row probabilities")
    exact_equal(x, original, "input")


@check(req="R1,R3", proves="ordinary softmax probabilities by row", obvious=True)
def ordinary_rows(sol):
    x = torch.from_numpy(rng(14).normal(0, 2, size=(4, 8)).astype("float32")).to(device())
    verify(sol, x)


@check(req="R1,R2", proves="out-of-range lanes contribute no denominator mass")
def masked_negative_tail(sol):
    for n in (3, 5, 33):
        x = torch.from_numpy(rng(41 + n).uniform(-16, -10, size=(3, n)).astype("float32"))
        verify(sol, x.to(device()))


@check(req="R2", proves="large row offsets do not overflow or collapse the results")
def large_logits(sol):
    verify(
        sol,
        tensor(
            [
                [90_000, 89_999, 89_998, 89_997],
                [-90_000, -90_001, -90_002, -90_003],
                [75_000, -75_000, 75_000, 74_999],
            ]
        ),
    )


@check(req="R1", proves="a one-element row has probability exactly one within tolerance")
def single_column(sol):
    verify(sol, tensor([[12_300.0], [-99_999.0], [0.5], [-4.0]]))


@check(req="R2", proves="softmax accumulation keeps the fractional resolution of float32")
def float32_reduction(sol):
    # Repeated fractional weights amplify errors from rounding the weights before summing.
    x = tensor([[0.0] + [-0.3] * 15, [0.0] + [-1.03] * 15])
    verify(sol, x)


@check(req="R3,R2", proves="strided output writes stay within every row's logical elements")
def output_guard_cells(sol):
    x = tensor([[-10.0, -9.0, -12.0, -8.0, -11.0], [2, 9, 0, -1, 3]])
    sentinel = -17.0
    backing = torch.full((4, 35), sentinel, device=device(), dtype=torch.float32)
    out = backing[1:3, 3:13:2]
    guard = torch.ones_like(backing, dtype=torch.bool)
    guard[1:3, 3:13:2] = False
    verify(sol, x, out)
    exact_equal(backing[guard], torch.full_like(backing[guard], sentinel), "output guard cells")


@check(req="R3", proves="noncontiguous input offsets and zero-stride broadcast rows are respected")
def input_layouts(sol):
    backing = torch.from_numpy(rng(29).normal(size=(8, 20)).astype("float32")).to(device())
    saved = backing.clone()
    verify(sol, backing[1:7:2, 3:15:2])
    verify(sol, backing[1:2, 2:14:2].expand(4, -1))
    exact_equal(backing, saved, "input backing storage")


@check(req="R1,R2", proves="large softmax rows share one normalization across tiles")
def wide_rows(sol):
    x = torch.full((2, 16_387), -20, dtype=torch.float32, device=device())
    x[0, 0], x[0, 8_243], x[0, -1] = 2, 3, 4
    x[1, 17], x[1, -1] = 35, 35
    verify(sol, x)


@check(req="R1,R3", proves="strides and store masks also hold on rows wider than one tile")
def wide_strided_rows(sol):
    n = 8_199  # seven elements past a whole number of 1024-wide and 4096-wide tiles
    backing = torch.from_numpy(rng(77).normal(0, 3, size=(2, 3 * n)).astype("float32"))
    x = backing.to(device())[:, 1::3]
    # The guard cells around the last row include those an unmasked tail tile would reach.
    sentinel = -23.0
    room = torch.full((2, 2 * n + 2 * 4096), sentinel, device=device(), dtype=torch.float32)
    out = room[:, 1 : 1 + 2 * n : 2]
    guard = torch.ones_like(room, dtype=torch.bool)
    guard[:, 1 : 1 + 2 * n : 2] = False
    verify(sol, x, out)
    exact_equal(room[guard], torch.full_like(room[guard], sentinel), "guard cells")


@check(req="R3", proves="both empty axes return correctly and retain a supplied output view")
def empty_inputs(sol):
    for shape in ((0, 7), (3, 0), (0, 0)):
        x = torch.empty(shape, dtype=torch.float32, device=device())
        verify(sol, x)
        verify(sol, x, torch.empty_like(x))


@contextmanager
def counted_launches():
    """Count kernel[grid](...) calls, which both the CUDA and the interpreter backend go through."""
    from triton.runtime.jit import KernelInterface

    original = KernelInterface.__getitem__
    launches = []

    def counting(self, grid):
        launch = original(self, grid)

        def call(*args, **kwargs):
            launches.append(grid)
            return launch(*args, **kwargs)

        return call

    KernelInterface.__getitem__ = counting
    try:
        yield launches
    finally:
        KernelInterface.__getitem__ = original


@check(req="R2", proves="exactly one kernel runs, whatever the width, and none on empty input")
def one_fused_launch(sol):
    for n, launches_wanted in ((1, 1), (33, 1), (5000, 1), (0, 0)):
        x = torch.from_numpy(rng(60 + n).normal(size=(2, n)).astype("float32")).to(device())
        with counted_launches() as launches:
            sol.softmax(x)
        exact_equal(len(launches), launches_wanted, f"kernel launches at width {n}")


@check(req="R4", proves="bad input and output tensor metadata raise ValueError")
def rejects_invalid_metadata(sol):
    x = tensor([[0, 1, 2]])
    raises(ValueError, sol.softmax, x[0])
    raises(ValueError, sol.softmax, x[None, :])
    raises(ValueError, sol.softmax, x.double())
    raises(ValueError, sol.softmax, x, out=x.double())
    raises(ValueError, sol.softmax, x, out=x.T.contiguous())
    raises(ValueError, sol.softmax, x, out=torch.empty(x.shape, dtype=x.dtype, device="meta"))
    raises(ValueError, sol.softmax, x[:, :0], out=x.double()[:, :0])
