"""Backend properties run on CUDA or with Triton's Linux interpreter."""

import importlib.util
import os

import pytest
import torch
from _support import reference
from hypothesis import given, settings
from hypothesis import strategies as st

ref = reference("knl_triton_softmax")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
requires_triton = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None
    or (DEVICE == "cpu" and os.environ.get("TRITON_INTERPRET") != "1"),
    reason="Triton CUDA or its CPU interpreter is required",
)
shapes = st.tuples(st.integers(1, 4), st.integers(1, 64))


@requires_triton
@settings(max_examples=8, deadline=None)
@given(shapes, st.integers(-20, 20))
def test_rows_match_torch_and_sum_to_one(shape, shift):
    rows, columns = shape
    x = torch.arange(rows * columns, dtype=torch.float32, device=DEVICE).view(shape) / 9 + shift
    answer = ref.softmax(x)
    torch.testing.assert_close(answer, x.softmax(-1), atol=2e-7, rtol=5e-6)
    torch.testing.assert_close(answer.sum(-1), torch.ones(rows, device=DEVICE), atol=3e-6, rtol=0)


@requires_triton
@settings(max_examples=8, deadline=None)
@given(shapes, st.integers(-10000, 10000))
def test_adding_a_row_constant_does_not_change_probabilities(shape, offset):
    rows, columns = shape
    x = (torch.arange(rows * columns, dtype=torch.float32, device=DEVICE) % 11).view(shape)
    shifted = x + offset * torch.arange(1, rows + 1, dtype=x.dtype, device=x.device)[:, None]
    torch.testing.assert_close(ref.softmax(shifted), ref.softmax(x), atol=2e-7, rtol=5e-6)


@requires_triton
@settings(max_examples=8, deadline=None)
@given(shapes, st.integers(2, 4))
def test_strided_output_leaves_guards_intact(shape, stride):
    rows, columns = shape
    source = torch.arange(rows * columns, dtype=torch.float32, device=DEVICE).view(shape)
    buffer = torch.full((rows, stride * columns + 1), -76.0, device=DEVICE)
    out = buffer[:, 1::stride]
    sentinels = torch.ones_like(buffer, dtype=torch.bool)
    sentinels[:, 1::stride] = False
    assert ref.softmax(source, out=out) is out
    assert torch.all(buffer[sentinels] == -76.0)
    torch.testing.assert_close(out, source.softmax(-1), atol=2e-7, rtol=5e-6)


def test_empty_and_validation_need_no_kernel_backend():
    x = torch.empty((2, 0), dtype=torch.float32)
    out = torch.empty_like(x)
    assert ref.softmax(x, out=out) is out
    with pytest.raises(ValueError):
        ref.softmax(x, out=x.double())
