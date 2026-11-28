# knl_triton_softmax: fused row softmax in Triton

Camp: kernel. Difficulty: frontier. Estimated expert time: 90 minutes.

Implement `solution.py` with PyTorch and Triton.

```python
import torch


def softmax(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor: ...
```

* **R1 (axis and values).** For a two-dimensional strided float32 tensor of finite logits with shape (batch, n), compute softmax over n independently for each row. All widths are supported, including n = 1, non-powers of two, and widths larger than a single practical Triton tile. Values must match torch.softmax(x, dim=-1) within 2e-7 absolute error plus 5e-6 times the absolute reference value per element.
* **R2 (fusion and stability).** Use exactly one fused Triton kernel launch for a nonempty input, whatever its width, made with the usual `kernel[grid](...)` call. Compute row reductions in float32 and subtract a row maximum before exponentiating. Mask out-of-range loads with negative infinity and mask all out-of-range stores. Multiple iterations within the same launch are allowed for wide rows. Do not materialize an intermediate logits, exponentials or partial-reduction tensor in device memory. PyTorch can allocate the output or create views. Support CUDA and Triton's CPU interpreter on Linux with TRITON_INTERPRET=1. This is a forward-only function.
* **R3 (layout).** Return a torch.Tensor of the same dtype, shape and device as x. Inputs can have storage offsets and arbitrary nonnegative strides. Never write to x or its backing storage. When out is provided, it is a separate nonoverlapping view, with its own storage offset and nonnegative strides. Write only its logical elements and return that same tensor object. If either dimension is zero, return the corresponding empty tensor, or the supplied out, without launching a kernel.
* **R4 (validation).** A tensor x with rank other than two or dtype other than float32 raises ValueError. A supplied tensor out of mismatched shape, dtype or device also raises ValueError, including for empty input. The caller supplies strided tensors on CPU (interpreter) or CUDA. There is no need to detect nonfinite values, unsupported devices, or overlapping output storage.
