"""Accumulate unfold gradients in window order using non-overlapping stripes."""

import torch


def unfold_backward(grad_in, input_sizes, dim, size, step):
    if grad_in.device.type != "npu":
        from flag_gems.ops.unfold_backward import unfold_backward as generic_backward

        return generic_backward(grad_in, input_sizes, dim, size, step)
    shape = tuple(input_sizes)
    if not -max(1, len(shape)) <= dim < max(1, len(shape)):
        raise IndexError("unfold_backward dimension out of range")
    dim %= max(1, len(shape))
    length = shape[dim] if shape else 1
    if step <= 0 or not 0 <= size <= length:
        raise ValueError("invalid unfold window size or step")
    count = (length - size) // step + 1
    expected = (*shape[:dim], count, *shape[dim + 1 :], size) if shape else (size,)
    if tuple(grad_in.shape) != expected:
        raise ValueError(f"unfold gradient shape {tuple(grad_in.shape)} != {expected}")
    if not shape:
        return grad_in.sum(dtype=grad_in.dtype)
    from .unfold_stripe_kernel import try_unfold_stripes

    output = try_unfold_stripes(grad_in, shape, dim, size, step)
    if output is not None:
        return output
    dtype = (
        torch.float32
        if grad_in.dtype in (torch.float16, torch.bfloat16)
        else grad_in.dtype
    )
    out = torch.zeros(shape, dtype=dtype, device=grad_in.device)
    if size and out.numel():
        if size % step == 0 and size // step <= count:
            # Each stripe covers adjacent, disjoint ranges from all windows.
            # Descending offsets sum contributions in increasing window order.
            for offset in reversed(range(0, size, step)):
                stripe = grad_in.narrow(-1, offset, step).movedim(-1, dim + 1)
                out.narrow(dim, offset, count * step).add_(stripe.flatten(dim, dim + 1))
        else:
            for window in range(count):
                values = grad_in.select(dim, window).movedim(-1, dim)
                out.narrow(dim, window * step, size).add_(values)
    return out.to(grad_in.dtype)
