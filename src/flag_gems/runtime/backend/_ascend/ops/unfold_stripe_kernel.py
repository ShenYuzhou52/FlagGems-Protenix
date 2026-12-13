"""Ascend FP32 unfold backward for windows aligned to a whole number of steps."""

import math

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _unfold_stripe(
    grad,
    out,
    length: tl.constexpr,
    count: tl.constexpr,
    after: tl.constexpr,
    step: tl.constexpr,
    groups: tl.constexpr,
    stripes: tl.constexpr,
    tiles: tl.constexpr,
    block: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // (stripes * tiles)
    stripe = pid // tiles % stripes
    lane = (pid % tiles) * block + tl.arange(0, block)
    span = step * after
    acc = tl.full((block,), 0, tl.float32)
    for offset in tl.static_range(groups):
        window = stripe - (groups - 1 - offset)
        if (window >= 0) & (window < count):
            src = ((batch * count + window) * groups + (groups - 1 - offset)) * span
            acc += tl.load(grad + src + lane, lane < span, other=0)
    pos = stripe * span + lane
    tl.store(
        out + batch * length * after + pos, acc, (lane < span) & (pos < length * after)
    )


def try_unfold_stripes(gradient, shape, dim, size, step):
    if gradient.dtype != torch.float32 or size == 0 or size % step or size // step > 8:
        return None
    after = math.prod(shape[dim + 1 :])
    span = step * after
    total = math.prod(shape)
    if (
        not total
        or span % 8
        or (shape[dim] * after) % 8
        or max(total, gradient.numel()) >= 2**31
    ):
        return None
    count = gradient.shape[dim]
    ordered = gradient.movedim(-1, dim + 1)
    if torch_npu.get_npu_format(ordered) not in (0, 2):
        ordered = torch_npu.npu_format_cast(ordered, 2)
    dense = ordered.contiguous()
    out = torch.empty(total, device=gradient.device, dtype=gradient.dtype)
    block = min(1024, triton.next_power_of_2(span))
    tiles = triton.cdiv(span, block)
    stripes = triton.cdiv(shape[dim], step)
    with torch.npu.device(gradient.device):
        _unfold_stripe[(math.prod(shape[:dim]) * stripes * tiles,)](
            dense,
            out,
            shape[dim],
            count,
            after,
            step,
            size // step,
            stripes,
            tiles,
            block,
            num_warps=4,
        )
    return out.view(shape)
