"""Pack and round the operands of PPU math attention when only its output is needed."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne
from flag_gems.runtime import torch_device_fn

from .bmm_fp32 import _allow_bmm_tf32, _bmm_tf32_preconverted


def _fits_offset(tensor):
    span = sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
    return max(span, tensor.numel()) < 2**31


@triton.jit
def _pack_three(
    q, k, v, qp, kp, vp,
    heads: tl.constexpr, m: tl.constexpr, n: tl.constexpr,
    dim: tl.constexpr, value_dim: tl.constexpr,
    qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr,
    qscale: tl.constexpr, kscale: tl.constexpr, block: tl.constexpr,
):
    head = tl.program_id(1)
    offset = tl.program_id(0) * block + tl.arange(0, block)
    qbase = q + head // heads * qs[0] + head % heads * qs[1]
    kbase = k + head // heads * ks[0] + head % heads * ks[1]
    vbase = v + head // heads * vs[0] + head % heads * vs[1]
    qaddr = qbase + offset // dim * qs[2] + offset % dim * qs[3]
    kaddr = kbase + offset // dim * ks[2] + offset % dim * ks[3]
    vaddr = vbase + offset // value_dim * vs[2] + offset % value_dim * vs[3]
    query = tl.load(qaddr, offset < m * dim, 0.0)
    key = tl.load(kaddr, offset < n * dim, 0.0)
    value = tl.load(vaddr, offset < n * value_dim, 0.0)
    tl.store(qp + head * m * dim + offset,
             round_tf32_rne(query * qscale, True), offset < m * dim)
    tl.store(kp + head * n * dim + offset,
             round_tf32_rne(key * kscale, True), offset < n * dim)
    tl.store(vp + head * n * value_dim + offset,
             round_tf32_rne(value, True), offset < n * value_dim)


@triton.jit
def _normalize_in_place(
    scores, bias, heads: tl.constexpr, m: tl.constexpr, n: tl.constexpr,
    strides: tl.constexpr, masked: tl.constexpr, boolean: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    values = tl.load(scores + row * n + cols, cols < n, -float("inf"))
    if masked:
        head = row // m
        mask_ptr = (bias + head // heads * strides[0] + head % heads * strides[1]
                    + row % m * strides[2])
        mask = tl.load(mask_ptr + cols * strides[3], cols < n, 0)
        if boolean:
            values += tl.where(mask, 0.0, -float("inf"))
        else:
            values += mask
    maximum = tl.max(values, axis=0)
    exps = tl.exp(values - maximum)
    probabilities = exps / tl.sum(exps, axis=0)
    # The registered PPU softmax returns zero if no logit exceeds -inf,
    # including a row consisting entirely of NaNs. Mixed finite/NaN rows propagate NaNs.
    has_value = tl.max(((cols < n) & (values > -float("inf"))).to(tl.int32), axis=0)
    probabilities = tl.where(has_value != 0, probabilities, 0.0)
    tl.store(scores + row * n + cols, round_tf32_rne(probabilities, True), cols < n)


def _multiply(left, right, out):
    batch, m, k = left.shape
    n = right.size(2)
    tile_m = 16 if m < 16 else 32 if m < 256 else 64
    tile_n = 16 if n <= 16 else 32 if n < 256 else 64
    grid = (triton.cdiv(m, tile_m), triton.cdiv(n, tile_n), batch)
    _bmm_tf32_preconverted[grid](
        left, right, out, m, n, k, batch, *left.stride(), *right.stride(),
        *out.stride(), tile_m, tile_n, 32, num_warps=4,
    )


def try_packed_tf32(q, k, v, mask, dropout, causal, scale, gqa):
    if q.dtype != torch.float32 or not q.is_cuda or dropout or causal or gqa:
        return None
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    if mask is not None and (mask.ndim > 4 or mask.dtype not in (torch.float32, torch.bool)):
        return None
    tensors = (q, k, v) if mask is None else (q, k, v, mask)
    if any(
        t.device != q.device or t.layout != torch.strided or t.is_nested or t.is_neg()
        or t.has_names() or not _fits_offset(t) or (torch.is_grad_enabled() and t.requires_grad)
        for t in tensors
    ):
        return None
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape[:2] != k.shape[:2]
            or q.shape[:2] != v.shape[:2] or q.size(-1) != k.size(-1)
            or k.size(-2) != v.size(-2)):
        return None
    batch, heads, m, dim = q.shape
    n, value_dim = v.shape[-2:]
    planes = batch * heads
    if not (0 < planes <= 65535 and m > 0 and 0 < n <= 4096 and dim > 0 and value_dim > 0):
        return None
    elements = planes * m * n
    # Keep the single-program implementation for small score panels. Pack
    # when both original BMMs would round their operands into temporary buffers.
    padded_dim = max(32, triton.next_power_of_2(dim))
    footprint = triton.next_power_of_2(n) * padded_dim * q.element_size()
    if (footprint <= 128 * 1024 or elements + v.numel() < 1 << 20
            or q.numel() + k.numel() < 1 << 20
            or max(elements, planes * m * value_dim) >= 1 << 31
            or not _allow_bmm_tf32(planes, m, n) or not _allow_bmm_tf32(planes, m, value_dim)):
        return None
    cuda = torch.backends.cuda
    if (not cuda.math_sdp_enabled() or cuda.flash_sdp_enabled() or cuda.mem_efficient_sdp_enabled()
            or cuda.cudnn_sdp_enabled() or torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active() or (scale is not None and not math.isfinite(scale))):
        return None
    if mask is not None:
        padded = (1,) * (4 - mask.ndim) + tuple(mask.shape)
        if any(extent not in (1, want) for extent, want in zip(padded, (batch, heads, m, n))):
            return None

    left = q.new_empty((planes, m, dim))
    key = q.new_empty((planes, n, dim))
    value = q.new_empty((planes, n, value_dim))
    scores = q.new_empty((planes, m, n))
    output = q.new_empty((planes, m, value_dim))
    scale = 1.0 / math.sqrt(dim) if scale is None else scale
    factor = math.sqrt(abs(scale))
    bias = q if mask is None else mask.expand(batch, heads, m, n)
    with torch_device_fn.device(q.device):
        _pack_three[triton.cdiv(max(m * dim, n * dim, n * value_dim), 512), planes](
            q, k, v, left, key, value, heads, m, n, dim, value_dim,
            q.stride(), k.stride(), v.stride(), -factor if scale < 0 else factor,
            factor, 512, num_warps=4,
        )
        _multiply(left, key.mT, scores)
        _normalize_in_place[planes * m,](
            scores, bias, heads, m, n, bias.stride(), mask is not None,
            bias.dtype == torch.bool, triton.next_power_of_2(n),
        )
        _multiply(scores, value, output)
    return output.view(batch, heads, m, value_dim)
