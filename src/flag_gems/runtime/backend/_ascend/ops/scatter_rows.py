"""Triton prototype for scatter_add_ with a feature-broadcast row index."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_bounds_kernel(
    Index, Bounds, Valid, rows: tl.constexpr, groups: tl.constexpr, block: tl.constexpr
):
    group = tl.program_id(0)
    lane = tl.arange(0, block)
    first = tl.full((), rows, tl.int32)
    end = tl.full((), 0, tl.int32)
    invalid_any = tl.full((), 0, tl.int32)
    for start in range(0, rows, block):
        pos = start + lane
        ids = tl.load(Index + pos, pos < rows, other=-1)
        matches = (pos < rows) & (ids == group)
        first = tl.minimum(first, tl.min(tl.where(matches, pos, rows), 0))
        end = tl.maximum(end, tl.max(tl.where(matches, pos + 1, 0), 0))
        invalid = (pos < rows) & ((ids < 0) | (ids >= groups))
        invalid_any = tl.maximum(invalid_any, tl.max(invalid.to(tl.int32), 0))
    tl.store(Bounds + 2 * group, first)
    tl.store(Bounds + 2 * group + 1, end)
    if group == 0:
        tl.store(Valid, invalid_any == 0)


@triton.jit
def _scatter_rows_kernel(
    Src,
    Index,
    Bounds,
    Dst,
    rows: tl.constexpr,
    groups: tl.constexpr,
    features: tl.constexpr,
    row_tile: tl.constexpr,
    feature_tile: tl.constexpr,
):
    group = tl.program_id(0)
    batch = tl.program_id(1)
    col = tl.program_id(2) * feature_tile + tl.arange(0, feature_tile)
    out = Dst + (batch * groups + group) * features + col
    acc = tl.load(out, col < features, other=0.0)
    first = tl.load(Bounds + 2 * group)
    end = tl.load(Bounds + 2 * group + 1)
    for start in range(first, end, row_tile):
        row = start + tl.arange(0, row_tile)
        ids = tl.load(Index + row, row < end, other=-1)
        keep = (row < end) & (ids == group)
        ptr = Src + (batch * rows + row[:, None]) * features + col[None, :]
        values = tl.load(ptr, keep[:, None] & (col[None, :] < features), other=0.0)
        acc += tl.sum(values, axis=0)
    tl.store(out, acc, col < features)


def scatter_rows_(dst, dim, index, src):
    """Return None outside the FP32 dense-input, shared row-index specialization."""
    if (
        src.ndim not in (2, 3)
        or dim not in (src.ndim - 2, -2)
        or dst.ndim != src.ndim
        or src.shape != index.shape
        or dst.shape[:-2] != src.shape[:-2]
        or dst.shape[-1] != src.shape[-1]
        or src.dtype != torch.float32
        or dst.dtype != src.dtype
        or index.dtype != torch.int64
        or src.device != dst.device
        or index.device != dst.device
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or src.is_neg()
        or dst.is_neg()
        or index.stride(-1) != 0
        or index.stride(-2) != 1
        or (src.ndim == 3 and src.shape[0] > 1 and index.stride(0) != 0)
        or torch.is_grad_enabled()
        or src.numel() == 0
        or dst.numel() == 0
        or max(src.numel(), dst.numel()) >= 2**31 - 8192
    ):
        return None
    rows, features = src.shape[-2:]
    groups = dst.shape[-2]
    if groups > rows:
        return None
    # In-place writes must not alias the source or the compact index storage.
    if dst.untyped_storage().data_ptr() in (
        src.untyped_storage().data_ptr(),
        index.untyped_storage().data_ptr(),
    ):
        return None
    index = index.select(-1, 0)
    if index.ndim == 2:
        index = index[0]
    bounds = torch.empty((groups, 2), dtype=torch.int32, device=src.device)
    valid = torch.empty((), dtype=torch.bool, device=src.device)
    _row_bounds_kernel[(groups,)](index, bounds, valid, rows, groups, 512)
    torch._assert_async(valid, "scatter_add_ row index out of bounds")
    batch = src.shape[0] if src.ndim == 3 else 1
    _scatter_rows_kernel[(groups, batch, triton.cdiv(features, 128))](
        src, index, bounds, dst, rows, groups, features, 8, 128
    )
    return dst
