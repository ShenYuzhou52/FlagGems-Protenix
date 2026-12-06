# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from flag_gems.runtime import torch_device_fn

# Bound all operand packing buffers together, including on long sequences.
_WORKSPACE_BYTES = 256 * 1024 * 1024


def _physical_layout(t):
    batch, rows, cols = t.shape
    stride_batch, stride_row, stride_col = t.stride()
    if stride_batch != 1:
        return None
    if stride_col >= batch and stride_row == cols * stride_col:
        return rows, cols, stride_col, False
    if stride_row >= batch and stride_col == rows * stride_row:
        return cols, rows, stride_row, True
    return None


@triton.jit
def _pack_plane(
    src,
    dst,
    tile,
    chan,
    width,
    rows: tl.constexpr,
    cols: tl.constexpr,
    packed_rows: tl.constexpr,
    leading: tl.constexpr,
    pitch: tl.constexpr,
    positions: tl.constexpr,
    channels: tl.constexpr,
):
    pos = tile * positions + tl.arange(0, positions)
    lane = chan * channels + tl.arange(0, channels)
    if cols == leading:
        index = pos
        valid = pos < rows * cols
    else:
        row = pos // leading
        col = pos % leading
        index = row * cols + col
        valid = (row < rows) & (col < cols)
    value = tl.load(
        src + index[:, None] * pitch + lane[None, :],
        valid[:, None] & (lane[None, :] < width),
        other=0,
    )
    dest = lane[:, None] * (packed_rows * leading) + pos[None, :]
    tl.store(
        dst + dest,
        tl.trans(value),
        (lane[:, None] < width) & (pos[None, :] < packed_rows * leading),
    )


@triton.jit
def _pack_right(
    src, dst, width, rows: tl.constexpr, cols: tl.constexpr, pitch: tl.constexpr
):
    _pack_plane(
        src,
        dst,
        tl.program_id(0),
        tl.program_id(1),
        width,
        rows,
        cols,
        rows,
        cols,
        pitch,
        64,
        32,
    )


@triton.jit
def _pack_operands(
    a,
    b,
    lhs,
    rhs,
    width,
    left: tl.constexpr,
    right: tl.constexpr,
    lhs_shape: tl.constexpr,
    rhs_shape: tl.constexpr,
    split: tl.constexpr,
    positions: tl.constexpr,
    channels: tl.constexpr,
):
    tile = tl.program_id(0)
    chan = tl.program_id(1)
    if tile < split:
        _pack_plane(
            a,
            lhs,
            tile,
            chan,
            width,
            left[0],
            left[1],
            lhs_shape[0],
            lhs_shape[1],
            left[2],
            positions,
            channels,
        )
    else:
        _pack_plane(
            b,
            rhs,
            tile - split,
            chan,
            width,
            right[0],
            right[1],
            rhs_shape[0],
            rhs_shape[1],
            right[2],
            positions,
            channels,
        )


def _pack(a, b, lhs, rhs, left, right):
    width = a.size(0)
    left_tiles = triton.cdiv(lhs.size(1) * lhs.size(2), 64)
    right_tiles = triton.cdiv(rhs.size(1) * rhs.size(2), 64)
    _pack_operands[(left_tiles + right_tiles, triton.cdiv(width, 32))](
        a,
        b,
        lhs,
        rhs,
        width,
        left[:3],
        right[:3],
        tuple(lhs.shape[1:]),
        tuple(rhs.shape[1:]),
        left_tiles,
        64,
        32,
        num_warps=4,
    )


@gluon.jit
def _pack_reduction_row(
    src,
    dst,
    row,
    width,
    depth: gl.constexpr,
    rows: gl.constexpr,
    pitch: gl.constexpr,
    padded: gl.constexpr,
):
    # Read adjacent interleaved channels. Exchange lanes on chip so each
    # outgoing transaction writes adjacent values of the dot product.
    load_layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    store_layout: gl.constexpr = gl.BlockedLayout([2, 1], [32, 1], [1, 4], [0, 1])
    tile = gl.program_id(1) * 64
    group = gl.program_id(2) * 32
    k = tile + gl.arange(0, 64, layout=gl.SliceLayout(1, load_layout))
    batch = group + gl.arange(0, 32, layout=gl.SliceLayout(0, load_layout))
    values = gl.load(
        src + (k[:, None] * rows + row) * pitch + batch[None, :],
        (k[:, None] < depth) & (batch[None, :] < width),
        other=0,
    )
    values = gl.convert_layout(values, store_layout)
    k = tile + gl.arange(0, 64, layout=gl.SliceLayout(1, store_layout))
    batch = group + gl.arange(0, 32, layout=gl.SliceLayout(0, store_layout))
    gl.store(
        dst + (batch[None, :] * rows + row) * padded + k[:, None],
        values,
        (k[:, None] < padded) & (batch[None, :] < width),
    )


@gluon.jit
def _pack_reduction_operands(
    a,
    b,
    lhs,
    rhs,
    width,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    lhs_pitch: gl.constexpr,
    rhs_pitch: gl.constexpr,
    padded: gl.constexpr,
):
    row = gl.program_id(0)
    if row < m:
        _pack_reduction_row(a, lhs, row, width, k, m, lhs_pitch, padded)
    else:
        _pack_reduction_row(b, rhs, row - m, width, k, n, rhs_pitch, padded)


def _use_reduction_layout(left, right, m, n, k, padded, itemsize):
    # Aligned reductions already use the unmasked dot kernel. On the masked
    # path, bound both the extra zero lanes and temporary storage per plane.
    return (
        left is not None
        and left[3]
        and not right[3]
        and k != padded
        and 8 * (padded - k) <= k
        and triton.cdiv(padded, 64) <= 65535
        and (m + n) * padded * itemsize <= _WORKSPACE_BYTES
    )


@triton.jit
def _packed_bf16_panels(
    a,
    b,
    out,
    m: tl.constexpr,
    n: tl.constexpr,
    depth: tl.constexpr,
    a_batch: tl.constexpr,
    a_row: tl.constexpr,
    b_batch: tl.constexpr,
    b_col: tl.constexpr,
    out_batch: tl.constexpr,
    out_row: tl.constexpr,
    height: tl.constexpr,
    width: tl.constexpr,
    step: tl.constexpr,
    group_rows: tl.constexpr,
):
    # Adjacent programs use the same right panel across up to four row tiles.
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    row_tiles = tl.cdiv(m, height)
    col_tiles = tl.cdiv(n, width)
    group_size = group_rows * col_tiles
    group_start = pid // group_size * group_rows
    active_rows = tl.minimum(group_rows, row_tiles - group_start)
    in_group = pid % group_size
    row = (group_start + in_group % active_rows) * height + tl.arange(0, height)
    col = in_group // active_rows * width + tl.arange(0, width)
    # Unused output lanes may read a valid row or column. Only real outputs
    # are stored. The packing step has already zero-filled the reduction tail.
    read_row = tl.where(row < m, row, 0) if m % height else row
    read_col = tl.where(col < n, col, 0) if n % width else col
    k = tl.arange(0, step)
    left = a + batch * a_batch + read_row[:, None] * a_row + k[None, :]
    right = b + batch * b_batch + read_col[None, :] * b_col + k[:, None]
    acc = tl.zeros((height, width), tl.float32)
    for _ in range(depth // step):
        acc += tl.dot(tl.load(left), tl.load(right), allow_tf32=False)
        left += step
        right += step
    dest = out + batch * out_batch + row[:, None] * out_row + col[None, :]
    tl.store(dest, acc, (row[:, None] < m) & (col[None, :] < n))


def _multiply_planes(a, b, out, kernel, depth, tile_n, *, reuse_panels=False):
    batch, m, n = out.shape
    tile_m = 128
    if reuse_panels:
        tile_n = 128
        grid = (triton.cdiv(m, tile_m) * triton.cdiv(n, tile_n), batch)
        _packed_bf16_panels[grid](
            a,
            b,
            out,
            m,
            n,
            depth,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(2),
            out.stride(0),
            out.stride(1),
            tile_m,
            tile_n,
            32,
            4,
            num_warps=8,
            num_stages=3,
        )
        return
    kernel[triton.cdiv(m, tile_m), triton.cdiv(n, tile_n), batch](
        a,
        b,
        out,
        m,
        n,
        depth,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        TILE_M=tile_m,
        TILE_N=tile_n,
        TILE_K=32,
        GROUP_M=1,
        DIVISIBLE_M=m % tile_m == 0,
        DIVISIBLE_N=n % tile_n == 0,
        DIVISIBLE_K=depth % 32 == 0,
        IS_FP64=False,
        num_warps=8,
        num_stages=3,
    )


def try_dense_transposed_bf16_bmm(a, b, out, kernel, *, check_overlap=False):
    """Use the existing dense BMM tile directly on a batch of transposed planes."""
    if a.ndim != 3 or b.ndim != 3 or out.ndim != 3:
        return None
    batch, m, k = a.shape
    n = b.size(2)
    if (
        b.shape[:2] != (batch, k)
        or out.shape != (batch, m, n)
        or not 8 <= batch <= 65535
        or min(m, n, k) < 128
        or batch * m * n * k < 32 * 1024**2
        or max(a.numel(), b.numel(), out.numel()) >= 2**31
        or not a.is_cuda
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or a.device != b.device
        or a.device != out.device
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
    ):
        return None
    right_transposed = a.is_contiguous() and b.stride() == (k * n, 1, k)
    left_transposed = b.is_contiguous() and a.stride() == (m * k, 1, m)
    if not (right_transposed or left_transposed):
        return None
    aliases = check_overlap and (
        torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    )
    target = torch.empty_like(out) if aliases else out
    with torch_device_fn.device(a.device):
        _multiply_planes(a, b, target, kernel, k, 64 if right_transposed else 128)
    return out.copy_(target) if aliases else out


def try_interleaved_bf16_bmm(a, b, out, kernel, *, check_overlap=False):
    """Select a multiplication tile or pack operands according to their strides."""
    if (
        a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or not a.is_cuda
        or b.device != a.device
        or out.device != a.device
        or a.ndim != 3
        or b.ndim != 3
        or a.layout != torch.strided
        or b.layout != torch.strided
        or not out.is_contiguous()
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
    ):
        return None
    batch, m, k = a.shape
    n = b.size(2)
    if (
        b.shape[:2] != (batch, k)
        or out.shape != (batch, m, n)
        or batch < 8
        or min(m, n, k) < 64
        or batch * m * n * k < 32 * 1024**2
    ):
        return None
    right = _physical_layout(b)
    if right is None:
        return try_dense_transposed_bf16_bmm(
            a, b, out, kernel, check_overlap=check_overlap
        )
    left = _physical_layout(a)
    if left is None and not a.is_contiguous():
        return None
    # The batch index of a packed view is measured in its physical channel pitch.
    if (k * n - 1) * right[2] + batch >= 2**31:
        return None
    if left is not None and (m * k - 1) * left[2] + batch >= 2**31:
        return None
    # Align the reduction dimension for transposed weights. Padding is kept
    # only when its storage cost is small relative to the original planes.
    lhs_shape = left[:2] if left is not None else None
    rhs_shape = right[:2]
    depth = k
    elements = k * n + (m * k if left is not None else 0)
    kp = triton.cdiv(k, 32) * 32
    reduction_layout = _use_reduction_layout(left, right, m, n, k, kp, a.element_size())
    if reduction_layout:
        lhs_shape, rhs_shape = (m, kp), (n, kp)
        elements, depth = (m + n) * kp, kp
    elif left is not None and right[3] and k % 32:
        mp, kp, np = (triton.cdiv(v, 32) * 32 for v in (m, k, n))
        padded = (mp + np) * kp
        if 4 * padded <= 5 * elements and padded * a.element_size() <= _WORKSPACE_BYTES:
            lhs_shape = (kp, mp) if left[3] else (mp, kp)
            rhs_shape = (np, kp)
            elements, depth = padded, kp
    # Each batch slice has its own base pointer. Keep offsets inside that
    # slice representable in the int32 arithmetic of the multiplication kernel.
    group = min(
        batch,
        65535,
        (2**31 - 1) // max(m * n, m * k),
        _WORKSPACE_BYTES // (a.element_size() * elements),
    )
    if group == 0:
        return None
    if group < batch and group >= 32:
        group = group // 32 * 32
    aliases = check_overlap and (
        torch._C._overlaps(out, a) or torch._C._overlaps(out, b)
    )
    target = torch.empty_like(out) if aliases else out
    rhs_transposed = right[3] or reduction_layout
    # With both packed inputs contiguous along K, reuse one left tile for
    # twice as many columns. The specialized loop consumes complete K tiles.
    reuse_panels = (
        left is not None
        and depth > k
        and rhs_transposed
        and (reduction_layout or not left[3])
    )
    tile_n = 64 if rhs_transposed else 128
    with torch_device_fn.device(a.device):
        lhs = a.new_empty((group, *lhs_shape)) if lhs_shape is not None else None
        rhs = b.new_empty((group, *rhs_shape))
        y = rhs.mT if rhs_transposed else rhs
        for start in range(0, batch, group):
            stop = min(start + group, batch)
            if lhs is None:
                x = a[start:stop]
                _pack_right[triton.cdiv(k * n, 64), triton.cdiv(stop - start, 32)](
                    b[start:stop], rhs, stop - start, *right[:3], num_warps=4
                )
            elif reduction_layout:
                width = stop - start
                grid = (m + n, triton.cdiv(depth, 64), triton.cdiv(width, 32))
                _pack_reduction_operands[grid](
                    a[start:stop],
                    b[start:stop],
                    lhs,
                    rhs,
                    width,
                    m,
                    n,
                    k,
                    left[2],
                    right[2],
                    depth,
                    num_warps=4,
                )
                x = lhs
            else:
                _pack(a[start:stop], b[start:stop], lhs, rhs, left, right)
                x = lhs.mT if left[3] else lhs
            dest = target[start:stop]
            _multiply_planes(
                x, y, dest, kernel, depth, tile_n, reuse_panels=reuse_panels
            )
    return out.copy_(target) if aliases else out
