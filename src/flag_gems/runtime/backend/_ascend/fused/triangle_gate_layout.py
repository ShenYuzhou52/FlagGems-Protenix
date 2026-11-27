"""Pack an FP32 outgoing triangle projection into channel-major BMM storage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _triangle_gate_pack(G, V, M, Y, ROWS: tl.constexpr, C: tl.constexpr,
                        R: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    ch = tl.program_id(1) * K + tl.arange(0, K)
    valid = (row[:, None] < ROWS) & (ch[None, :] < C)
    src = row[:, None] * C + ch[None, :]
    gate = tl.load(G + src, valid, 0)
    value = tl.load(V + src, valid, 0)
    mask = tl.load(M + row, row < ROWS, 0)
    out = (mask[:, None] * gate) * value
    tl.store(Y + ch[:, None] * ROWS + row[None, :], tl.trans(out), tl.trans(valid))


@triton.jit
def _triangle_gate_pack_pair(GA, VA, GB, VB, A, B, ROWS: tl.constexpr,
                             C: tl.constexpr, SGA: tl.constexpr, SVA: tl.constexpr,
                             SGB: tl.constexpr, SVB: tl.constexpr, R: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    ch = tl.program_id(1) * K + tl.arange(0, K)
    valid = row[:, None] < ROWS
    dst = ch[:, None] * ROWS + row[None, :]
    a = tl.load(GA + row[:, None] * SGA + ch[None, :], valid, 0) * tl.load(
        VA + row[:, None] * SVA + ch[None, :], valid, 0)
    b = tl.load(GB + row[:, None] * SGB + ch[None, :], valid, 0) * tl.load(
        VB + row[:, None] * SVB + ch[None, :], valid, 0)
    tl.store(A + dst, tl.trans(a), tl.trans(valid))
    tl.store(B + dst, tl.trans(b), tl.trans(valid))


def pack_unmasked_pair(gate_a, value_a, gate_b, value_b):
    """Pack both FP32 inference projections from one unmasked 1UBQ-sized pair."""
    inputs = (gate_a, value_a, gate_b, value_b)
    if (gate_a.device.type != "npu" or any(
        x.shape != (76, 76, 128) or x.dtype != torch.float32
        or x.stride(2) != 1 or x.stride(0) != 76 * x.stride(1) or x.stride(1) < 128
        or x.device != gate_a.device or (torch.is_grad_enabled() and x.requires_grad)
        for x in inputs
    )):
        raise ValueError("expected four FP32 inference projections with contiguous channels and uniform row stride")
    n, _, c = gate_a.shape
    a = torch.empty((c, n, n), dtype=gate_a.dtype, device=gate_a.device)
    b = torch.empty_like(a)
    with torch.npu.device(a.device):
        _triangle_gate_pack_pair[(triton.cdiv(n * n, 64), c // 64)](
            *inputs, a, b, n * n, c, *(x.stride(1) for x in inputs), 64, 64
        )
    return a, b


@triton.jit
def _triangle_gate_unpack_grad(DY, G, V, M, DG, DV, N: tl.constexpr, C: tl.constexpr,
                               SC: tl.constexpr, SI: tl.constexpr, SJ: tl.constexpr,
                               R: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    ch = tl.program_id(1) * K + tl.arange(0, K)
    valid = (row[:, None] < N * N) & (ch[None, :] < C)
    src = row[:, None] * C + ch[None, :]
    offsets = ch[:, None] * SC + ((row // N) * SI + (row % N) * SJ)[None, :]
    grad = tl.trans(tl.load(DY + offsets, tl.trans(valid), 0))
    mask = tl.load(M + row, row < N * N, 0)
    gate = tl.load(G + src, valid, 0)
    value = tl.load(V + src, valid, 0)
    tl.store(DG + src, (grad * value) * mask[:, None], valid)
    tl.store(DV + src, grad * (mask[:, None] * gate), valid)


@triton.jit
def _triangle_gate_grad_ji(DY, G, V, M, DG, DV, N: tl.constexpr, C: tl.constexpr,
                           TILE: tl.constexpr, K: tl.constexpr):
    # DY is physically [channel, j, i]. Read a contiguous segment of i for
    # each (channel, j) and permute the tile on-chip into [i, j, channel].
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    j = tl.program_id(1) * TILE + tl.arange(0, TILE)
    ch = tl.program_id(2) * K + tl.arange(0, K)
    dy_pos = (ch[:, None, None] * N + j[None, :, None]) * N + i[None, None, :]
    dy_ok = (j[None, :, None] < N) & (i[None, None, :] < N)
    dy = tl.permute(tl.load(DY + dy_pos, dy_ok, 0), (2, 1, 0))
    row = i[:, None] * N + j[None, :]
    ok = (i[:, None] < N) & (j[None, :] < N)
    src = row[:, :, None] * C + ch[None, None, :]
    gate = tl.load(G + src, ok[:, :, None], 0)
    value = tl.load(V + src, ok[:, :, None], 0)
    mask = tl.load(M + row, ok, 0)[:, :, None]
    tl.store(DG + src, (dy * value) * mask, ok[:, :, None])
    tl.store(DV + src, dy * (mask * gate), ok[:, :, None])


@triton.jit
def _triangle_gate_pack_tail(G, V, M, Y, ROWS: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
    # Linear stores keep adjacent short rows from sharing a partial store.
    pos = tl.program_id(0) * B + tl.arange(0, B)
    valid = pos < ROWS * C
    row = pos % ROWS
    src = row * C + pos // ROWS
    gate = tl.load(G + src, valid, 0)
    value = tl.load(V + src, valid, 0)
    mask = tl.load(M + row, valid, 0)
    tl.store(Y + pos, (mask * gate) * value, valid)


@triton.jit
def _triangle_gate_grad_tail(DY, G, V, M, DG, DV, N: tl.constexpr, C: tl.constexpr,
                             SC: tl.constexpr, SI: tl.constexpr, SJ: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    valid = pos < N * N * C
    row = pos // C
    off = (pos % C) * SC + (row // N) * SI + (row % N) * SJ
    dy = tl.load(DY + off, valid, 0)
    gate = tl.load(G + pos, valid, 0)
    value = tl.load(V + pos, valid, 0)
    mask = tl.load(M + row, valid, 0)
    tl.store(DG + pos, (dy * value) * mask, valid)
    tl.store(DV + pos, dy * (mask * gate), valid)


class _TriangleGateLayout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, value, mask, tiled_backward):
        ctx.tiled_backward = tiled_backward
        n, _, c = gate.shape
        packed = torch.empty((c, n, n), dtype=gate.dtype, device=gate.device)
        grid = (triton.cdiv(n * n, 64), triton.cdiv(c, 64))
        with torch.npu.device(gate.device):
            if (n * n) % 8 or c % 8:
                _triangle_gate_pack_tail[(triton.cdiv(n * n * c, 256),)](
                    gate, value, mask, packed, n * n, c, 256
                )
            else:
                _triangle_gate_pack[grid](gate, value, mask, packed, n * n, c, 64, 64)
        ctx.save_for_backward(gate, value, mask)
        return packed

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        gate, value, mask = ctx.saved_tensors
        n, _, c = gate.shape
        dg, dv = torch.empty_like(gate), torch.empty_like(value)
        grid = (triton.cdiv(n * n, 64), triton.cdiv(c, 64))
        with torch.npu.device(gate.device):
            if ctx.tiled_backward and grad.stride() == (n * n, 1, n) and n == 76 and c == 128:
                tile, channels = 16, 32
                tiles = triton.cdiv(n, tile)
                _triangle_gate_grad_ji[(tiles, tiles, c // channels)](
                    grad, gate, value, mask, dg, dv, n, c, tile, channels
                )
            elif (n * n) % 8 or c % 8:
                _triangle_gate_grad_tail[(triton.cdiv(n * n * c, 256),)](
                    grad, gate, value, mask, dg, dv, n, c, *grad.stride(), 256
                )
            else:
                _triangle_gate_unpack_grad[grid](
                    grad, gate, value, mask, dg, dv, n, c, *grad.stride(), 64, 64
                )
        return dg, dv, None, None


def triangle_gate_layout(gate, value, mask, *, tiled_backward=True):
    """Return (mask * gate * value).permute(2, 0, 1) in contiguous storage."""
    if (gate.ndim != 3 or gate.shape[0] != gate.shape[1] or gate.shape != value.shape
            or mask.shape != gate.shape[:2] + (1,) or not 0 < gate.numel() < 2**31
            or gate.device.type != "npu" or mask.requires_grad
            or gate.dtype != torch.float32 or value.dtype != gate.dtype
            or mask.dtype not in (torch.bool, torch.float32)
            or any(x.device != gate.device or not x.is_contiguous() for x in (gate, value, mask))):
        raise ValueError("expected contiguous square FP32 NPU projections and a fixed pair mask")
    return _TriangleGateLayout.apply(gate, value, mask, tiled_backward)
