"""Vector-core reductions for FP32 eager training on 910C."""

import ctypes
import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _gems_row_backward(
    X,
    G,
    W,
    M,
    R,
    DX,
    A,
    B,
    N: tl.constexpr,
    D: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    MODE: tl.constexpr,
):
    # Keep one partial parameter gradient per core. Disjoint writes avoid atomics.
    j = tl.arange(0, TN)
    pid = tl.program_id(0)
    if MODE == 0:
        w = tl.load(W + j, j < D, 0.0)
        da = tl.full((TN,), 0.0, tl.float32)
        db = tl.full((TN,), 0.0, tl.float32)
    for t in range(pid, tl.cdiv(N, TM), tl.num_programs(0)):
        i = t * TM + tl.arange(0, TM)
        idx = i[:, None] * D + j[None, :]
        mask = (i[:, None] < N) & (j[None, :] < D)
        x = tl.load(X + idx, mask, 0.0)
        g = tl.load(G + idx, mask, 0.0)
        if MODE == 0:
            m = tl.load(M + i, i < N, 0.0)
            r = tl.load(R + i, i < N, 0.0)
            z = (x - m[:, None]) * r[:, None]
            h = g * w[None, :]
            dx = (
                h - (tl.sum(h, 1) / D)[:, None] - z * (tl.sum(h * z, 1) / D)[:, None]
            ) * r[:, None]
            da += tl.sum(g * z, 0)
            db += tl.sum(g, 0)
        elif MODE == 1:
            dx = x * (g - tl.sum(g * x, 1)[:, None])
        else:
            s = tl.sigmoid(x)
            dx = g * s * (1.0 + x * (1.0 - s))
        tl.store(DX + idx, dx, mask)
    if MODE == 0:
        tl.store(A + pid * D + j, da, j < D)
        tl.store(B + pid * D + j, db, j < D)


@triton.jit
def _gems_column_sum(
    X,
    Y,
    Z,
    U,
    V,
    DX,
    A,
    B,
    N: tl.constexpr,
    D: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    PAIR: tl.constexpr,
):
    for t in range(tl.program_id(0), tl.cdiv(D, TN), tl.num_programs(0)):
        col = t * TN + tl.arange(0, TN)
        a = tl.full((TN,), 0.0, tl.float32)
        b = tl.full((TN,), 0.0, tl.float32)
        for k in range(0, N, TM):
            row = k + tl.arange(0, TM)
            off = row[:, None] * D + col[None, :]
            mask = (row[:, None] < N) & (col[None, :] < D)
            a += tl.sum(tl.load(X + off, mask, 0.0), 0)
            if PAIR:
                b += tl.sum(tl.load(Y + off, mask, 0.0), 0)
        tl.store(A + col, a, col < D)
        if PAIR:
            tl.store(B + col, b, col < D)


@triton.jit
def _gems_tile_transpose(
    X,
    Y,
    Z,
    U,
    V,
    DX,
    A,
    B,
    N: tl.constexpr,
    D: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    MUL: tl.constexpr,
):
    for t in range(
        tl.program_id(0), tl.cdiv(N, TM) * tl.cdiv(D, TN), tl.num_programs(0)
    ):
        i = t // tl.cdiv(D, TN) * TM + tl.arange(0, TM)
        j = t % tl.cdiv(D, TN) * TN + tl.arange(0, TN)
        y = tl.load(
            X + j[:, None] * N + i[None, :], (j[:, None] < D) & (i[None, :] < N), 0.0
        )
        z = tl.trans(y)
        idx = i[:, None] * D + j[None, :]
        mask = (i[:, None] < N) & (j[None, :] < D)
        if MUL:
            z = z * tl.load(Y + idx, mask, 0.0)
        tl.store(DX + idx, z, mask)


@triton.jit(do_not_specialize=["n"])
def _gems_l2_partial(X, P, n):
    pid = tl.program_id(0)
    acc = tl.full((2048,), 0.0, tl.float32)
    for step in range(pid, tl.cdiv(n, 2048), tl.num_programs(0)):
        idx = step * 2048 + tl.arange(0, 2048)
        z = tl.load(X + idx, idx < n, 0.0)
        acc += z * z
    tl.store(P + pid, tl.sum(acc, 0))


@triton.jit
def _gems_l2_finalize(P, OUT, N: tl.constexpr):
    for j in range(tl.program_id(0), tl.cdiv(N, 32), tl.num_programs(0)):
        row = j * 32 + tl.arange(0, 32)
        col = tl.arange(0, 64)
        p = tl.load(
            P + row[:, None] * 48 + col[None, :],
            (row[:, None] < N) & (col[None, :] < 48),
            0.0,
        )
        tl.store(OUT + row, tl.sqrt(tl.sum(p, 1)), row < N)


@triton.jit(do_not_specialize=["n", "scale"])
def _gems_update_vector(X, Y, Z, OUT, n, scale, MODE: tl.constexpr):
    for p in range(tl.program_id(0), tl.cdiv(n, 2048), tl.num_programs(0)):
        j = p * 2048 + tl.arange(0, 2048)
        x = tl.load(X + j, j < n, 0.0)
        if MODE == 0:
            s = tl.load(Y)
            out = x * s
        elif MODE == 1:
            out = x + tl.load(Y + j, j < n, 0.0) * scale
        elif MODE == 2:
            y = tl.load(Y + j, j < n, 0.0)
            out = x + (y - x) * scale
        elif MODE == 3:
            out = x * scale
        elif MODE == 4:
            y = tl.load(Y + j, j < n, 0.0)
            z = tl.load(Z + j, j < n, 0.0)
            out = x + scale * y * z
        elif MODE == 5:
            out = tl.sqrt(x)
        elif MODE == 6:
            out = x / scale
        elif MODE == 7:
            out = x + scale
        else:
            y = tl.load(Y + j, j < n, 0.0)
            z = tl.load(Z + j, j < n, 0.0)
            out = x + scale * y / z
        tl.store(OUT + j, out, j < n)


def install_reductions(library, device):
    callback = ctypes.CFUNCTYPE(
        ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int
    )
    kernels = []

    @callback
    def compile_op(mode, n, d):
        try:
            with torch.no_grad(), torch.npu.device(device):
                x = torch.empty(n * d, device="npu", dtype=torch.float32)
                y = torch.empty_like(x)
                a = torch.empty(48 * d, device=x.device, dtype=x.dtype)
                b = torch.empty_like(a)
                args = (x, x, x, x, x, y, a, b, n, d)
                if mode <= 3:
                    cols = triton.next_power_of_2(d)
                    fn = _gems_row_backward
                    meta = (min(32, 2048 // cols), cols, mode)
                elif mode <= 5:
                    fn = _gems_column_sum
                    meta = (64, 32, mode == 4)
                else:
                    fn = _gems_tile_transpose
                    meta = (32, 32, mode == 7)
                if mode >= 10:
                    x = torch.empty(257, device="npu", dtype=torch.float32)
                    y = torch.empty_like(x)
                    k = _gems_update_vector[(1, 1, 1)](
                        x, x, x, y, 257, 1.25, mode - 10, enable_fp_fusion=False
                    )
                elif mode == 8:
                    x = torch.empty(256, device="npu", dtype=torch.float32)
                    k = _gems_l2_partial[(48, 1, 1)](x, a, 256, enable_fp_fusion=False)
                else:
                    k = fn[(48, 1, 1)](*args, *meta, enable_fp_fusion=False)
                m = k.metadata
                if (
                    m.mix_mode != "aiv"
                    or getattr(m, "lock_num", 0) > 0
                    or getattr(m, "workspace_size", 0) > 0
                    or m.enable_sync_block_lock
                    or m.force_simt_only
                ):
                    return 0
                kernels.append(k)
                return int(k.function)
        except Exception:
            logging.getLogger(__name__).exception(
                "Reduction compilation failed %s", (mode, n, d)
            )
            return 0

    library.set_reductions.argtypes = [callback]
    library.set_reductions.restype = None
    library.set_reductions(compile_op)
    return kernels, compile_op
