"""FP32 last-axis tiles over strided, broadcast or swapped attention dimensions."""

import ctypes
import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _row_offset(
    row,
    P: tl.constexpr,
    Q: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
):
    return (
        row // (Q * R * S) * A + row // (R * S) % Q * B + row // S % R * C + row % S * D
    )


@triton.jit(do_not_specialize=["scalar"])
def _strided_rows(
    X,
    Y,
    Out,
    scalar,
    OP: tl.constexpr,
    P: tl.constexpr,
    Q: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    XP: tl.constexpr,
    XQ: tl.constexpr,
    XR: tl.constexpr,
    XS: tl.constexpr,
    XD: tl.constexpr,
    YP: tl.constexpr,
    YQ: tl.constexpr,
    YR: tl.constexpr,
    YS: tl.constexpr,
    YD: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    col = tl.arange(0, TN)
    for start in range(
        tl.program_id(0), tl.cdiv(P * Q * R * S, TM), tl.num_programs(0)
    ):
        row = start * TM + tl.arange(0, TM)
        mask = (row[:, None] < P * Q * R * S) & (col[None, :] < D)
        rx = _row_offset(row, P, Q, R, S, XP, XQ, XR, XS)
        if OP == 14:
            a = tl.load(X + row[:, None] * 0 + col[None, :] * 0)
        elif OP == 13:
            src = row % S - YP
            valid = mask & (src[:, None] >= 0) & (src[:, None] < YQ)
            base = tl.where(
                (row < P * Q * R * S) & (src >= 0) & (src < YQ), rx - YP * XS, 0
            )
            a = tl.load(X + base[:, None] + col[None, :], valid, other=0.0)
        else:
            a = tl.load(X + rx[:, None] + col[None, :] * XD, mask, other=0.0)
        if OP == 0 or OP == 1 or OP == 12:
            ry = _row_offset(row, P, Q, R, S, YP, YQ, YR, YS)
            b = tl.load(Y + ry[:, None] + col[None, :] * YD, mask, other=0.0)
            if OP == 0:
                value = a + b
            elif OP == 1:
                value = a * b
            else:
                value = a * (1.0 - b) * b
        elif OP == 8:
            value = a / scalar
        else:
            value = a
        if OP == 14:
            tl.store(Out + row[:, None] * YS + col[None, :], value, mask)
        else:
            tl.store(Out + row[:, None] * D + col[None, :], value, mask)


@triton.jit(do_not_specialize=["rows"])
def _train_row_stats(
    x,
    w,
    b,
    y,
    m,
    r,
    rows,
    width: tl.constexpr,
    columns: tl.constexpr,
    tile: tl.constexpr,
    affine: tl.constexpr,
    shift: tl.constexpr,
    eps: tl.constexpr,
):
    col = tl.arange(0, columns)
    if affine:
        weight = tl.load(w + col, col < width, 0.0)
    if shift:
        bias = tl.load(b + col, col < width, 0.0)
    for t in range(tl.program_id(0), tl.cdiv(rows, tile), tl.num_programs(0)):
        row = t * tile + tl.arange(0, tile)
        mask = (row[:, None] < rows) & (col[None, :] < width)
        idx = row[:, None] * width + col[None, :]
        X = tl.load(x + idx, mask, 0.0)
        M = tl.sum(X, 1) / width
        d = X - M[:, None]
        v = tl.sum(tl.where(mask, d * d, 0.0), 1) / width
        R = tl.rsqrt(v + eps)
        z = d * R[:, None]
        if affine:
            z = z * weight[None, :]
        if shift:
            z = z + bias[None, :]
        tl.store(y + idx, z, mask)
        tl.store(m + row, M, row < rows)
        tl.store(r + row, R, row < rows)


@triton.jit(do_not_specialize=["dummy"])
def _gems_head_bias(
    X, Y, Out, dummy, B: tl.constexpr, H: tl.constexpr, N: tl.constexpr, T: tl.constexpr
):
    # Consume all heads of the same token span in one transfer.
    head = tl.arange(0, H)
    for p in range(tl.program_id(0), tl.cdiv(N, T), tl.num_programs(0)):
        tok = p * T + tl.arange(0, T)
        src = tok[:, None] * H + head[None, :]
        y = tl.load(Y + src, tok[:, None] < N, 0.0)
        bias = tl.trans(y)
        for i in range(B):
            off = (i * H + head[:, None]) * N + tok[None, :]
            x = tl.load(X + off, tok[None, :] < N, 0.0)
            tl.store(Out + off, x + bias, tok[None, :] < N)


def register(library, device, *, training=False):
    if not triton.__version__.startswith("3.5."):
        return None
    kernel_type = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.POINTER(ctypes.c_int64))
    kernels = []

    @kernel_type
    def make(layout):
        try:
            spec = tuple(layout[:16])
            width = spec[5]
            tile = triton.next_power_of_2(width)
            # Vector gathers stage the full innermost span in the unified buffer.
            stride = 1 if spec[0] == 15 else max(1, spec[10], spec[15])
            if stride > 4 or stride * tile > 4096:
                return 0
            rows = min(64, 4096 // (triton.next_power_of_2(stride) * tile))
            with torch.no_grad(), torch.npu.device(device):
                sizes = spec[1:6]
                a = torch.empty_strided(
                    sizes, spec[6:11], device="npu", dtype=torch.float32
                )
                b = (
                    a
                    if spec[0] == 13
                    else torch.empty_strided(
                        sizes, spec[11:16], device="npu", dtype=torch.float32
                    )
                )
                # The copy kernel writes at the destination pitch even during
                # compilation. Its Y argument is unused and already has that span.
                if spec[0] == 14:
                    y = b
                else:
                    y = torch.empty(sizes, device="npu", dtype=torch.float32)
                if spec[0] == 15:
                    kernel = _gems_head_bias[(48, 1, 1)](
                        a,
                        b,
                        y,
                        1.5,
                        spec[2],
                        spec[3],
                        spec[4] * spec[5],
                        128,
                        enable_fp_fusion=False,
                    )
                else:
                    kernel = _strided_rows[(48, 1, 1)](
                        a, b, y, 1.5, *spec, rows, tile, enable_fp_fusion=False
                    )
                meta = kernel.metadata
                if (
                    not triton.__version__.startswith("3.5.")
                    or getattr(meta, "lock_num", 0) > 0
                    or meta.mix_mode != "aiv"
                    or getattr(meta, "workspace_size", 0) > 0
                    or meta.enable_sync_block_lock
                    or meta.force_simt_only
                ):
                    logging.getLogger(__name__).warning(
                        "Unsupported row ABI %s", meta.mix_mode
                    )
                    return 0
                kernels.append(kernel)
                return int(kernel.function)
        except Exception:
            logging.getLogger(__name__).exception("Cannot build strided rows")
            return 0

    library.set_rows.argtypes = [kernel_type]
    library.set_rows.restype = None
    library.set_rows(make)
    if not training:
        return kernels, make
    norm_type = ctypes.CFUNCTYPE(
        ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double
    )

    @norm_type
    def norm(width, affine, shift, eps):
        try:
            with torch.no_grad(), torch.npu.device(device):
                x = torch.empty((71, width), device="npu", dtype=torch.float32)
                y = torch.empty_like(x)
                m = torch.empty(71, device="npu", dtype=torch.float32)
                r = torch.empty_like(m)
                columns = triton.next_power_of_2(width)
                tile = min(32, 4096 // columns)
                kernel = _train_row_stats[(48, 1, 1)](
                    x,
                    x,
                    x,
                    y,
                    m,
                    r,
                    71,
                    width,
                    columns,
                    tile,
                    bool(affine),
                    bool(shift),
                    eps,
                    enable_fp_fusion=False,
                )
                meta = kernel.metadata
                if (
                    not triton.__version__.startswith("3.5.")
                    or getattr(meta, "lock_num", 0) > 0
                    or meta.mix_mode != "aiv"
                    or getattr(meta, "workspace_size", 0) > 0
                    or meta.enable_sync_block_lock
                    or meta.force_simt_only
                ):
                    return 0
                kernels.append(kernel)
                return int(kernel.function)
        except Exception:
            logging.getLogger(__name__).exception("Cannot build row stats")
            return 0

    library.set_norm.argtypes = [norm_type]
    library.set_norm.restype = None
    library.set_norm(norm)
    if hasattr(library, "set_reductions"):
        from .train_reduce import install_reductions

        return kernels, make, norm, install_reductions(library, device)
    return kernels, make, norm
