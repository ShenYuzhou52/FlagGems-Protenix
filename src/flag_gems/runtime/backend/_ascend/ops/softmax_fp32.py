"""FP32 last-axis softmax for packed attention logits with an arbitrary row width."""

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_rows_kernel(
    X,
    Y,
    rows,
    width: tl.constexpr,
    nc: tl.constexpr,
    nr: tl.constexpr,
    flat_dma: tl.constexpr,
    narrow: tl.constexpr = False,
    safe: tl.constexpr = False,
):
    col = tl.arange(0, nc)
    local_row = tl.arange(0, nr)
    for tile in range(tl.program_id(0), tl.cdiv(rows, nr), tl.num_programs(0)):
        first = tile * nr
        row = first + local_row
        valid = (row[:, None] < rows) & (col[None, :] < width)
        if flat_dma:
            pos = tl.arange(0, nr * nc)
            base = first.to(tl.int64) * width
            count = tl.minimum(rows - first, nr) * width
            line = tl.load(X + base + pos, mask=pos < count, other=0.0)
            src_pos = (local_row[:, None] * width + col[None, :]) % (nr * nc)
            x = tl.gather(line, tl.reshape(src_pos, (nr * nc,)), axis=0)
            x = tl.where(valid, tl.reshape(x, (nr, nc)), -float("inf"))
        else:
            base_row = row if narrow else row.to(tl.int64)
            offset = base_row[:, None] * width + col[None, :]
            x = tl.load(X + offset, valid, other=-float("inf"))
        peak = tl.max(x, 1)
        if safe == 2:
            # An all-masked row has no finite pivot. A finite row contains
            # exp(max - max) == 1, so its denominator cannot be zero.
            peak = tl.where(peak == -float("inf"), 0.0, peak)
        elif safe:
            all_masked = tl.sum((x != -float("inf")).to(tl.int32), 1) == 0
            peak = tl.where(all_masked, 0.0, peak)
        ex = tl.exp(x - peak[:, None])
        denom = tl.sum(ex, 1)
        if safe == 2:
            denom = tl.where(denom == 0.0, 1.0, denom)
        elif safe:
            denom = tl.where(all_masked, 1.0, denom)
        y = ex / denom[:, None]
        if flat_dma:
            padded_pos = ((pos // width) * nc + pos % width) % (nr * nc)
            line = tl.gather(tl.reshape(y, (nr * nc,)), padded_pos, axis=0)
            tl.store(Y + base + pos, line, mask=pos < count)
        else:
            tl.store(Y + offset, y, valid)


def softmax_rows(x, nr, flat_dma, cores=48, narrow=False, safe=False):
    if (
        not x.is_contiguous()
        or x.ndim == 0
        or x.dtype != torch.float32
        or not 0 < x.shape[-1] <= 2048
    ):
        raise ValueError("Expected contiguous FP32 rows of width 1 to 2048")
    width = x.shape[-1]
    if narrow and (
        flat_dma or x.numel() + nr * width + triton.next_power_of_2(width) >= 2**31
    ):
        raise ValueError("Strided row tiles must fit signed 32-bit addressing")
    if nr * triton.next_power_of_2(width) > (4096 if flat_dma else 8192):
        raise ValueError("Softmax tile exceeds the tested 910C local-memory capacity")
    rows = x.numel() // width
    out = torch.empty_like(x)
    if rows:
        grid = (min(cores, triton.cdiv(rows, nr)),)
        _softmax_rows_kernel[grid](
            x,
            out,
            rows,
            width,
            triton.next_power_of_2(width),
            nr,
            flat_dma,
            narrow,
            safe,
            enable_fp_fusion=False,
        )
    return out
