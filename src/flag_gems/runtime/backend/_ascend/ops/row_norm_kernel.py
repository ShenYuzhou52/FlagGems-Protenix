"""Output-only FP32 LayerNorm for Protenix denoising rows on Ascend 910C."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "inner_rows", "pitch"])
def _protenix_denoiser_norm(
    x,
    weight,
    bias,
    out,
    rows,
    inner_rows,
    pitch,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    COLS: tl.constexpr,
    AFFINE: tl.constexpr,
    SHIFT: tl.constexpr,
    SLICED: tl.constexpr,
    EPS: tl.constexpr,
):
    col = tl.arange(0, COLS)
    if AFFINE:
        scale = tl.load(weight + col, col < WIDTH, other=0.0)
    if SHIFT:
        shift = tl.load(bias + col, col < WIDTH, other=0.0)
    for tile in range(tl.program_id(0), tl.cdiv(rows, TILE), tl.num_programs(0)):
        row = tile * TILE + tl.arange(0, TILE)
        mask = (row[:, None] < rows) & (col[None, :] < WIDTH)
        off = row[:, None] * WIDTH + col[None, :]
        if SLICED:
            base = row // inner_rows * pitch + row % inner_rows * WIDTH
            v = tl.load(x + base[:, None] + col[None, :], mask, other=0.0)
        else:
            v = tl.load(x + off, mask, other=0.0)
        centered = v - (tl.sum(v, 1) / WIDTH)[:, None]
        var = tl.sum(tl.where(mask, centered * centered, 0.0), 1) / WIDTH
        y = centered * tl.rsqrt(var + EPS)[:, None]
        if AFFINE:
            y *= scale[None, :]
        if SHIFT:
            y += shift[None, :]
        tl.store(out + off, y, mask)
