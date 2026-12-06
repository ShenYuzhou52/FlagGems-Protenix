"""Losslessly pack a head-interleaved FP32 bias into the PPU attention tile order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_bias_tiles(source, payload, flags, length: tl.constexpr, heads: tl.constexpr):
    panels: tl.constexpr = tl.cdiv(length, 32)
    tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    offset = tl.arange(0, 32)
    row = (tile // panels) * 32 + offset
    col = (tile % panels) * 32 + offset
    src = (batch_head // heads * length + row[:, None]) * length + col[None, :]
    values = tl.load(
        source + src * heads + batch_head % heads,
        (row[:, None] < length) & (col[None, :] < length),
        0.0,
    )
    bits = values.to(tl.uint32, bitcast=True)
    full = tl.max(tl.max((bits & 65535) != 0, 1), 0)
    index = batch_head * panels * panels + tile
    tl.store(flags + index, full.to(tl.uint8))
    inner = offset[:, None] * 32 + offset[None, :]
    if full:
        tl.store(payload + index * 1024 + inner, bits.to(tl.int32, bitcast=True))
    else:
        half = payload.to(tl.pointer_type(tl.uint16)) + index * 2048
        tl.store(half + inner, (bits >> 16).to(tl.uint16))


@triton.jit
def _pack_row(
    source,
    data,
    flags,
    length: tl.constexpr,
    heads: tl.constexpr,
    panels: tl.constexpr,
    strip: tl.constexpr,
):
    query_tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    key_tiles = tl.arange(0, strip)
    elements = tl.arange(0, 1024)
    row = query_tile * 32 + elements // 32
    col = key_tiles[:, None] * 32 + elements[None, :] % 32
    src = ((batch_head // heads * length + row[None, :]) * length + col) * heads
    value = tl.load(
        source + src + batch_head % heads,
        (row[None, :] < length) & (col < length),
        other=0.0,
    )
    bits = value.to(tl.uint32, bitcast=True)
    full = tl.max(((bits & 65535) != 0).to(tl.int32), 1)
    compact_row = tl.max(full, 0) == 0
    row_id = batch_head * panels + query_tile
    ids = row_id * panels + key_tiles
    valid = key_tiles < panels
    tl.store(flags + ids, full.to(tl.uint8), valid)
    tl.store(
        flags + tl.num_programs(1) * panels * panels + row_id, compact_row.to(tl.uint8)
    )
    high_ptr = (
        data.to(tl.pointer_type(tl.uint16)) + ids[:, None] * 2048 + elements[None, :]
    )
    high = (bits >> 16).to(tl.uint16)
    if compact_row:
        tl.store(high_ptr, high, valid[:, None])
    else:
        tl.store(high_ptr, high, (valid & (full == 0))[:, None])
        wide_ptr = data + ids[:, None] * 1024 + elements[None, :]
        tl.store(
            wide_ptr, bits.to(tl.int32, bitcast=True), (valid & (full != 0))[:, None]
        )


def pack_if_applicable(bias, groups, query_width, query_tile):
    """Return payload, flags and row policy when the PPU can reuse the prepared bias."""
    batch, _, heads, length, _ = bias.shape
    if (
        query_tile != 32
        or query_width != 32
        or groups < 24
        or length < 128
        or bias.dtype != torch.float32
        or heads <= 1
        or bias.is_neg()
        or bias.stride(2) != 1
        or bias.stride(3) != length * heads
        or bias.stride(4) != heads
        or (batch != 1 and bias.stride(0) != length * length * heads)
    ):
        return None
    panels = triton.cdiv(length, 32)
    rows = batch * heads * panels
    tiles = rows * panels
    # A short row fits a single vector of flags. Preparing it once amortizes
    # the same decision across independent attention groups.
    summarize = 8 <= panels <= 16
    flag_count = tiles + (rows if summarize else 0)
    if 4096 * tiles + flag_count > 128 * 1024**2:
        return None
    flags = torch.empty(flag_count, dtype=torch.uint8, device=bias.device)
    payload = torch.empty(tiles * 1024, dtype=torch.int32, device=bias.device)
    if summarize:
        _pack_row[(panels, batch * heads)](
            bias,
            payload,
            flags,
            length,
            heads,
            panels,
            triton.next_power_of_2(panels),
            num_warps=4,
        )
    else:
        _pack_bias_tiles[(panels * panels, batch * heads)](
            bias, payload, flags, length, heads, num_warps=4
        )
    return payload, flags, panels, summarize
