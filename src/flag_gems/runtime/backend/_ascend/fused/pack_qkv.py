"""Pack interleaved triangle heads and zero-pad K and V in one launch."""

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _pack_qkv(
    q,
    k,
    v,
    out_q,
    out_k,
    out_v,
    width: tl.constexpr,
    pitch: tl.constexpr,
    heads: tl.constexpr,
    channels: tl.constexpr,
    q_rows: tl.constexpr,
    lanes: tl.constexpr,
    block: tl.constexpr,
    tiles: tl.constexpr,
    groups: tl.constexpr,
    key_rows: tl.constexpr,
):
    for tile in range(tl.program_id(0), groups * tiles, tl.num_programs(0)):
        group = tile // tiles
        row = tile % tiles * block + tl.arange(0, block)
        col = tl.arange(0, lanes)
        src = (
            (group // heads * width + row[:, None]) * heads + group % heads
        ) * channels + col[None, :]
        dense = (group * q_rows + row[:, None]) * channels + col[None, :]
        padded = (group * pitch + row[:, None]) * channels + col[None, :]
        q_tile = tl.load(
            q + src, (row[:, None] < width) & (col[None, :] < channels), 0.0
        )
        k_tile = tl.load(
            k + src, (row[:, None] < width) & (col[None, :] < channels), 0.0
        )
        v_tile = tl.load(
            v + src, (row[:, None] < width) & (col[None, :] < channels), 0.0
        )
        tl.store(
            out_q + dense, q_tile, (row[:, None] < q_rows) & (col[None, :] < channels)
        )
        tl.store(
            out_k + (group * key_rows + row[:, None]) * channels + col[None, :],
            k_tile,
            (row[:, None] < key_rows) & (col[None, :] < channels),
        )
        tl.store(
            out_v + padded, v_tile, (row[:, None] < pitch) & (col[None, :] < channels)
        )


def try_pack(query, key, value, *, allow_48=False, square_pitch=None, key_rows=None):
    batch, heads, width, channels = query.shape
    strides = (width * heads * channels, channels, heads * channels, 1)
    if (
        channels <= 0
        or (channels & (channels - 1) and not (channels == 48 and allow_48))
        or any(
            t.stride() != strides
            or t.is_neg()
            or t.data_ptr() % 32
            or torch_npu.get_npu_format(t) not in (0, 2)
            for t in (query, key, value)
        )
    ):
        return None
    pitch = square_pitch or triton.cdiv(width, 8) * 8
    q_rows = square_pitch or width
    key_rows = pitch if key_rows is None else key_rows
    if pitch < width or pitch % 8 or key_rows < pitch or key_rows % 8:
        return None
    with torch.npu.device(query.device):
        dense_q = query.new_empty((batch, heads, q_rows, channels))
        padded_k = key.new_empty((batch, heads, key_rows, channels))
        padded_v = value.new_empty((batch, heads, pitch, channels))
        _pack_qkv[(48,)](
            query,
            key,
            value,
            dense_q,
            padded_k,
            padded_v,
            width,
            pitch,
            heads,
            channels,
            q_rows,
            triton.next_power_of_2(channels),
            32,
            triton.cdiv(key_rows, 32),
            batch * heads,
            key_rows,
        )
    return dense_q, padded_k, padded_v
