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
    lanes: tl.constexpr,
    block: tl.constexpr,
    tiles: tl.constexpr,
    groups: tl.constexpr,
):
    for tile in range(tl.program_id(0), groups * tiles, tl.num_programs(0)):
        group = tile // tiles
        row = tile % tiles * block + tl.arange(0, block)
        col = tl.arange(0, lanes)
        src = (
            (group // heads * width + row[:, None]) * heads + group % heads
        ) * channels + col[None, :]
        dense = (group * width + row[:, None]) * channels + col[None, :]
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
            out_q + dense, q_tile, (row[:, None] < width) & (col[None, :] < channels)
        )
        tl.store(
            out_k + padded, k_tile, (row[:, None] < pitch) & (col[None, :] < channels)
        )
        tl.store(
            out_v + padded, v_tile, (row[:, None] < pitch) & (col[None, :] < channels)
        )


def try_pack(query, key, value, *, allow_48=False):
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
    pitch = triton.cdiv(width, 8) * 8
    with torch.npu.device(query.device):
        dense_q = query.new_empty(query.shape)
        padded_k = key.new_empty((batch, heads, pitch, channels))
        padded_v = torch.empty_like(padded_k)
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
            triton.next_power_of_2(channels),
            32,
            triton.cdiv(pitch, 32),
            batch * heads,
        )
    return dense_q, padded_k, padded_v
