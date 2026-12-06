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

"""IEEE FP32 pointwise convolution over narrow output channels in NCHW layout."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _pointwise(
    x,
    weight,
    bias,
    out,
    spatial,
    channels_in: tl.constexpr,
    channels_out: tl.constexpr,
    has_bias: tl.constexpr,
    positions: tl.constexpr,
    depth: tl.constexpr,
    outputs: tl.constexpr,
):
    pos = tl.program_id(0) * positions + tl.arange(0, positions)
    co = tl.program_id(1) * outputs + tl.arange(0, outputs)
    batch = tl.program_id(2)
    acc = tl.full((outputs, positions), 0.0, tl.float32)
    for block in range(tl.cdiv(channels_in, depth)):
        ci = block * depth + tl.arange(0, depth)
        weights = tl.load(
            weight + co[:, None] * channels_in + ci[None, :],
            (co[:, None] < channels_out) & (ci[None, :] < channels_in),
            other=0.0,
        )
        values = tl.load(
            x + (batch * channels_in + ci[:, None]) * spatial + pos[None, :],
            (ci[:, None] < channels_in) & (pos[None, :] < spatial),
            other=0.0,
        )
        acc += tl.dot(weights, values, input_precision="ieee")
    if has_bias:
        acc += tl.load(bias + co, co < channels_out, other=0.0)[:, None]
    else:
        acc += 0.0
    tl.store(
        out + (batch * channels_out + co[:, None]) * spatial + pos[None, :],
        acc,
        (co[:, None] < channels_out) & (pos[None, :] < spatial),
    )


def try_pointwise(x, weight, bias, out):
    """Multiply contiguous pixel runs by a tile of output-channel weights."""
    batch, channels_in, height, width = x.shape
    channels_out = weight.size(0)
    spatial = height * width
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or weight.shape != (channels_out, channels_in, 1, 1)
        or not 0 < batch <= 65535
        or spatial < 128
        or not 8 <= channels_out <= 32
        or channels_in < 2 * channels_out
        or out.shape != (batch, channels_out, height, width)
        or (bias is not None and bias.shape != (channels_out,))
        or max(x.numel(), out.numel(), weight.numel()) >= 2**31
    ):
        return False
    tensors = (x, weight, out) if bias is None else (x, weight, out, bias)
    if any(
        t.device != x.device
        or t.dtype != x.dtype
        or t.layout != torch.strided
        or t.is_nested
        or t.has_names()
        or t.is_neg()
        or not t.is_contiguous()
        for t in tensors
    ):
        return False
    with torch_device_fn.device(x.device):
        _pointwise[(triton.cdiv(spatial, 128), triton.cdiv(channels_out, 16), batch)](
            x,
            weight,
            bias if bias is not None else x,
            out,
            spatial,
            channels_in,
            channels_out,
            bias is not None,
            128,
            32,
            16,
            num_warps=4,
            num_stages=1,
        )
    return True
