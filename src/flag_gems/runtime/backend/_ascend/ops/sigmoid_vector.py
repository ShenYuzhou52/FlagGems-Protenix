"""Dense FP32 inference Sigmoid for Ascend vector cores."""

import os
from functools import lru_cache

import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.utils import tl_extra_shim

exp2 = tl_extra_shim.exp2
_TILE = int(os.environ.get("FLAG_GEMS_ASCEND_SIGMOID_TILE", "4096"))
if _TILE not in (512, 1024, 2048, 4096, 8192):
    raise ValueError("Unsupported Ascend Sigmoid vector tile")
_runners = {}


@triton.jit
def _sigmoid_vector_kernel(x, out, n, TILE: tl.constexpr, ONE_WAVE: tl.constexpr):
    if ONE_WAVE:
        offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
        valid = offset < n
        value = tl.load(x + offset, mask=valid, other=0.0)
        result = 1.0 / (1.0 + exp2(-value * 1.4426950408889634))
        tl.store(out + offset, result, mask=valid)
    else:
        for tile in range(tl.program_id(0), tl.cdiv(n, TILE), tl.num_programs(0)):
            offset = tile * TILE + tl.arange(0, TILE)
            valid = offset < n
            value = tl.load(x + offset, mask=valid, other=0.0)
            result = 1.0 / (1.0 + exp2(-value * 1.4426950408889634))
            tl.store(out + offset, result, mask=valid)


@lru_cache(maxsize=32)
def _vector_cores(device_index):
    return int(
        driver.active.utils.get_device_properties(device_index)["num_vectorcore"]
    )


def launch(x, tile):
    """Call on x's current device with an aligned, contiguous FP32 ND input."""
    n = x.numel()
    output = torch.empty_like(x)
    # Match Triton's pointer specialization, including external tensor storage.
    key = (x.device.index, n, tile, x.data_ptr() % 16, output.data_ptr() % 16)
    runner = _runners.get(key)
    if runner is None:
        grid = (min(_vector_cores(x.device.index), triton.cdiv(n, tile)), 1, 1)
        compiled = _sigmoid_vector_kernel[grid](
            x, output, n, tile, grid[0] * tile >= n, enable_fp_fusion=False
        )
        if len(_runners) < 256:
            _runners[key] = (compiled[grid], grid[0] * tile >= n)
    else:
        # CompiledKernel obtains the current stream for every invocation.
        launch_kernel, one_wave = runner
        launch_kernel(x, output, n, tile, one_wave)
    return output


def try_vector_sigmoid(x):
    if (
        x.dtype != torch.float32
        or not x.is_contiguous()
        or x.is_neg()
        or not 0 < x.numel() <= 2**31 - 8192
        or torch_npu.get_npu_format(x) != 2
    ):
        return None
    if torch.npu.current_device() != x.device.index:
        return None
    return launch(x, _TILE)
