"""Eager, unit-scale attention with a fused local-window bias and safe softmax."""

import ctypes
import logging
import weakref
from threading import RLock

import torch
import triton
import triton.language as tl

from ..native import native_path


@triton.jit
def _denoise_bias_softmax_kernel(
    Scores, Bias, rows, width: tl.constexpr, nc: tl.constexpr, nr: tl.constexpr
):
    col = tl.arange(0, nc)
    for tile in range(tl.program_id(0), tl.cdiv(rows, nr), tl.num_programs(0)):
        row = tile * nr + tl.arange(0, nr)
        valid = (row[:, None] < rows) & (col[None, :] < width)
        offset = row[:, None] * width + col[None, :]
        x = tl.load(Scores + offset, valid, other=-float("inf"))
        x += tl.load(Bias + offset, valid, other=0.0)
        peak = tl.max(x, 1)
        peak = tl.where(peak == -float("inf"), 0.0, peak)
        ex = tl.exp(x - peak[:, None])
        denom = tl.sum(ex, 1)
        denom = tl.where(denom == 0.0, 1.0, denom)
        tl.store(Scores + offset, ex / denom[:, None], valid)


_callback = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_int)
logger = logging.getLogger(__name__)


def install(owner):
    device = torch.npu.current_device()
    library = ctypes.CDLL(str(native_path("denoise_sdpa_host.so")))
    handles = []
    lock = RLock()

    def compile_kernel(width):
        try:
            with lock, torch.inference_mode(), torch.npu.device(device):
                columns = triton.next_power_of_2(width)
                tile = min(32, 4096 // columns)
                x = torch.zeros((31, width), device="npu", dtype=torch.float32)
                kernel = _denoise_bias_softmax_kernel[(48, 1, 1)](
                    x,
                    torch.zeros_like(x),
                    31,
                    width,
                    columns,
                    tile,
                    enable_fp_fusion=False,
                )
                handles.append(kernel)
                return int(kernel.function)
        except Exception:
            logger.exception("Bias softmax compilation failed")
            return 0

    callback = _callback(compile_kernel)
    library.enable_attention.argtypes = [ctypes.c_int, _callback]
    library.enable_attention.restype = ctypes.c_char_p
    error = library.enable_attention(device, callback)
    if error:
        raise RuntimeError(error.decode())

    def release():
        library.disable_attention()
        _ = callback, handles

    weakref.finalize(owner, release)
