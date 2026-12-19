"""Generic safe-softmax specialization cache with a C++ dispatch hot path."""

import ctypes
import logging
import weakref
from threading import RLock

import torch
import triton

from ..native import native_path
from .softmax_fp32 import _softmax_rows_kernel

_callback = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_int)
logger = logging.getLogger(__name__)


def install(owner):
    device = torch.npu.current_device()
    library = ctypes.CDLL(str(native_path("general_softmax_host.so")))
    handles = []
    lock = RLock()

    def compile_kernel(width):
        try:
            with lock, torch.inference_mode(), torch.npu.device(device):
                columns = triton.next_power_of_2(width)
                tile = min(32, 4096 // columns)
                x = torch.zeros((31, width), device="npu", dtype=torch.float32)
                y = torch.empty_like(x)
                kernel = _softmax_rows_kernel[(48, 1, 1)](
                    x,
                    y,
                    31,
                    width,
                    columns,
                    tile,
                    False,
                    True,
                    2,
                    enable_fp_fusion=False,
                )
                handles.append(kernel)
                return int(kernel.function)
        except Exception:
            logger.exception("Generic safe-softmax compilation failed")
            return 0

    callback = _callback(compile_kernel)
    library.enable_softmax.argtypes = [ctypes.c_int, _callback]
    library.enable_softmax.restype = ctypes.c_char_p
    error = library.enable_softmax(device, callback)
    if error:
        raise RuntimeError(error.decode())

    def release():
        library.disable_softmax()
        _ = callback, handles

    weakref.finalize(owner, release)
