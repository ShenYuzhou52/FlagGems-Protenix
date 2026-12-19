"""JIT specialization cache for generic row normalization with C++ hot-path submission."""

import ctypes
import logging
import weakref
from threading import RLock

import torch
import triton

from ..native import native_path
from .row_norm_kernel import _protenix_denoiser_norm

_callback = ctypes.CFUNCTYPE(
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_bool,
    ctypes.c_bool,
    ctypes.c_bool,
    ctypes.c_double,
)
logger = logging.getLogger(__name__)


def install(owner):
    device = torch.npu.current_device()
    library = ctypes.CDLL(str(native_path("general_norm_host.so")))
    handles = []
    lock = RLock()

    def compile_kernel(width, affine, shift, sliced, eps):
        try:
            with lock, torch.inference_mode(), torch.npu.device(device):
                # Scalars remain runtime arguments. Tensor dimensions are compilation probes.
                columns = triton.next_power_of_2(width)
                tile = min(32, 4096 // columns)
                # For dense power-of-two rows there are no masked columns.
                # Two 4096-element blocks fit the vector scratch budget.
                if (
                    not sliced
                    and width == columns
                    and 64 <= width <= 256
                    and affine
                    and not shift
                ):
                    tile = 8192 // width
                x = torch.zeros((3, 17, width), dtype=torch.float32, device="npu")
                weight = torch.ones(width, dtype=x.dtype, device=x.device)
                out = torch.empty_like(x)
                kernel = _protenix_denoiser_norm[(48, 1, 1)](
                    x,
                    weight,
                    weight,
                    out,
                    31,
                    17,
                    17 * width,
                    width,
                    tile,
                    columns,
                    affine,
                    shift,
                    sliced,
                    eps,
                    enable_fp_fusion=False,
                )
                handles.append(kernel)
                return int(kernel.function)
        except Exception:
            logger.exception("Generic normalization compilation failed")
            return 0

    callback = _callback(compile_kernel)
    library.enable_general_norm.argtypes = [ctypes.c_int, _callback]
    library.enable_general_norm.restype = ctypes.c_char_p
    error = library.enable_general_norm(device, callback)
    if error:
        raise RuntimeError(error.decode())

    def release():
        library.disable_general_norm()
        _ = callback, handles

    weakref.finalize(owner, release)
