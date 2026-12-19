"""Compile and cache FP32 linear kernels for arbitrary supported input dimensions."""

import ctypes
import logging
import weakref
from threading import RLock

import torch
import torch_npu  # noqa: F401 - register torch.npu

from ..native import native_path
from ..native.acl_loader import _check, _runtime
from .gemm_utils import compiled_gemm, gemm_cache

logger = logging.getLogger(__name__)
_compile_type = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int
)


def install(owner):
    device = torch.npu.current_device()
    if torch.npu.get_device_name(device) != "Ascend910_9382":
        return
    library = ctypes.CDLL(str(native_path("linear_dispatch.so")))
    library.add_linear.argtypes = [ctypes.c_int64] * 3 + [
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    library.set_linear_compiler.argtypes = [_compile_type]
    library.enable_linear.argtypes = [ctypes.c_int]
    library.enable_linear.restype = ctypes.c_char_p
    library.disable_linear.argtypes = []
    cache = gemm_cache("source-linear")
    lock = RLock()
    handles = []
    failed = set()

    def compile_kernel(m, k, n, bias):
        key = (m, k, n, bias)
        with lock:
            if key in failed:
                return 1
            try:
                spec = (1, m, k, n, 0, 1)
                with compiled_gemm(cache, key, spec, bias=bias) as (obj, entry):
                    binary, function = ctypes.c_void_p(), ctypes.c_void_p()
                    with torch.npu.device(device):
                        _check(
                            _runtime().aclrtBinaryLoadFromFile(
                                bytes(obj), None, ctypes.byref(binary)
                            ),
                            "load linear ELF",
                        )
                        _check(
                            _runtime().aclrtBinaryGetFunction(
                                binary, entry["symbol"].encode(), ctypes.byref(function)
                            ),
                            "resolve linear ELF",
                        )
                    handles.append(binary)
                    status = library.add_linear(
                        m,
                        k,
                        n,
                        bias,
                        function.value,
                        entry["blocks"],
                        entry["arg_bytes"],
                        entry["symbol"].encode(),
                    )
                    if status:
                        raise RuntimeError("Source GEMM registration failed")
                return 0
            except Exception:
                failed.add(key)
                logger.exception(
                    "Source linear compilation failed for dimensions %s", key
                )
                return 1

    callback = _compile_type(compile_kernel)
    library.set_linear_compiler(callback)
    error = library.enable_linear(device)
    if error:
        raise RuntimeError(error.decode())

    def release():
        library.disable_linear()
        # Retain callback and ELF handles through the dispatcher's lifetime.
        _ = callback, handles

    weakref.finalize(owner, release)
    from .source_bmm import install as install_bmm

    install_bmm(owner)
