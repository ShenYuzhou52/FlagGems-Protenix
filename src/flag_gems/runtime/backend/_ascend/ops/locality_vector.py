"""Register the shape-independent AscendC vector implementation."""

import ctypes
import os
import weakref
from functools import lru_cache

import torch
import torch_npu  # noqa: F401 - register torch.npu

from ..native import native_path
from ..native.acl_loader import _check, _runtime


@lru_cache(None)
def _load(path, device, symbol=b"gems_locality_vector_0"):
    binary, function = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        _runtime().aclrtBinaryLoadFromFile(bytes(path), None, ctypes.byref(binary)),
        "load locality vector",
    )
    _check(
        _runtime().aclrtBinaryGetFunction(binary, symbol, ctypes.byref(function)),
        "resolve locality vector",
    )
    return binary, function


def install(owner, *, training=False):
    device = torch.npu.current_device()
    if torch.npu.get_device_name(device) != "Ascend910_9382":
        return
    binary, function = _load(native_path("locality_vector.o"), device)
    try:
        host = native_path("vector_train.so")
    except FileNotFoundError:
        host = native_path("locality_vector_host.so")
    library = ctypes.CDLL(str(host))
    training = training and hasattr(library, "enable_training_vector")
    activate = (
        library.enable_training_vector if training else library.enable_locality_vector
    )
    activate.argtypes = [ctypes.c_int, ctypes.c_size_t]
    activate.restype = ctypes.c_char_p
    error = activate(device, function.value)
    if error:
        raise RuntimeError(error.decode())

    # Keep callbacks and compiled kernels alive for the registration lifetime.
    extra = None
    if hasattr(library, "set_prefetch"):
        try:
            obj = native_path("prefetch_vector.o")
        except FileNotFoundError:
            pass
        else:
            extra = _load(obj, device, b"gems_prefetch_vector_0")
            library.set_prefetch.argtypes = [ctypes.c_size_t]
            library.set_prefetch.restype = None
            library.set_prefetch(extra[1].value)
    rows = None
    if hasattr(library, "set_rows") and (
        training
        or os.getenv("PROTENIX_EAGER_INFERENCE_MODE") == "1"
        or hasattr(torch.ops.protenix_triangle, "attention")
    ):
        from .strided_rows import register

        rows = register(library, device, training=training)

    def release():
        library.disable_locality_vector()
        _ = binary, rows, extra

    weakref.finalize(owner, release)
