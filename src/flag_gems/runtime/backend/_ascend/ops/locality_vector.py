"""Register the shape-independent AscendC vector implementation."""

import ctypes
import weakref
from functools import lru_cache

import torch
import torch_npu  # noqa: F401 - register torch.npu

from ..native import native_path
from .acl_loader import _check, _runtime


@lru_cache(None)
def _load(path, device):
    binary, function = ctypes.c_void_p(), ctypes.c_void_p()
    _check(
        _runtime().aclrtBinaryLoadFromFile(bytes(path), None, ctypes.byref(binary)),
        "load locality vector",
    )
    _check(
        _runtime().aclrtBinaryGetFunction(
            binary, b"gems_locality_vector_0", ctypes.byref(function)
        ),
        "resolve locality vector",
    )
    return binary, function


def install(owner):
    device = torch.npu.current_device()
    if torch.npu.get_device_name(device) != "Ascend910_9382":
        return
    binary, function = _load(native_path("locality_vector.o"), device)
    library = ctypes.CDLL(str(native_path("locality_vector_host.so")))
    library.enable_locality_vector.argtypes = [ctypes.c_int, ctypes.c_size_t]
    library.enable_locality_vector.restype = ctypes.c_char_p
    error = library.enable_locality_vector(device, function.value)
    if error:
        raise RuntimeError(error.decode())

    def release():
        library.disable_locality_vector()
        _ = binary

    weakref.finalize(owner, release)
