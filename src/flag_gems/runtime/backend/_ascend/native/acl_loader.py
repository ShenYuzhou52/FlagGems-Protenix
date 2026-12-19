"""AscendCL bindings shared by the Linear, BMM and vector launchers."""

import ctypes
from functools import lru_cache

ptr = ctypes.c_void_p


def _check(ret, operation):
    if ret:
        raise RuntimeError(f"{operation} failed with AscendCL status {ret}")


@lru_cache(None)
def _runtime():
    lib = ctypes.CDLL("libascendcl.so")
    lib.aclrtBinaryLoadFromFile.argtypes = [ctypes.c_char_p, ptr, ctypes.POINTER(ptr)]
    lib.aclrtBinaryGetFunction.argtypes = [ptr, ctypes.c_char_p, ctypes.POINTER(ptr)]
    lib.aclrtBinaryUnLoad.argtypes = [ptr]
    lib.aclrtLaunchKernelWithHostArgs.argtypes = [
        ptr,
        ctypes.c_uint32,
        ptr,
        ptr,
        ptr,
        ctypes.c_size_t,
        ptr,
        ctypes.c_size_t,
    ]
    return lib
