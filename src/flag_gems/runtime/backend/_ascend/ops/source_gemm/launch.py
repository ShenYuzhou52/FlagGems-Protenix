"""Launch the statically tiled device ELF built by bmm_v2/build.py."""
import ctypes
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock

import torch
import torch_npu


logger = logging.getLogger(__name__)
ptr = ctypes.c_void_p
_load_lock = Lock()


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
        ptr, ctypes.c_uint32, ptr, ptr, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t
    ]
    return lib


@lru_cache(None)
def _manifest(directory, device):
    data = json.loads((Path(directory) / "manifest.json").read_text())
    if data["soc"] != torch.npu.get_device_name(device):
        raise RuntimeError("BMM ELF target differs from the active NPU")
    return {tuple(entry["spec"]): entry for entry in data["kernels"]}


@lru_cache(None)
def _function(directory, device, spec):
    entry = _manifest(directory, device)[spec]
    path = Path(directory) / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {path}")
    lib = _runtime()
    binary, function = ptr(), ptr()
    _check(lib.aclrtBinaryLoadFromFile(bytes(path), None, ctypes.byref(binary)), "load BMM ELF")
    try:
        _check(lib.aclrtBinaryGetFunction(binary, entry["symbol"].encode(), ctypes.byref(function)),
               "resolve BMM symbol")
    except BaseException:
        lib.aclrtBinaryUnLoad(binary)
        raise
    # Keep the binary loaded for the process lifetime, including outstanding stream work.
    return binary, function, entry


def try_bmm(a, b, directory):
    if (a.dtype != torch.float32 or b.dtype != torch.float32 or a.device != b.device
            or a.ndim != 3 or b.ndim != 3 or a.size(0) != b.size(0) or a.size(2) != b.size(1)):
        return None
    ta, tb = not a.is_contiguous(), not b.is_contiguous()
    spec = (a.size(0), a.size(1), a.size(2), b.size(2), ta, tb)
    if spec not in _manifest(directory, a.device):
        return None
    option = torch_npu._C._npu_getOption
    if (torch.npu.matmul.allow_hf32 or option("CUBE_MATH_TYPE") not in (None, b"")
            or option("ACL_PRECISION_MODE") not in (None, b"", b"must_keep_origin_dtype")):
        return None
    for x, transposed in ((a, ta), (b, tb)):
        if (torch_npu.get_npu_format(x) != 2 or x.is_neg() or x.data_ptr() % 512
                or (transposed and not x.transpose(1, 2).is_contiguous())):
            return None
    with torch.npu.device(a.device):
        with _load_lock:
            _, fn, entry = _function(directory, a.device, spec)
        out = torch.empty((spec[0], spec[1], spec[3]), device=a.device, dtype=a.dtype)
        stream = torch.npu.current_stream(a.device)
        # npu_stream drains queued host submissions before a direct runtime launch.
        raw_stream = stream.npu_stream
        args = ctypes.create_string_buffer(entry["arg_bytes"])
        addresses = (ptr * 3)(a.data_ptr(), b.data_ptr(), out.data_ptr())
        ctypes.memmove(args, addresses, ctypes.sizeof(addresses))
        _check(_runtime().aclrtLaunchKernelWithHostArgs(
            fn, entry["blocks"], raw_stream, None, args, ctypes.sizeof(args), None, 0
        ), "launch source BMM")
        a.record_stream(stream)
        b.record_stream(stream)
    logger.debug("GEMS SOURCE BMM %s", entry["symbol"])
    return out
