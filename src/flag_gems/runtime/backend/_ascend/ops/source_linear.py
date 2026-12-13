"""Compile and cache FP32 linear kernels for arbitrary supported input dimensions."""

import ctypes
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import sys
import weakref
from pathlib import Path
from threading import RLock

import torch
import torch_npu  # noqa: F401 - register torch.npu

from ..native import native_path
from .acl_loader import _check, _runtime

logger = logging.getLogger(__name__)
_compile_type = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int
)


def install(owner):
    root = Path(__file__).parent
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
    source = root / "source_gemm"
    digest = hashlib.sha256()
    for file in sorted(source.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".cache/flag_gems"))
    cache = cache / "source-linear" / digest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    lock = RLock()
    handles = []
    failed = set()

    def compile_kernel(m, k, n, bias):
        key = (m, k, n, bias)
        with lock:
            if key in failed:
                return 1
            work = cache / ("%d-%d-%d-%d" % key)
            work.mkdir(exist_ok=True)
            try:
                with (work / "compile.lock").open("a") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    metadata = work / "entry.json"
                    if not metadata.exists():
                        command = [
                            sys.executable,
                            str(source / "source_linear_compile.py"),
                            str(work),
                            "1",
                            str(m),
                            str(k),
                            str(n),
                            "0",
                            "1",
                        ]
                        if bias:
                            command.append("--bias")
                        with (work / "compile.log").open("w") as log:
                            subprocess.run(command, check=True, stdout=log, stderr=log)
                    entry = json.loads(metadata.read_text())
                    obj = work / entry["file"]
                    if hashlib.sha256(obj.read_bytes()).hexdigest() != entry["sha256"]:
                        raise RuntimeError("Source GEMM binary checksum mismatch")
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
