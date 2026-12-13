"""Compile source BMM for runtime dimensions and retain queued current-stream submission."""

import ctypes
import fcntl
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from threading import RLock

import torch
import torch_npu

from ..native import native_path
from .acl_loader import _check, _runtime


def make_compiler():
    """Create a loader for one NPU. The returned closure owns all ELF handles."""
    root = Path(__file__).parent
    source = root / "source_gemm"
    torch.npu.current_device()  # Initialize the device before loading the queue extension.
    torch.ops.load_library(str(native_path("general_bmm_queue.so")))
    digest = hashlib.sha256()
    for file in sorted(source.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    cache = Path(os.environ.get("FLAGGEMS_CACHE_DIR", Path.home() / ".cache/flag_gems"))
    cache = cache / "source-bmm" / digest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    functions = {}
    lock = RLock()

    def compile_kernel(spec):
        with lock:
            if spec in functions:
                return functions[spec]
            work = cache / "-".join(str(int(d)) for d in spec)
            work.mkdir(exist_ok=True)
            with (work / "compile.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                metadata = work / "entry.json"
                if not metadata.exists():
                    command = [
                        sys.executable,
                        str(source / "source_linear_compile.py"),
                        str(work),
                        *(str(int(d)) for d in spec),
                    ]
                    with (work / "compile.log").open("w") as log:
                        subprocess.run(command, check=True, stdout=log, stderr=log)
                entry = json.loads(metadata.read_text())
                obj = work / entry["file"]
                if hashlib.sha256(obj.read_bytes()).hexdigest() != entry["sha256"]:
                    raise RuntimeError("Source BMM object checksum mismatch")
                binary, function = ctypes.c_void_p(), ctypes.c_void_p()
                _check(
                    _runtime().aclrtBinaryLoadFromFile(
                        bytes(obj), None, ctypes.byref(binary)
                    ),
                    "load BMM",
                )
                _check(
                    _runtime().aclrtBinaryGetFunction(
                        binary, entry["symbol"].encode(), ctypes.byref(function)
                    ),
                    "resolve BMM",
                )
                functions[spec] = binary, function.value, entry
                return functions[spec]

    return compile_kernel


def install(owner):
    compile_kernel = make_compiler()
    failed = set()
    logger = logging.getLogger(__name__)
    originals = {
        key: torch.library.get_kernel("aten::bmm", key)
        for key in ("PrivateUse1", "AutogradPrivateUse1")
    }

    def wrap(original):
        def dispatch(keys, a, b):
            valid = (
                not torch.is_grad_enabled()
                and a.ndim == b.ndim == 3
                and a.device == b.device
                and a.device.type == "npu"
                and a.shape[0] == b.shape[0]
                and a.shape[2] == b.shape[1]
                and a.numel() > 0
                and b.numel() > 0
            )
            transposes = []
            for x in (a, b):
                transposed = not x.is_contiguous()
                transposes.append(transposed)
                valid = valid and (
                    x.dtype == torch.float32
                    and not x.is_neg()
                    and x.data_ptr() % 512 == 0
                    and torch_npu.get_npu_format(x) in (0, 2)
                    and (not transposed or x.transpose(1, 2).is_contiguous())
                )
            if not valid:
                return original.call_boxed(keys, a, b)
            spec = (a.shape[0], a.shape[1], a.shape[2], b.shape[2], *transposes)
            with torch.npu.device(a.device):
                if spec in failed:
                    return original.call_boxed(keys, a, b)
                try:
                    _binary, function, entry = compile_kernel(spec)
                except subprocess.CalledProcessError:
                    failed.add(spec)
                    logger.exception(
                        "Source BMM compiler rejected the input descriptors, using the captured backend"
                    )
                    return original.call_boxed(keys, a, b)
                out = torch.empty(
                    (spec[0], spec[1], spec[3]), device=a.device, dtype=a.dtype
                )
                torch.ops.protenix_src_bmm.enqueue(
                    a,
                    b,
                    out,
                    function,
                    entry["blocks"],
                    entry["arg_bytes"],
                    entry["symbol"],
                )
            return out

        return dispatch

    for key, original in originals.items():
        owner.impl("bmm", wrap(original), key, with_keyset=True)
