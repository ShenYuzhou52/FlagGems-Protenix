"""NPU matmul and first-order backward using FP32 source kernels."""

import ctypes
import logging
import weakref

import torch
import triton

from ..native import native_path
from .head_product import product
from .source_bmm import make_compiler


def install(owner, *, training=False):
    device = torch.npu.current_device()
    if torch.npu.get_device_name(device) != "Ascend910_9382":
        return
    lib = ctypes.CDLL(str(native_path("train_product.so")))
    signature = [ctypes.c_int64] * 3 + [ctypes.c_int]
    callback = ctypes.CFUNCTYPE(ctypes.c_int, *signature)

    class Head(ctypes.Structure):
        _fields_ = [
            ("fn", ctypes.c_size_t),
            ("grid", ctypes.c_uint32),
            ("blocks", ctypes.c_uint32),
        ]

    compile_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(Head)
    )
    modules = []

    @compile_type
    def add_head(layout, ptr):
        try:
            # This entry accepts only the blockified 3-pointer Ascend ABI.
            if not triton.__version__.startswith("3.5."):
                return 1
            from triton.backends.ascend.driver import NPUUtils

            npu_utils = NPUUtils()
            batch, h, m, k, n = layout[:5]
            with torch.no_grad(), torch.npu.device(device):
                x = torch.empty_strided(
                    (batch, h, m, k),
                    tuple(layout[5:9]),
                    device="npu",
                    dtype=torch.float32,
                )
                w = torch.empty_strided(
                    (batch, h, k, n),
                    tuple(layout[9:13]),
                    device="npu",
                    dtype=torch.float32,
                )
                y = torch.empty((batch, h, m, n), device="npu", dtype=torch.float32)
                kernel, grid = product(x, w, y)
                meta = kernel.metadata
                if (
                    meta.mix_mode != "mix"
                    or getattr(meta, "workspace_size", 0) > 0
                    or getattr(meta, "lock_num", 0) > 0
                    or meta.enable_sync_block_lock
                    or not meta.enable_auto_blockify
                    or meta.force_simt_only
                ):
                    return 1
                modules.append(kernel)
                ptr[0] = Head(
                    int(kernel.function), grid, min(grid, npu_utils.get_aicore_num())
                )
                return 0
        except Exception:
            logging.getLogger(__name__).exception("Head compiler failure")
            return 1

    activate = (
        getattr(lib, "enable_training_mm", lib.enable_product)
        if training
        else lib.enable_product
    )
    activate.argtypes = [ctypes.c_int, callback, compile_type]
    activate.restype = ctypes.c_char_p
    lib.add_product.argtypes = signature + [
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    compile_kernel = make_compiler()
    failed = set()

    @callback
    def add(m, k, n, order):
        spec = (1, m, k, n, order == 2, order == 1)
        if spec in failed:
            return 1
        try:
            with torch.npu.device(device):
                _, handle, entry = compile_kernel(spec)
            return lib.add_product(
                m,
                k,
                n,
                order,
                handle,
                entry["blocks"],
                entry["arg_bytes"],
                entry["symbol"].encode(),
            )
        except Exception:
            logging.getLogger(__name__).exception(
                "Cannot register FP32 product %s", spec
            )
            failed.add(spec)
            return 1

    error = activate(device, add, add_head)
    if error:
        raise RuntimeError(error.decode())

    def release():
        lib.disable_product()
        _ = add, add_head, modules

    weakref.finalize(owner, release)
