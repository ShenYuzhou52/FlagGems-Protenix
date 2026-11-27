"""Forward Protenix's four ATen overloads to the captured torch_npu kernels."""
import logging
from threading import Lock

import torch

_ops = ("mm", "bmm", "mean", "sigmoid")
_lock = Lock()
_library = None
logger = logging.getLogger(__name__)


def _forward(op, kernel, record):
    if record:
        def forward(keys, *args, **kwargs):
            logger.debug("GEMS TORCH_NPU %s", op)
            return kernel.call_boxed(keys, *args, **kwargs)
        return forward
    return kernel.call_boxed


def enable_torch_npu(*, record=False, path=None):
    """Install process-wide native forwarding once, in a fresh Ascend process.

    The default overloads of mm, bmm, mean and sigmoid forward to their original
    PrivateUse1 kernels. Autograd, other overloads, and other devices keep their
    registrations. PyTorch 2.10 with torch.library.get_kernel is required.
    """
    import flag_gems
    from flag_gems.logging_utils import setup_flaggems_logging

    global _library
    with _lock:
        if _library is not None:
            return
        if flag_gems.vendor_name != "ascend" or not hasattr(torch.library, "get_kernel"):
            raise RuntimeError("Native forwarding requires Ascend and torch.library.get_kernel (tested on 2.10)")
        if getattr(flag_gems, "current_work_registrar", None) is not None:
            raise RuntimeError("Select native forwarding before registering other FlagGems operators")
        key = "PrivateUse1"
        for op in _ops:
            if not torch._C._dispatch_has_kernel_for_dispatch_key(f"aten::{op}", key):
                raise RuntimeError(f"No native {key} kernel for aten::{op}")
        originals = {op: torch.library.get_kernel(f"aten::{op}", key) for op in _ops}
        lib = torch.library.Library("aten", "IMPL")
        try:
            for op, kernel in originals.items():
                lib.impl(op, _forward(op, kernel, record), key, with_keyset=True)
            if record:
                setup_flaggems_logging(path=path, record=True, once=False)
        except BaseException:
            lib._destroy()
            raise
        _library = lib
