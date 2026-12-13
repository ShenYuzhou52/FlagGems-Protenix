"""Dispatch the generic shared-row-index scatter implementation."""

import logging

import torch
import torch_npu

from .scatter_rows import scatter_rows_


def install(lib, record):
    original = torch.library.get_kernel("aten::scatter_add_", "PrivateUse1")
    logger = logging.getLogger(__name__)

    def dispatch(keys, dst, dim, index, src):
        valid = (
            src.ndim in (2, 3)
            and dim in (-2, src.ndim - 2)
            and all(
                t.layout == torch.strided
                and t.device.type == "npu"
                and torch_npu.get_npu_format(t) == 2
                for t in (dst, index, src)
            )
        )
        if valid:
            with torch.npu.device(src.device):
                result = scatter_rows_(dst, dim, index, src)
            if result is not None:
                if record:
                    logger.debug("GEMS shared row scatter")
                return result
        return original.call_boxed(keys, dst, dim, index, src)

    lib.impl("scatter_add_", dispatch, "PrivateUse1", with_keyset=True)
