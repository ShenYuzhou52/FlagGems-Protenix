"""Ascend override for the ordinary FlagGems sigmoid entry."""

import os

import torch

from flag_gems.ops.sigmoid import sigmoid as generic_sigmoid

_VECTOR_ENABLED = os.getenv("FLAG_GEMS_ASCEND_SIGMOID_VECTOR_FP32") == "1"


def sigmoid(self):
    if _VECTOR_ENABLED and self.device.type == "npu" and not torch.is_grad_enabled():
        from .sigmoid_vector import try_vector_sigmoid

        result = try_vector_sigmoid(self)
        if result is not None:
            return result
    return generic_sigmoid(self)
