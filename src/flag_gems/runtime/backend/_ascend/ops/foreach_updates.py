"""Batch eager Adam updates and gradient scaling at their native ATen entries."""

import logging
import math

import torch

from ..native import native_path


def _disjoint(intervals):
    intervals.sort()
    return all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))


def _compatible_adam_lists(params, first, denom, steps):
    if not (len(params) == len(first) == len(denom) == len(steps) and len(params) > 1):
        return False
    scale = steps[0]
    if (
        type(scale) is not float
        or not scale
        or not math.isfinite(scale)
        or steps.count(scale) != len(steps)
    ):
        return False
    intervals = []
    device = params[0].device
    for tensors in zip(params, first, denom):
        if not (tensors[0].shape == tensors[1].shape == tensors[2].shape):
            return False
        for tensor in tensors:
            if (
                tensor.device != device
                or tensor.dtype != torch.float32
                or not tensor.is_contiguous()
                or not tensor.numel()
            ):
                return False
            ptr = tensor.data_ptr()
            intervals.append((ptr, ptr + 4 * tensor.numel()))
    return _disjoint(intervals)


def install(lib, include, record, *, training=False):
    logger = logging.getLogger("flag_gems.ascend_train_foreach")
    if "protenix_batched_updates" in include:
        import ctypes
        import weakref

        if any(op in include for op in ("protenix_adam_addcdiv", "protenix_clip_mul")):
            raise ValueError(
                "The C++ and Python batch routes register the same ATen operators"
            )
        try:
            vectors = (
                ctypes.CDLL(str(native_path("vector_train.so"))) if training else None
            )
        except FileNotFoundError:
            vectors = None
        if hasattr(vectors, "enable_vector_lists") and hasattr(
            torch.ops.flag_gems_ascend, "partial_norms"
        ):
            vectors.enable_vector_lists.restype = ctypes.c_char_p
            vectors.disable_vector_lists.restype = None
            error = vectors.enable_vector_lists()
            if error:
                raise RuntimeError(error.decode())
            weakref.finalize(lib, vectors.disable_vector_lists)
            return [op for op in include if op != "protenix_batched_updates"]
        path = native_path("train_foreach_dispatch.so")
        backend = ctypes.CDLL(str(path))
        backend.install_batched_updates.restype = ctypes.c_char_p
        backend.release_batched_updates.restype = None
        error = backend.install_batched_updates()
        if error:
            raise RuntimeError(error.decode())
        weakref.finalize(lib, backend.release_batched_updates)
        return [op for op in include if op != "protenix_batched_updates"]
    if "protenix_adam_addcdiv" in include:
        schema = "_foreach_addcdiv_.ScalarList"
        original_addcdiv = torch.library.get_kernel("aten::" + schema, "PrivateUse1")

        def addcdiv(keys, self, tensor1, tensor2, scalars):
            if _compatible_adam_lists(self, tensor1, tensor2, scalars):
                if record:
                    logger.debug("Batched Adam addcdiv for %d tensors", len(self))
                return torch.ops.aten._foreach_addcdiv_.Scalar(
                    self, tensor1, tensor2, value=scalars[0]
                )
            return original_addcdiv.call_boxed(keys, self, tensor1, tensor2, scalars)

        lib.impl(schema, addcdiv, "PrivateUse1", with_keyset=True)
    if "protenix_clip_mul" in include:
        schema = "_foreach_mul_.Tensor"
        original_mul = torch.library.get_kernel("aten::" + schema, "PrivateUse1")

        def mul(keys, self, other):
            if (
                not torch.is_grad_enabled()
                and len(self) > 1
                and other.ndim == 0
                and other.dtype == torch.float32
                and other.device.type == "npu"
                and all(
                    x.device == other.device
                    and x.dtype == torch.float32
                    and x.is_contiguous()
                    and x.numel()
                    for x in self
                )
            ):
                ptr = other.data_ptr()
                intervals = [(ptr, ptr + 4)]
                for tensor in self:
                    start = tensor.data_ptr()
                    intervals.append((start, start + 4 * tensor.numel()))
                if _disjoint(intervals):
                    if record:
                        logger.debug(
                            "Batched gradient scaling for %d tensors", len(self)
                        )
                    return torch.ops.aten._foreach_mul_.Scalar(self, other.item())
            return original_mul.call_boxed(keys, self, other)

        lib.impl(schema, mul, "PrivateUse1", with_keyset=True)
    return [
        op for op in include if op not in ("protenix_adam_addcdiv", "protenix_clip_mul")
    ]
