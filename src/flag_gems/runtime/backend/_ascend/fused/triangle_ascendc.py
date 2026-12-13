"""FP32 triangle normalization for padded 910C matrix products."""

import ctypes
from functools import lru_cache

import torch
import torch_npu

from ..native import native_path


@lru_cache(None)
def _kernel():
    library = ctypes.CDLL(str(native_path("libtriangle_general.so")))
    fn = library.aclrtlaunch_gems_triangle_locality
    fn.argtypes = [ctypes.c_uint32] + [ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 3
    fn.restype = ctypes.c_uint32
    return fn


def normalize(scores, mask, bias, *, reuse_scores=False):
    if scores.ndim != 4 or scores.device.type != "npu" or torch.is_grad_enabled():
        return None
    batch, heads, width, pitch = scores.shape
    if (
        not 0 < width <= 2040
        or scores.shape != (batch, heads, width, (width + 7) // 8 * 8)
        or mask.shape != (batch, 1, 1, width)
        or bias.shape != (1, heads, width, width)
        or not 0 < batch
        or scores.numel() > 2**32 - 1
        or not scores.is_contiguous()
        or any(
            t.dtype != torch.float32
            or t.device != scores.device
            or t.is_neg()
            or torch_npu.get_npu_format(t) not in (0, 2)
            for t in (scores, mask, bias)
        )
    ):
        return None
    with torch.npu.device(scores.device):
        packed_mask = mask.contiguous()
        packed_bias = bias.contiguous()
        # The attention caller owns fresh matmul scores and can reuse their storage.
        result = (
            scores if reuse_scores else scores.new_empty((batch, heads, width, pitch))
        )
        stream = torch.npu.current_stream(scores.device)
        status = _kernel()(
            48,
            stream.npu_stream,
            scores.data_ptr(),
            packed_mask.data_ptr(),
            packed_bias.data_ptr(),
            result.data_ptr(),
            batch,
            width,
            heads,
        )
        if status:
            raise RuntimeError(f"triangle_norm launch returned {status}")
        # Inputs allocated on this stream follow its launch order. Callers using a
        # different allocation stream retain the usual record_stream responsibility.
        return result
