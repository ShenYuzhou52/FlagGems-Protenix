"""Gather dense FP32 feature rows for a shared vector of signed row indices."""

import logging

import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def _gather_rows(X, Ids, Out, count, rows, total, WIDTH: tl.constexpr):
    for tile in range(tl.program_id(0), total, tl.num_programs(0)):
        batch = tile // count
        source = tl.load(Ids + tile % count)
        source = tl.where((source >= 0) & (source < rows), source, 0)
        col = tl.arange(0, WIDTH)
        values = tl.load(X + (batch * rows + source) * WIDTH + col)
        tl.store(Out + tile * WIDTH + col, values)


def eligible(x, indices):
    if (
        x.ndim != 3
        or len(indices) != 2
        or indices[0] is not None
        or x.dtype != torch.float32
        or x.device.type != "npu"
        or x.is_nested
        or torch.is_grad_enabled()
    ):
        return False
    ids = indices[1]
    if (
        ids is None
        or ids.is_nested
        or ids.ndim != 1
        or ids.dtype != torch.int64
        or ids.device != x.device
    ):
        return False
    batch, rows, width = x.shape
    count = ids.numel()
    return (
        0 < count <= 16384
        and rows <= 16384
        and width in (64, 128, 256, 512)
        and 0 < x.numel() < 2**31
        # Compact row-map setup dominates small reads, even for wide rows.
        and batch * count >= 1024
        and 2**17 <= batch * count * width < 2**31
        and all(
            t.layout == torch.strided
            and not t.has_names()
            and not t.is_neg()
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            and torch_npu.get_npu_format(t) == 2
            for t in (x, ids)
        )
    )


def gather_rows(x, ids, original, keys):
    batch, rows, width = x.shape
    count = ids.numel()
    out = torch.empty((batch, count, width), dtype=x.dtype, device=x.device)
    # Delegate signed index normalization and bounds checking to the captured
    # backend on a compact row map. This avoids a device-to-host synchronization.
    table = torch.arange(rows, dtype=torch.int32, device=x.device)
    ids = original.call_boxed(keys, table, [ids])
    _gather_rows[(48,)](x, ids, out, count, rows, batch * count, width)
    return out


def install(lib):
    original = torch.library.get_kernel("aten::index.Tensor", "PrivateUse1")
    first = True

    def dispatch(keys, self, indices):
        nonlocal first
        if not eligible(self, indices):
            return original.call_boxed(keys, self, indices)
        if first:
            logging.getLogger(__name__).info(
                "Ascend shared row gather reached %s", tuple(self.shape)
            )
            first = False
        with torch.npu.device(self.device):
            return gather_rows(self, indices[1], original, keys)

    lib.impl("index.Tensor", dispatch, "PrivateUse1", with_keyset=True)
