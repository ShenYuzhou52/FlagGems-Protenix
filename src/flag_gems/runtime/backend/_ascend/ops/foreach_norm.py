"""Batch equal-shaped FP32 gradient norms on the Ascend eager training path."""

import logging
from collections import defaultdict

import torch
import triton
import triton.language as tl


@triton.jit
def _row_norm(x, norms, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    value = tl.load(x + row * width + col, mask=col < width, other=0.0)
    tl.store(norms + row, tl.sqrt(tl.sum(value * value, axis=0)))


def install(lib, record):
    op = "_foreach_norm.Scalar"
    native = torch.library.get_kernel("aten::" + op, "PrivateUse1")
    logger = logging.getLogger("flag_gems.ascend_foreach_norm")

    def dispatch(keys, self, ord=2, *, dtype=None):
        if (
            not self
            or ord != 2
            or dtype not in (None, torch.float32)
            or not all(
                x.device == self[0].device
                and x.is_contiguous()
                and x.dtype == torch.float32
                for x in self
            )
        ):
            return native.call_boxed(keys, self, ord, dtype=dtype)
        rows = defaultdict(list)
        for i, x in enumerate(self):
            rows[x.shape].append(i)
        output = [None] * len(self)
        delegated = []
        grouped = 0
        with torch.npu.device(self[0].device):
            for indices in rows.values():
                width = self[indices[0]].numel()
                if width == 0 or width > 16384 or len(indices) < 4:
                    delegated.extend(indices)
                    continue
                # Bound the packed buffer to 4 MiB and each list to 128 tensors.
                chunk = min(128, 1048576 // width)
                for start in range(0, len(indices), chunk):
                    members = indices[start : start + chunk]
                    packed = torch.stack([self[i] for i in members]).reshape(
                        len(members), width
                    )
                    norms = torch.empty(
                        len(members), dtype=torch.float32, device=packed.device
                    )
                    _row_norm[(len(members),)](
                        packed, norms, width, triton.next_power_of_2(width)
                    )
                    for i, norm in zip(members, norms.unbind()):
                        output[i] = norm
                    grouped += len(members)
        if delegated:
            others = native.call_boxed(
                keys, [self[i] for i in delegated], ord, dtype=dtype
            )
            for i, norm in zip(delegated, others):
                output[i] = norm
        if record:
            logger.debug("Batched L2 norms for %d of %d tensors", grouped, len(self))
        return output

    lib.impl(op, dispatch, "PrivateUse1", with_keyset=True)
