"""Ascend pair masks for the single-structure Protenix relative position encoder."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _pair_masks(
    chain,
    residue,
    entity,
    out,
    n: tl.constexpr,
    sc: tl.constexpr,
    sr: tl.constexpr,
    se: tl.constexpr,
    block: tl.constexpr,
):
    pos = tl.program_id(0) * block + tl.arange(0, block)
    valid = pos < n * n
    # Clamp the final partial tile so every source load is in bounds.
    row = tl.minimum(pos // n, n - 1)
    col = pos % n
    chain_eq = tl.load(chain + row * sc) == tl.load(chain + col * sc)
    residue_eq = tl.load(residue + row * sr) == tl.load(residue + col * sr)
    entity_eq = tl.load(entity + row * se) == tl.load(entity + col * se)
    tl.store(out + pos, chain_eq.to(tl.int64), mask=valid)
    tl.store(out + n * n + pos, residue_eq.to(tl.int64), mask=valid)
    tl.store(out + 2 * n * n + pos, entity_eq.to(tl.int64), mask=valid)


def protenix_pair_masks(chain, residue, entity):
    ids = (chain, residue, entity)
    if chain.device.type != "npu" or any(
        x.ndim != 1
        or x.shape != chain.shape
        or x.device != chain.device
        or x.dtype not in (torch.int32, torch.int64)
        for x in ids
    ):
        raise ValueError("expected three equally sized Ascend integer ID vectors")
    n = chain.numel()
    if 3 * n * n >= 2**31:
        raise ValueError("pair masks exceed 32-bit indexing")
    out = torch.empty((3, n, n), device=chain.device, dtype=torch.int64)
    if n:
        with torch.npu.device(chain.device):
            _pair_masks[(triton.cdiv(n * n, 256),)](
                *ids, out, n, *(x.stride(0) for x in ids), 256
            )
        logger.debug("GEMS PROTENIX_PAIR_MASKS")
    return out.unbind(0)
