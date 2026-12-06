"""One PPU program computes both TF32 products in a short full attention row."""
import math
import torch
import triton
from flag_gems.runtime import torch_device_fn
from .bmm_fp32 import _allow_bmm_tf32
from .global_attention_kernel import attention


ENABLED = True


def try_global(q, k, v, mask, dropout, causal, scale):
    if not ENABLED or dropout != 0.0 or q.ndim != 4 or q.shape != (5, 16, 245, 48):
        return None
    if not q.is_cuda or q.dtype != torch.float32 or k.shape != q.shape or v.shape != q.shape:
        return None
    tensors = (q, k, v) if mask is None else (q, k, v, mask)
    if any(t.device != q.device or t.layout != torch.strided or t.is_neg()
           or t.is_nested or t.has_names() or (t.requires_grad and torch.is_grad_enabled()) for t in tensors):
        return None
    if k.dtype != q.dtype or v.dtype != q.dtype or (mask is not None and mask.dtype not in (torch.bool, q.dtype)):
        return None
    b, h, n, d = q.shape
    if not _allow_bmm_tf32(b * h, n, n) or not _allow_bmm_tf32(b * h, n, d):
        return None
    broadcast = None if mask is None else mask.expand(b, h, n, n)
    def indexable(t):
        return sum((s-1)*st for s, st in zip(t.shape, t.stride())) < 2**31
    if not all(indexable(t) for t in (q, k, v) + (() if broadcast is None else (broadcast,))):
        return None
    scaling = 1 / math.sqrt(d) if scale is None else scale
    factor = math.sqrt(abs(scaling))
    with torch_device_fn.device(q.device):
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        probs = torch.empty((b, h, n, n), dtype=q.dtype, device=q.device)
        attention[(triton.cdiv(n,32), b*h)](q,k,v,broadcast,out,probs,h,n,n,d,
            q.stride(),k.stride(),v.stride(),(0,0,0,0) if broadcast is None else broadcast.stride(),
            factor if scaling >= 0 else -factor,factor,broadcast is not None,
            broadcast is not None and broadcast.dtype == torch.bool,causal,
            32,triton.next_power_of_2(n),triton.next_power_of_2(d),num_warps=4,num_stages=1)
    return out, probs
