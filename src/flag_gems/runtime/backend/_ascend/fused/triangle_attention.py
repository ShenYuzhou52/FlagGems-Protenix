"""Map two broadcast triangle biases to the 910C fused FP32 normalization."""

import logging
import os
import weakref

import torch
import torch_npu


def _window_block(batch, heads, width, channels):
    # Bound the short-lived QK / probability buffer. Below eight windows
    # the extra matmul launches tend to dominate any locality benefit.
    pitch = (width + 7) // 8 * 8
    per_window = heads * width * pitch * 4
    if heads != 8 or channels != 32 or width < 320 or batch < 64:
        return 0
    block = min(22, (122 << 20) // per_window)
    # For medium windows near the upper end of the 22-window bucket,
    # a smaller tile reduced traffic in the 910C QK / softmax / PV sweep.
    if block == 22 and block * per_window > (96 << 20):
        block = 10
    if block < 8 or 0 < batch % block < 5:
        return 0
    return block


def _native_product(a, b, out):
    torch.matmul(a, b, out=out)


def _window_attention(packed, mask, bias, block, normalize, bmm=None):
    """Consume each window tile before overwriting its score buffer."""
    q, k, v = packed
    batch, heads, width, _ = q.shape
    mask = mask.contiguous()
    bias = bias.contiguous()
    out = torch.empty_like(q)
    workspace = q.new_empty((block, heads, width, k.shape[2]))
    kt = k.transpose(-1, -2)
    main = bmm.plan(packed, block) if bmm else None
    tail = bmm.plan(packed, batch % block) if bmm and batch % block else None
    for start in range(0, batch, block):
        part = slice(start, start + block)
        scores = workspace[: min(block, batch - start)]
        plan = main if start + block <= batch else tail
        if plan:
            plan.qk(q[part], kt[part], scores)
        else:
            torch.matmul(q[part], kt[part], out=scores)
        prob = normalize(scores, mask[part], bias, reuse_scores=True)
        if prob is None:
            return None
        if plan:
            plan.pv(prob, v[part], out[part])
        else:
            torch.matmul(prob, v[part], out=out[part])
    return out


def install(owner, record, use_ascendc, pack_inputs=False, *, auto_bmm=False):
    from protenix.model.triangular.layers import _triangle_reference

    if not hasattr(torch.ops.protenix_triangle, "attention"):
        raise RuntimeError(
            "Set PROTENIX_TRIANGLE_TWO_BIAS=1 before importing the model"
        )
    supported_device = (
        torch.npu.get_device_name(torch.npu.current_device()) == "Ascend910_9382"
    )
    bmm = None
    if use_ascendc and supported_device:
        from .triangle_ascendc import _kernel, normalize

        _kernel()
        if pack_inputs:
            from .pack_qkv import try_pack

            mode = os.getenv("FLAG_GEMS_ASCEND_TRIANGLE_BMM")
            if mode == "auto" or (mode is None and auto_bmm):
                from ..ops.triangle_bmm import TriangleBmm
                from .triangle_direct import try_direct
                from .triangle_square import try_square

                bmm = TriangleBmm(_native_product)
    lib = torch.library.Library("protenix_triangle", "IMPL", "PrivateUse1")
    log = logging.getLogger("flag_gems.ascend_triangle_attention")
    first_call = True

    def attention(query, key, value, mask, bias):
        nonlocal first_call
        if (
            not supported_device
            or torch.is_grad_enabled()
            or query.ndim != 4
            or query.shape[1] <= 0
            or not 0 < query.shape[2] <= 2040
            or key.shape != query.shape
            or value.shape != query.shape
            or mask.shape != (query.shape[0], 1, 1, query.shape[2])
            or bias.shape != (1, query.shape[1], query.shape[2], query.shape[2])
            or not 0 < query.shape[0]
            or any(
                t.dtype != torch.float32 or t.device != query.device
                for t in (query, key, value, mask, bias)
            )
        ):
            return _triangle_reference(query, key, value, mask, bias)
        plan = None
        if use_ascendc:
            if bmm is not None:
                result = try_square(bmm, normalize, query, key, value, mask, bias)
                if result is None:
                    result = try_direct(bmm, normalize, query, key, value, mask, bias)
                if result is not None:
                    return result
            padding = (-query.shape[2]) % 8
            packed = (
                try_pack(query, key, value, allow_48=bmm is not None)
                if pack_inputs
                else None
            )
            block = _window_block(*query.shape) if packed is not None else 0
            if block:
                result = _window_attention(packed, mask, bias, block, normalize, bmm)
                if result is not None:
                    if record:
                        log.debug("910C tiled triangle attention %s", block)
                    return result
            if packed is None:
                q = query
                k = torch.nn.functional.pad(key, (0, 0, 0, padding))
            else:
                q, k, padded_value = packed
            plan = bmm.plan(packed, q.shape[0]) if bmm and packed is not None else None
            if plan:
                scores = q.new_empty((*q.shape[:-1], k.shape[-2]))
                plan.qk(q, k.transpose(-1, -2), scores)
            else:
                scores = torch.matmul(q, k.transpose(-1, -2))
            prob = normalize(scores, mask, bias, reuse_scores=True)
            if prob is None:
                return _triangle_reference(query, key, value, mask, bias)
            value = (
                padded_value
                if packed is not None
                else torch.nn.functional.pad(value, (0, 0, 0, padding))
            )
        else:
            scores = torch.matmul(query, key.transpose(-1, -2))
            # ACLNN treats each triangle index as a window and broadcasts its mask across heads.
            key_mask = mask.expand(-1, 1, query.shape[2], -1).contiguous().unsqueeze(0)
            prob = torch_npu.npu_masked_softmax_with_rel_pos_bias(
                scores.unsqueeze(0), key_mask, bias.contiguous().unsqueeze(0), 1.0, 0
            ).squeeze(0)
        if first_call:
            log.info(
                "910C fused triangle normalization reached %s", tuple(scores.shape)
            )
            first_call = False
        if record:
            log.debug("910C fused triangle normalization %s", tuple(scores.shape))
        if plan:
            out = torch.empty_like(q)
            plan.pv(prob, value, out)
            return out
        return torch.matmul(prob, value)

    lib.impl("attention", attention)
    weakref.finalize(owner, lib._destroy)
