"""Single-tile FP32 triangle products on interleaved [B, M, H, D] storage."""

import logging
import statistics
import time

import torch
import torch_npu
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError

from ..ops.bmm import _blockified
from .pack_qkv import try_pack

_log = logging.getLogger(__name__)


@triton.jit
def _triangle_direct_qk(
    Q,
    K,
    S,
    H: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    LANES: tl.constexpr,
):
    g = tl.program_id(0)
    base = (g // H * M * H + g % H) * D
    row = tl.arange(0, ROWS)
    col = tl.arange(0, LANES)
    index = base + row[:, None] * H * D + col[None, :]
    valid = (row[:, None] < M) & (col[None, :] < D)
    q = tl.load(Q + index, valid, 0.0)
    k = tl.load(K + index, valid, 0.0)
    scores = tl.dot(q, tl.trans(k), allow_tf32=False)
    tl.store(
        S + g * M * P + row[:, None] * P + row[None, :],
        scores,
        (row[:, None] < M) & (row[None, :] < P),
    )


@triton.jit
def _triangle_direct_pv(
    S,
    V,
    Y,
    H: tl.constexpr,
    M: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    LANES: tl.constexpr,
):
    g = tl.program_id(0)
    base = (g // H * M * H + g % H) * D
    row = tl.arange(0, ROWS)
    col = tl.arange(0, LANES)
    valid = (row[:, None] < M) & (col[None, :] < D)
    scores = tl.load(
        S + g * M * P + row[:, None] * P + row[None, :],
        (row[:, None] < M) & (row[None, :] < P),
        0.0,
    )
    value = tl.load(V + base + row[:, None] * H * D + col[None, :], valid, 0.0)
    result = tl.dot(scores, value, allow_tf32=False)
    tl.store(Y + g * M * D + row[:, None] * D + col[None, :], result, valid)


def _select(router, normalize, device, batch, heads, m, d):
    pitch = triton.cdiv(m, 8) * 8
    rng = torch.Generator(device=device).manual_seed(29)
    options = {"device": device, "dtype": torch.float32, "generator": rng}
    inputs = tuple(
        torch.ops.aten.randn.generator((batch, m, heads, d), **options).transpose(1, 2)
        for _ in range(3)
    )
    mask = torch.ops.aten.randn.generator((batch, 1, 1, m), **options)
    bias = torch.ops.aten.randn.generator((1, heads, m, m), **options)
    q, k, v = inputs
    scores = q.new_empty((batch, heads, m, pitch))
    out = q.new_empty(q.shape)
    grid = (batch * heads, 1, 1)
    args = heads, m, pitch, d, triton.next_power_of_2(pitch), triton.next_power_of_2(d)
    with _blockified():
        qk = _triangle_direct_qk[grid](
            q, k, scores, *args, enable_auto_blockify=True, enable_fp_fusion=False
        )[grid]
        pv = _triangle_direct_pv[grid](
            scores, v, out, *args, enable_auto_blockify=True, enable_fp_fusion=False
        )[grid]

    def direct(q, k, v, mask, bias):
        scores = q.new_empty((batch, heads, m, pitch))
        qk(q, k, scores, *args)
        prob = normalize(scores, mask, bias, reuse_scores=True)
        if prob is None:
            return None
        out = q.new_empty(q.shape)
        pv(prob, v, out, *args)
        return out

    packed = try_pack(*inputs, allow_48=True)
    if packed is None:
        return None
    plan = router.plan(packed, batch)
    if plan is None:
        return None

    def baseline(q, k, v, mask, bias):
        q, k, v = try_pack(q, k, v, allow_48=True)
        scores = q.new_empty((batch, heads, m, pitch))
        plan.qk(q, k.transpose(-1, -2), scores)
        prob = normalize(scores, mask, bias, reuse_scores=True)
        out = q.new_empty(q.shape)
        plan.pv(prob, v, out)
        return out

    operands = (*inputs, mask, bias)
    expected = baseline(*operands)
    actual = direct(*operands)
    if actual is None or not torch.equal(expected, actual):
        _log.info("Direct triangle failed exact comparison")
        return None
    times = [[], []]
    stream = torch.npu.current_stream(device)
    for i in range(6):
        for j in [i % 2, 1 - i % 2]:
            fn = (baseline, direct)[j]
            stream.synchronize()
            start = time.perf_counter()
            for _ in range(16):
                fn(*operands)
            stream.synchronize()
            times[j].append((time.perf_counter() - start) * 1e6 / 16)
    old, new = map(statistics.median, times)
    take = new < 0.98 * old and sum(y < x for x, y in zip(*times)) >= 5
    _log.info(
        "Triangle layout %s packed_us=%.3f direct_us=%.3f direct=%s",
        tuple(q.shape),
        old,
        new,
        take,
    )
    return direct if take else None


def try_direct(router, normalize, q, k, v, mask, bias):
    batch, heads, m, d = q.shape
    if (
        not 16 <= m <= 128
        or d not in (32, 48)
        or batch * heads * m * max(d, 128) > 48 * 1024 * 1024
        or any(
            t.stride() != (m * heads * d, d, heads * d, 1)
            or t.is_neg()
            or t.data_ptr() % 32
            or torch_npu.get_npu_format(t) not in (0, 2)
            for t in (q, k, v)
        )
    ):
        return None
    key = q.device, batch, heads, m, d
    with torch.npu.device(q.device):
        if key not in router.direct:
            with router.lock:
                if key not in router.direct:
                    try:
                        router.direct[key] = _select(router, normalize, *key)
                    except CompilationError:
                        _log.warning(
                            "Direct triangle compilation failed", exc_info=True
                        )
                        router.direct[key] = None
        run = router.direct[key]
        return run(q, k, v, mask, bias) if run else None
