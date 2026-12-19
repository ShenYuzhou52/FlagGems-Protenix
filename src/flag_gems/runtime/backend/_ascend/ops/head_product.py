"""Direct FP32 narrow batched products for interleaved and dense head layouts."""

import triton
import triton.language as tl

from .bmm import _blockified


@triton.jit
def _head_product(
    A,
    B,
    C,
    H: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    AB: tl.constexpr,
    AH: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BB: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    TM: tl.constexpr,
    TK: tl.constexpr,
    TN: tl.constexpr,
):
    p = tl.program_id(0)
    cols = tl.cdiv(N, TN)
    tiles = tl.cdiv(M, TM) * cols
    group = p // tiles
    batch = group // H
    head = group % H
    i = (p % tiles // cols) * TM + tl.arange(0, TM)
    j = (p % cols) * TN + tl.arange(0, TN)
    acc = tl.full((TM, TN), 0.0, tl.float32)
    for start in range(0, K, TK):
        k = start + tl.arange(0, TK)
        x = tl.load(
            A + batch * AB + head * AH + i[:, None] * AM + k[None, :] * AK,
            (i[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        y = tl.load(
            B + batch * BB + head * BH + k[:, None] * BK + j[None, :] * BN,
            (k[:, None] < K) & (j[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(x, y, acc, allow_tf32=False)
    tl.store(
        C + group * M * N + i[:, None] * N + j[None, :],
        acc,
        (i[:, None] < M) & (j[None, :] < N),
    )


def product(a, b, out):
    batch, heads, m, k = a.shape
    n = b.shape[-1]
    tm = min(128, triton.next_power_of_2(m))
    tn = min(128, triton.next_power_of_2(n))
    tk = min(128, triton.next_power_of_2(k))
    if min(tm, tn, tk) > 64:
        tm = tn = tk = 64
    grid = batch * heads * triton.cdiv(m, tm) * triton.cdiv(n, tn), 1, 1
    args = (heads, m, k, n, *a.stride(), *b.stride(), tm, tk, tn)
    with _blockified():
        kernel = _head_product[grid](
            a, b, out, *args, enable_auto_blockify=True, enable_fp_fusion=False
        )
    return kernel, grid[0]
