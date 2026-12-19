"""Strict FP32 QK/PV for packed windows, with a per-device measured plan."""

import logging
import statistics
import subprocess
import time
from collections.abc import Callable
from threading import RLock
from typing import NamedTuple

import torch
import torch_npu
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError

from .bmm import _blockified
from .source_bmm import make_compiler


@triton.jit
def _triangle_bmm_fp32(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SBK: tl.constexpr,
    SBN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.cdiv(N, BN)
    tiles = tl.cdiv(M, BM) * cols
    head = pid // tiles
    i = (pid % tiles // cols) * BM + tl.arange(0, BM)
    j = (pid % cols) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        a = tl.load(
            A + head * M * K + i[:, None] * K + k[None, :],
            (i[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        b = tl.load(
            B + head * K * N + k[:, None] * SBK + j[None, :] * SBN,
            (k[:, None] < K) & (j[None, :] < N),
            0.0,
        )
        acc = tl.dot(a, b, acc, allow_tf32=False)
    tl.store(
        C + head * M * N + i[:, None] * N + j[None, :],
        acc,
        (i[:, None] < M) & (j[None, :] < N),
    )


_log = logging.getLogger(__name__)


class ProductPlan(NamedTuple):
    qk: Callable
    pv: Callable


def _static(compile_kernel, spec):
    _, function, entry = compile_kernel(spec)
    args = function, entry["blocks"], entry["arg_bytes"], entry["symbol"]
    enqueue = torch.ops.protenix_src_bmm.enqueue

    def run(a, b, out):
        enqueue(a.flatten(0, 1), b.flatten(0, 1), out.flatten(0, 1), *args)

    return run


def _triton(a, b, out, spec, bm):
    groups, m, k, n, _, transposed = spec
    bn, bk = (
        (128, triton.next_power_of_2(k))
        if transposed
        else (triton.next_power_of_2(n), 128 if bm == 128 else 256)
    )
    grid = (groups * triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1)
    args = m, n, k, b.stride(-2), b.stride(-1), bm, bn, bk
    with _blockified():
        kernel = _triangle_bmm_fp32[grid](
            a, b, out, *args, enable_auto_blockify=True, enable_fp_fusion=False
        )
        launch = kernel[grid]

    def run(a, b, out):
        launch(a, b, out, *args)

    return run


def _choose(compiler, native, a, b, out, transposed):
    """Benchmark the full call, including reshaping and queue submission."""

    groups = a.shape[0] * a.shape[1]
    spec = (groups, a.shape[2], a.shape[3], b.shape[3], False, transposed)
    ref = torch.empty_like(out)
    native(a, b, ref)
    choices = {"native": native}
    try:
        choices["source"] = _static(compiler, spec)
    except subprocess.CalledProcessError:
        _log.warning("Source compiler declined %s", spec)
    for tile in (128, 64):
        try:
            choices["triton" + str(tile)] = _triton(a, b, out, spec, tile)
        except CompilationError:
            _log.warning("Triton declined %s with tile %d", spec, tile, exc_info=True)
    for name, run in list(choices.items()):
        # Do not let an incomplete write inherit the previous candidate's values.
        out.fill_(float("nan"))
        run(a, b, out)
        if name != "native" and not torch.equal(ref, out):
            _log.warning("Rejecting numerical mismatch %s %s", spec, name)
            del choices[name]
    stream = torch.npu.current_stream(a.device)
    times = {name: [] for name in choices}
    repeats = max(4, min(50, 100000000 // max(a.numel(), b.numel(), out.numel())))
    for i in range(6):
        order = list(choices)
        if i % 2:
            order.reverse()
        for name in order:
            run = choices[name]
            run(a, b, out)
            stream.synchronize()
            start = time.perf_counter()
            for _ in range(repeats):
                run(a, b, out)
            stream.synchronize()
            times[name].append((time.perf_counter() - start) * 1e6 / repeats)
    medians = {
        name: round(statistics.median(values), 3) for name, values in times.items()
    }
    winner = "native"
    for name, values in times.items():
        if (
            medians[name] < min(medians[winner], 0.98 * medians["native"])
            and sum(x < y for x, y in zip(values, times["native"])) >= 5
        ):
            winner = name
    _log.info(
        "Triangle BMM %s %s chose %s us=%s",
        "QK" if transposed else "PV",
        spec,
        winner,
        medians,
    )
    return choices[winner]


class TriangleBmm:
    """Tune on private FP32 buffers once per packed layout and device.

    Plans retain code only. The caller supplies fresh non-aliasing outputs.
    The compiler and compiled launchers are scoped to this registration.
    """

    def __init__(self, native):
        self.native = native
        self.compilers = {}
        self.plans = {}
        self.direct = {}
        self.square = {}
        self.lock = RLock()

    def plan(self, packed, count):
        q, k, v = packed
        batch, heads, m, d = q.shape
        pitch = k.shape[2]
        # Limit tuning scratch, and stay within signed 32-bit kernel offsets.
        if (
            torch.is_grad_enabled()
            or q.device.type != "npu"
            or not 0 < count <= batch
            or d not in (32, 48)
            or min(heads, m, pitch) <= 0
            or max(m, pitch) > 2048
            or k.shape != (batch, heads, pitch, d)
            or v.shape != k.shape
            or count * heads * max(m * pitch, m * d, pitch * d) > 48 * 1024 * 1024
            or not all(
                t.device == q.device
                and t.dtype == torch.float32
                and t.layout == torch.strided
                and t.is_contiguous()
                and not t.is_neg()
                and t.data_ptr() % 512 == 0
                and torch_npu.get_npu_format(t) in (0, 2)
                for t in packed
            )
        ):
            return None
        key = (q.device, count, heads, m, d, pitch)
        if key not in self.plans:
            with self.lock, torch.npu.device(q.device):
                if key not in self.plans:
                    self.plans[key] = self._tune(*key)
        return self.plans[key]

    def _tune(self, device, count, heads, m, d, pitch):
        if device not in self.compilers:
            self.compilers[device] = make_compiler()
        compiler = self.compilers[device]
        # Private generator leaves the application's sampling stream untouched.
        rng = torch.Generator(device=device).manual_seed(17)
        options = {"device": device, "dtype": torch.float32, "generator": rng}
        q = torch.ops.aten.randn.generator((count, heads, m, d), **options)
        k = torch.ops.aten.randn.generator((count, heads, pitch, d), **options)
        v = torch.ops.aten.randn.generator((count, heads, pitch, d), **options)
        scores = q.new_empty((count, heads, m, pitch))
        out = torch.empty_like(q)
        qk = _choose(compiler, self.native, q, k.transpose(-1, -2), scores, True)
        # Always provide the same PV operands, even after a rejected QK trial.
        self.native(q, k.transpose(-1, -2), scores)
        pv = _choose(compiler, self.native, scores, v, out, False)
        return ProductPlan(qk, pv)
