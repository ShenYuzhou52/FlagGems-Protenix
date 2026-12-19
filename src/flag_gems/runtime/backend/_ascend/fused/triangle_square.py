"""Choose an aligned square tile only after a strict end-to-end FP32 check."""

import logging
import os
import statistics
import time

import torch
import torch_npu
from triton.compiler.errors import CompilationError

from .pack_qkv import try_pack
from .triangle_attention import _window_attention, _window_block

_log = logging.getLogger(__name__)


def square_tile(batch, heads, rows, channels):
    # Only consider multi-window FP32 layouts. Keep the alignment overhead
    # at most 25% per axis (20% for large tiles) and limit temporary scores to 112 MiB.
    if heads != 8 or channels != 32 or batch < 64 or not 192 <= rows <= 1536:
        return None
    pitch = (rows + 127) // 128 * 128
    if rows < 512 and 4 * (pitch - rows) > rows:
        pitch = (rows + 63) // 64 * 64
    if (4 if rows < 512 else 5) * (pitch - rows) > rows:
        return None
    block = min(batch, (112 << 20) // (heads * pitch * pitch * 4))
    if block < 2 or batch * heads * pitch * channels * 4 > (640 << 20):
        return None
    # Never allocate an unbounded full reference for the calibration.
    if not _window_block(batch, heads, rows, channels):
        reference_bytes = batch * heads * rows * pitch * 4
        if reference_bytes > (4 << 30):
            return None
        # Queue mode 2 can hold several large workspaces concurrently.
        # Fall back before calibration, even if the first iteration fits.
        if reference_bytes >= (1 << 30) and os.getenv("TASK_QUEUE_ENABLE") == "2":
            return None
    return pitch, block


def _aligned(normalize, args, pitch, block, plan=None):
    q, k, v, mask, bias = args
    rows = q.size(2)
    packed = try_pack(
        q, k, v, square_pitch=pitch, key_rows=getattr(plan, "key_rows", None)
    )
    if packed is None:
        return None
    if pitch != rows:
        # Extra keys must have zero probability even when real logits are
        # negative. Padded queries are independent and discarded after PV.
        keys = mask.new_full((q.size(0), 1, 1, pitch), float("-inf"))
        keys[..., :rows].copy_(mask)
        offsets = bias.new_zeros((1, q.size(1), pitch, pitch))
        offsets[..., :rows, :rows].copy_(bias)
        mask, bias = keys, offsets
    result = (
        plan(packed, mask, bias)
        if plan
        else _window_attention(packed, mask, bias, block, normalize)
    )
    if result is not None:
        return result[:, :, :rows, :].contiguous()
    return None


def _cache_block(batch, heads, pitch, wide):
    # One working set includes both scores and probabilities for rectangular QK.
    # Round down to whole waves on 24 Cube cores with 8 heads per window.
    width = 2 * pitch + 64 if wide else pitch
    capacity = (80 << 20) // (4 * heads * pitch * width)
    block = min(batch // 4, capacity) // 3 * 3
    return block if block >= 3 else 0


def _select(router, normalize, device, shape, tile):
    batch, heads, rows, channels = shape
    rng = torch.Generator(device=device).manual_seed(71)
    opts = dict(device=device, dtype=torch.float32, generator=rng)
    args = (
        *(
            torch.ops.aten.randn.generator(
                (batch, rows, heads, channels), **opts
            ).transpose(1, 2)
            for _ in range(3)
        ),
        torch.ops.aten.randn.generator((batch, 1, 1, rows), **opts),
        torch.ops.aten.randn.generator((1, rows, rows, heads), **opts).permute(
            0, 3, 1, 2
        ),
    )
    old_block = _window_block(*shape) or batch

    def previous():
        packed = try_pack(*args[:3])
        return _window_attention(packed, *args[3:], old_block, normalize, router)

    from .window_loop import window_plan

    pitch, block = tile
    plan = window_plan(router, device, batch, heads, pitch, channels, block)

    fast = window_plan(
        router, device, batch, heads, pitch, channels, block, valid_rows=rows
    )

    wide = None
    # Some Cube kernels have a slow partial tile on the output N axis.
    # Expand just K. Keep the padded query, probability and V shapes unchanged.
    # QK and probability storage are disjoint. Keep the combined working
    # set near the original one-buffer budget instead of doubling it.
    wide_block = block // 2
    if pitch % 128 == 64 and fast is not None and wide_block > 0:
        wide = window_plan(
            router,
            device,
            batch,
            heads,
            pitch,
            channels,
            wide_block,
            valid_rows=rows,
            wide=True,
        )

    cross = None
    cache_block = _cache_block(batch, heads, pitch, wide is not None)
    if fast and cache_block and os.getenv("FLAG_GEMS_ASCEND_CV", "1") == "1":
        cross = window_plan(
            router,
            device,
            batch,
            heads,
            pitch,
            channels,
            cache_block,
            valid_rows=rows,
            wide=wide is not None,
            overlap=True,
        )

    def cross_window():
        return _aligned(normalize, args, pitch, cache_block, cross)

    def rectangular():
        return _aligned(normalize, args, pitch, wide_block, wide)

    def pipeline():
        return _aligned(normalize, args, *tile, fast)

    def candidate():
        return _aligned(normalize, args, *tile)

    def queued():
        return _aligned(normalize, args, *tile, plan)

    expected = previous()
    candidates = [previous]
    trials = [queued, candidate] if plan else [candidate]
    if fast:
        trials.append(pipeline)
    if wide:
        trials.append(rectangular)
    if cross:
        trials.append(cross_window)
    for fn in trials:
        actual = fn()
        if (
            actual is not None
            and expected is not None
            and torch.equal(expected, actual)
        ):
            candidates.append(fn)
        del actual
    del expected
    if len(candidates) == 1:
        _log.info("No numerically exact square candidate for %s", shape)
        return False
    times = [[] for _ in candidates]
    stream = torch.npu.current_stream(device)
    for i in range(6):
        order = list(range(len(candidates)))
        if i % 2:
            order.reverse()
        for j in order:
            stream.synchronize()
            start = time.perf_counter()
            candidates[j]()
            stream.synchronize()
            times[j].append((time.perf_counter() - start) * 1e3)
    medians = list(map(statistics.median, times))
    # First make the unchanged single-stream decision, independently of CV.
    serial = [i for i, fn in enumerate(candidates) if fn is not cross_window]
    winner = min(serial, key=medians.__getitem__)
    if (
        medians[winner] >= medians[0] * 0.97
        or sum(y < x for x, y in zip(times[0], times[winner])) < 5
    ):
        winner = 0
    if candidates[winner] in (pipeline, rectangular):
        # A candidate must improve the best validated fallback as well.
        runner_up = min((j for j in serial if j != winner), key=medians.__getitem__)
        if (
            medians[winner] >= medians[runner_up] * 0.98
            or sum(y < x for x, y in zip(times[runner_up], times[winner])) < 5
        ):
            winner = runner_up
            if (
                medians[winner] >= medians[0] * 0.97
                or sum(y < x for x, y in zip(times[0], times[winner])) < 5
            ):
                winner = 0
    if cross_window in candidates:
        idx = candidates.index(cross_window)
        best = min(serial, key=medians.__getitem__)
        if (
            medians[idx] < 0.97 * medians[best]
            and sum(y < x for x, y in zip(times[best], times[idx])) >= 5
        ):
            winner = idx
    _log.info(
        "Square tile %s %s ms=%s selected=%s",
        shape,
        tile,
        {f.__name__: round(t, 3) for f, t in zip(candidates, medians)},
        candidates[winner].__name__,
    )
    if candidates[winner] is cross_window:
        return cross
    if candidates[winner] is rectangular:
        return wide
    if candidates[winner] is pipeline:
        return fast
    if candidates[winner] is queued:
        return plan
    return candidates[winner] is candidate


def try_square(router, normalize, q, k, v, mask, bias):
    tile = square_tile(*q.shape)
    if tile is None:
        return None
    batch, heads, rows, channels = q.shape
    strides = (rows * heads * channels, channels, heads * channels, 1)
    if any(
        t.stride() != strides
        or t.is_neg()
        or t.data_ptr() % 32
        or torch_npu.get_npu_format(t) not in (0, 2)
        for t in (q, k, v)
    ):
        return None
    key = (q.device, tuple(q.shape))
    with torch.npu.device(q.device):
        if key not in router.square:
            with router.lock:
                if key not in router.square:
                    try:
                        router.square[key] = _select(router, normalize, *key, tile)
                    except (CompilationError, torch.OutOfMemoryError):
                        _log.warning("Skipping square calibration for %s", key)
                        router.square[key] = False
                    # A whole-layout reference can reserve several GiB that
                    # will never be used again on the tiled path. Return idle
                    # blocks to CANN once, before later workspace allocations.
                    if not _window_block(
                        *q.shape
                    ) and batch * heads * rows**2 * 4 >= (1 << 30):
                        torch.npu.empty_cache()
        if router.square[key]:
            plan = router.square[key]
            return _aligned(
                normalize,
                (q, k, v, mask, bias),
                *tile,
                plan if callable(plan) else None,
            )
    return None
