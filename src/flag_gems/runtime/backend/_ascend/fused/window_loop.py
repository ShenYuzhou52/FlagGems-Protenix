"""Static FP32 QK and PV around the shared-bias AscendC implementation."""

import ctypes
import subprocess
import weakref
from functools import lru_cache
from threading import Lock

import torch
import torch_npu

from ..native import native_path
from ..ops.source_bmm import make_compiler
from .triangle_ascendc import _kernel


@lru_cache(None)
def _submit(path, pipelined, wide):
    lib = ctypes.CDLL(str(path))
    fn = lib.submit_pipelined_windows if pipelined else lib.submit_windows
    if wide:
        fn = lib.submit_wide_windows
    fn.argtypes = [ctypes.c_void_p] * (11 if wide else 10) + [ctypes.c_uint32] * (
        6 if pipelined else 5
    )
    fn.restype = ctypes.c_int
    return fn


def _release_lane(lib, lane, device):
    with torch.npu.device(device):
        lib.destroy_lane(lane)


class _CrossWindow:
    """Serialize host submission only. All PV completions join the caller stream."""

    def __init__(self, device, submit, lane, lib):
        self.lock = Lock()
        self.lane = lane
        self.submit = submit
        # CANN owns remaining resources during process teardown.
        weakref.finalize(self, _release_lane, lib, lane, device).atexit = False

    def __call__(self, stream, pipe, kernels, *args):
        with self.lock:
            return self.submit(stream, pipe, kernels, *args[:8], self.lane, *args[8:])


def _cross_window(device):
    lib = ctypes.CDLL(str(native_path("window_loop.so")))
    lib.make_lane.restype = ctypes.c_void_p
    lib.destroy_lane.argtypes = [ctypes.c_void_p]
    lib.destroy_lane.restype = None
    submit = lib.submit_cv_windows
    submit.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_uint32] * 6
    submit.restype = ctypes.c_int
    lane = lib.make_lane()
    return _CrossWindow(device, submit, lane, lib) if lane else None


def window_plan(
    router,
    device,
    batch,
    heads,
    rows,
    channels,
    block,
    *,
    valid_rows=None,
    wide=False,
    overlap=False,
):
    pipelined = valid_rows is not None
    if wide and (not pipelined or rows % 128 != 64):
        return None
    if pipelined and (
        not 0 < valid_rows <= rows
        or rows % 64
        or not 192 <= rows <= 1536
        or (heads, channels) != (8, 32)
        or not 1 <= block <= batch
        or block * heads * rows * rows * 4 > (112 << 20)
    ):
        return None
    if overlap:
        # Two slots, each containing QK and (only for a wide QK) probabilities.
        width = 2 * rows + 64 if wide else rows
        if not pipelined or block * heads * rows * width * 4 > (80 << 20):
            return None
    try:
        submit = _submit(native_path("window_loop.so"), pipelined, wide)
        if pipelined:
            from ..ops.locality_vector import _load

            _, func = _load(
                native_path("triangle_pipe_wide.o" if wide else "triangle_pipe.o"),
                device,
                b"gems_triangle_pipe_wide_0" if wide else b"gems_triangle_pipe_0",
            )
    except (AttributeError, FileNotFoundError):
        return None
    if device not in router.compilers:
        router.compilers[device] = make_compiler()
    compile_kernel = router.compilers[device]
    pitch = (rows + 7) // 8 * 8
    key_rows = pitch + 64 if wide else pitch
    args = []
    for count in (block, batch % block):
        groups = heads * count
        if not groups:
            break
        for spec in (
            (groups, rows, channels, key_rows, False, True),
            (groups, rows, pitch, channels, False, False),
        ):
            try:
                _, handle, entry = compile_kernel(spec)
            except subprocess.CalledProcessError:
                return None
            args.extend((handle, entry["blocks"], entry["arg_bytes"]))
    if overlap:
        try:
            submit = _cross_window(device)
        except (AttributeError, FileNotFoundError):
            return None
        if submit is None:
            return None
    kernels = (ctypes.c_size_t * len(args))(*args)

    def run(packed, mask, bias):
        q, k, v = packed
        if (
            q.shape != (batch, heads, rows, channels)
            or k.shape != (batch, heads, key_rows, channels)
            or v.shape != (batch, heads, pitch, channels)
            or mask.shape != (batch, 1, 1, rows)
            or bias.shape != (1, heads, rows, rows)
            or torch.is_grad_enabled()
        ):
            return None
        mask, bias = mask.contiguous(), bias.contiguous()
        tensors = (q, k, v, mask, bias)
        if any(
            t.dtype != torch.float32
            or t.device != device
            or t.is_neg()
            or not t.is_contiguous()
            or torch_npu.get_npu_format(t) not in (0, 2)
            for t in tensors
        ) or any(t.data_ptr() % 512 for t in packed):
            return None
        capacity = 2 * block if overlap else block
        scores = q.new_empty((capacity, heads, rows, key_rows))
        prob = (q.new_empty((capacity, heads, rows, pitch)),) if wide else ()
        out = torch.empty_like(q)
        stream = torch.npu.current_stream(device)
        rc = submit(
            stream.npu_stream,
            func if pipelined else _kernel(),
            kernels,
            *(t.data_ptr() for t in (*tensors, scores, out, *prob)),
            *((None,) if overlap and not wide else ()),
            batch,
            block,
            heads,
            rows,
            channels,
            *((valid_rows,) if pipelined else ()),
        )
        if rc:
            raise RuntimeError(f"Ascend window submission failed with status {rc}")
        return out

    run.key_rows = key_rows
    return run
