"""Validate aligned triangle tiles on a non-default Ascend stream."""

import logging
import os
import statistics
import time
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def check_tile(batch, rows):
    from flag_gems.runtime.backend._ascend.fused.pack_qkv import try_pack
    from flag_gems.runtime.backend._ascend.fused.triangle_ascendc import normalize
    from flag_gems.runtime.backend._ascend.fused.triangle_attention import (
        _native_product,
        _window_attention,
        _window_block,
    )
    from flag_gems.runtime.backend._ascend.fused.triangle_square import (
        _aligned,
        square_tile,
        try_square,
    )
    from flag_gems.runtime.backend._ascend.ops.triangle_bmm import TriangleBmm

    tile = square_tile(batch, 8, rows, 32)
    assert tile is not None
    pitch, block = tile
    assert pitch % 64 == 0 and rows <= pitch <= rows * 1.25
    assert 2 <= block and block * pitch * pitch * 8 * 4 <= (112 << 20)
    inputs = tuple(
        torch.randn(batch, rows, 8, 32, device="npu").transpose(1, 2) for _ in range(3)
    )
    mask = torch.zeros(batch, 1, 1, rows, device="npu")
    mask[..., ::7] = -1e9
    bias = torch.randn(1, rows, rows, 8, device="npu").permute(0, 3, 1, 2)
    args = (*inputs, mask, bias)
    packed = try_pack(*inputs, square_pitch=pitch)
    for raw, result in zip(inputs, packed):
        assert result.is_contiguous() and torch.equal(raw, result[:, :, :rows])
        if rows < pitch:
            assert not torch.count_nonzero(result[:, :, rows:]).item()
    del packed
    router = TriangleBmm(_native_product)
    state = torch.npu.get_rng_state()
    selected = try_square(router, normalize, *args)
    assert torch.equal(state, torch.npu.get_rng_state())
    assert len(router.square) == 1
    assert try_square(router, normalize, inputs[0].contiguous(), *args[1:]) is None
    old = _window_block(*inputs[0].shape) or batch

    def previous():
        return _window_attention(try_pack(*inputs), mask, bias, old, normalize, router)

    def candidate():
        return _aligned(normalize, args, *tile)

    expected = previous()
    actual = candidate()
    assert expected.shape == actual.shape and actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    if selected is not None:
        assert torch.equal(selected, expected)
        assert torch.equal(try_square(router, normalize, *args), expected)
    ms = [[], []]
    stream = torch.npu.current_stream()
    for i in range(6):
        for j in (i % 2, 1 - i % 2):
            stream.synchronize()
            start = time.perf_counter()
            (previous, candidate)[j]()
            stream.synchronize()
            ms[j].append((time.perf_counter() - start) * 1000)
    print(
        "square",
        batch,
        rows,
        tile,
        "old/new ms",
        list(map(statistics.median, ms)),
        "max_error",
        (expected - actual).abs().max().item(),
        "selected",
        selected is not None,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    driver.set_active(NPUDriver())
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(111)
    from flag_gems.runtime.backend._ascend.fused.triangle_square import square_tile

    # This exercises the host decision only. Set the actual queue mode
    # before torch_npu initializes, not inside the operator.
    with patch.dict(os.environ, {"TASK_QUEUE_ENABLE": "2"}):
        assert square_tile(64, 8, 1197, 32) is None
        assert square_tile(80, 8, 600, 32) is not None
    for shape in [
        (63, 8, 640, 32),
        (64, 2, 640, 32),
        (64, 8, 640, 48),
        (64, 8, 513, 32),
        (1024, 8, 1280, 32),
        (64, 8, 1600, 32),
        (64, 8, 1300, 32),
    ]:
        assert square_tile(*shape) is None
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        for geometry in [
            (243, 243),
            (347, 347),
            (404, 405),
            (299, 300),
            (67, 603),
            (64, 1024),
            (64, 1197),
            (64, 997),
        ]:
            if os.getenv("TASK_QUEUE_ENABLE") == "2" and geometry[1] >= 960:
                continue
            check_tile(*geometry)
    print("Square triangle checks passed")
