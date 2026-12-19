"""Compare complete square triangle submissions, including packing and cropping."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def check(batch, rows):
    from flag_gems.runtime.backend._ascend.fused.triangle_ascendc import normalize
    from flag_gems.runtime.backend._ascend.fused.triangle_attention import (
        _native_product,
    )
    from flag_gems.runtime.backend._ascend.fused.triangle_square import (
        _aligned,
        square_tile,
    )
    from flag_gems.runtime.backend._ascend.fused.window_loop import window_plan
    from flag_gems.runtime.backend._ascend.ops.triangle_bmm import TriangleBmm

    router = TriangleBmm(_native_product)
    pitch, block = square_tile(batch, 8, rows, 32)
    stream = torch.npu.current_stream()
    device = torch.device("npu", 0)
    args = tuple(
        torch.randn(batch, rows, 8, 32, device=device).transpose(1, 2) for _ in range(3)
    )
    mask = torch.randn(batch, 1, 1, rows, device=device)
    bias = torch.randn(1, rows, rows, 8, device=device).permute(0, 3, 1, 2)
    inputs = (*args, mask, bias)
    plans = [
        window_plan(
            router,
            device,
            batch,
            8,
            pitch,
            32,
            block // 2 if v else block,
            valid_rows=rows,
            wide=v,
        )
        for v in (False, True)
    ]
    assert all(plans)

    def run(k):
        return _aligned(normalize, inputs, pitch, block // 2 if k else block, plans[k])

    for value in (0.0, -1e9, float("-inf")):
        mask[..., ::7] = value
        expected = run(0)
        result = run(1)
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        del result, expected
    durations = [[], []]
    for i in range(10):
        for k in (i % 2, 1 - i % 2):
            stream.synchronize()
            start = time.perf_counter()
            run(k)
            stream.synchronize()
            durations[k].append((time.perf_counter() - start) * 1000)
    print(
        "exact",
        batch,
        rows,
        pitch,
        block,
        "ms",
        list(map(statistics.median, durations)),
        "wins",
        sum(b < a for a, b in zip(*durations)),
    )


if __name__ == "__main__":
    driver.set_active(NPUDriver())
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(52)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        for width in (269, 281, 301, 387, 398, 407):
            check(157, width)
    print("PASS")
