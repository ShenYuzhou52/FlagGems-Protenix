"""Check the two-slot Cube/Vector schedule on independent FP32 layouts."""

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
        _cache_block,
        square_tile,
    )
    from flag_gems.runtime.backend._ascend.fused.window_loop import window_plan
    from flag_gems.runtime.backend._ascend.ops.triangle_bmm import TriangleBmm

    router = TriangleBmm(_native_product)
    device = torch.device("npu", 0)
    tile = square_tile(batch, 8, rows, 32)
    if tile is None:
        print("layout outside square budget", batch, rows)
        return
    pitch, serial = tile
    wide = pitch % 128 == 64
    block = _cache_block(batch, 8, pitch, wide)
    if not block:
        print("layout outside overlap budget", batch, rows)
        return
    assert block % 3 == 0 and block * 4 <= batch
    assert 32 * block * pitch * (pitch * 2 + 64 if wide else pitch) <= 80 << 20
    q, k, v = (
        torch.randn(batch, rows, 8, 32, device=device).transpose(1, 2) for _ in range(3)
    )
    mask = torch.randn(batch, 1, 1, rows, device=device)
    bias = torch.randn(1, rows, rows, 8, device=device).permute(0, 3, 1, 2)
    sizes = [serial // 2 if wide else serial, block, block]
    plans = [
        window_plan(
            router,
            device,
            batch,
            8,
            pitch,
            32,
            size,
            valid_rows=rows,
            wide=wide,
            overlap=i == 2,
        )
        for i, size in enumerate(sizes)
    ]
    assert all(plans)

    def run(i):
        return _aligned(normalize, (q, k, v, mask, bias), pitch, sizes[i], plans[i])

    for value in (0.0, -1e9, float("-inf")):
        mask[..., ::7] = value
        ref = run(0)
        assert torch.equal(run(1), ref)
        assert torch.equal(run(2), ref)
        # Limit the independent dense reference to one window.
        scores = (q[:1] @ k[:1].transpose(-1, -2)) + mask[:1] + bias
        native = scores.softmax(dim=-1) @ v[:1]
        torch.testing.assert_close(ref[:1], native, atol=2e-5, rtol=2e-5)

    # Queue multiple submissions without a host fence. Alternate inputs to
    # expose reuse before the previous PV has finished reading its slot.
    q.neg_()
    other = run(0)
    assert not torch.equal(other, ref)
    pending = []
    for _ in range(4):
        q.neg_()
        pending.append(run(2))
    for i, result in enumerate(pending):
        assert torch.equal(result, other if i % 2 else ref)
    stream = torch.npu.current_stream()
    times = [[], [], []]
    for i in range(12):
        for j in ((0, 1, 2) if i % 2 else (2, 1, 0)):
            stream.synchronize()
            start = time.perf_counter()
            run(j)
            stream.synchronize()
            times[j].append(1000 * (time.perf_counter() - start))
    print(
        "exact",
        batch,
        rows,
        pitch,
        sizes,
        "serial / retiled / CV ms",
        list(map(statistics.median, times)),
        "wins",
        sum(c < a for a, c in zip(times[0], times[2])),
        flush=True,
    )


if __name__ == "__main__":
    driver.set_active(NPUDriver())
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(328)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        for shape in [
            (287, 395),
            (287, 416),
            (287, 351),
            (287, 285),
            (287, 603),
            (81, 748),
            (83, 847),
            (83, 930),
        ]:
            check(*shape)
    print("PASS")
