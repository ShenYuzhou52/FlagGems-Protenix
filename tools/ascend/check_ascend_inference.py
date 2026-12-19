"""Exercise the Ascend inference routes on one isolated 910C without model data."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def median_ms(fn, repeats=3):
    fn()
    times = []
    for _ in range(3):
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - start) * 1000 / repeats)
    return statistics.median(times)


def check_index():
    import flag_gems
    from flag_gems.runtime.backend._ascend.ops.shared_rows import eligible

    def cases():
        for batch, rows, width, count in (
            (1, 86, 128, 1836),
            (5, 600, 128, 5222),
            (2, 203, 64, 1271),
            (1, 79, 256, 1101),
            (1, 89, 512, 1101),
        ):
            x = torch.randn(batch, rows, width)
            ids = torch.randint(-rows, rows, (count,))
            ids[:4] = torch.tensor([-rows, rows - 1, -1, -1])
            yield x.npu(), ids.npu(), x[:, ids]

    inputs = list(cases())
    native = [median_ms(lambda x=x, ids=ids: x[:, ids], 20) for x, ids, _ in inputs]
    flag_gems.only_enable(include=["ascend_shared_rows"])
    for (x, ids, expected), ref in zip(inputs, native):
        assert eligible(x, [None, ids])
        actual = x[:, ids]
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        assert actual.is_contiguous()
        assert not eligible(x, [None, ids[::2]])
        assert not eligible(x, [None, ids[:0]])
        assert not eligible(x, [None, ids[:128]])
        assert not eligible(x, [ids])
        assert not eligible(x.transpose(1, 2), [None, ids])
        torch.testing.assert_close(x[:, ids[::2]].cpu(), expected[:, ::2])
        print(
            "index",
            x.shape,
            "native / routed ms",
            ref,
            median_ms(lambda x=x, ids=ids: x[:, ids], 20),
        )


def check_triangle():
    from flag_gems.runtime.backend._ascend.fused.triangle_ascendc import normalize
    from flag_gems.runtime.backend._ascend.fused.triangle_attention import (
        _window_attention,
        _window_block,
    )

    assert not _window_block(64, 8, 86, 32)
    assert not _window_block(406, 2, 406, 32)
    assert not _window_block(67, 8, 345, 32)
    assert not _window_block(600, 8, 600, 16)

    def check_width(width):
        batch = width
        pitch = (width + 7) // 8 * 8
        block = _window_block(batch, 8, width, 32)
        assert block and block * 8 * width * pitch * 4 <= 122 << 20
        q = torch.randn(batch, 8, width, 32, device="npu")
        k = torch.randn(batch, 8, pitch, 32, device="npu")
        v = torch.randn_like(k)
        mask = torch.randn(batch, 1, 1, width, device="npu")
        bias = torch.randn(1, width, width, 8, device="npu").permute(0, 3, 1, 2)

        def reference():
            scores = torch.matmul(q, k.transpose(-1, -2))
            probs = normalize(scores, mask, bias, reuse_scores=True)
            return torch.matmul(probs, v)

        def tiled():
            return _window_attention((q, k, v), mask, bias, block, normalize)

        torch.testing.assert_close(tiled(), reference(), rtol=0, atol=0)
        print(
            "triangle",
            width,
            block,
            "whole / tiled ms",
            median_ms(reference),
            median_ms(tiled),
        )

    for width in (345, 406, 600, 644):
        check_width(width)


if __name__ == "__main__":
    driver.set_active(NPUDriver())
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(47)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        check_index()
        check_triangle()
    print("All 910C inference route checks passed")
