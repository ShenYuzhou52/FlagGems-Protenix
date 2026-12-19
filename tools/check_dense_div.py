"""Check dense FP32 views and native fallbacks for in-place scalar division."""

import math
import os
import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def median_us(fn):
    times = []
    stream = torch.npu.current_stream()
    for _ in range(9):
        stream.synchronize()
        start = time.perf_counter()
        for _ in range(12):
            fn()
        stream.synchronize()
        times.append((time.perf_counter() - start) * 1e6 / 12)
    return statistics.median(times)


def main():
    driver.set_active(NPUDriver())
    torch.npu.set_device(0)
    torch.manual_seed(751)
    assert os.environ.get("PROTENIX_COMMON_EAGER") == "1"
    import flag_gems

    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        views = [
            torch.randn(m, n, h, d, device="npu").transpose(1, 2)
            for m, n, h, d in [
                (42, 59, 4, 16),
                (149, 91, 8, 32),
                (104, 251, 16, 48),
                (320, 395, 8, 32),
                (64, 766, 8, 32),
            ]
        ]
        values = [
            math.sqrt(32),
            -1.5,
            torch.tensor(3.5),
            torch.tensor(0.125, dtype=torch.float64),
        ]
        references = [[x.clone().div_(v) for v in values] for x in views]
        old = []
        for x in views:
            y = x.clone()
            old.append(median_us(lambda: y.div_(1.0001)))

        flag_gems.enable()
        for i, x in enumerate(views):
            for v, ref in zip(values, references[i]):
                y = x.clone()
                ptr, strides = y.data_ptr(), y.stride()
                result = y.div_(v)
                assert ptr == result.data_ptr() and result.stride() == strides
                torch.testing.assert_close(result, ref, atol=0, rtol=0)
            print(
                "exact", list(x.shape), "us", old[i], median_us(lambda: y.div_(1.0001))
            )
        for dtype in (torch.float16, torch.float32):
            data = torch.randn(11, 13, 27, dtype=dtype, device="npu")
            expected = data.cpu()
            expected[:, :, 1::2].div_(2.0)
            data[:, :, 1::2].div_(2.0)
            torch.testing.assert_close(data.cpu(), expected, rtol=0, atol=0)
        print("PASS")


if __name__ == "__main__":
    main()
