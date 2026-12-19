"""Compare FP32 strided, transposed and fallback operations on a non-default stream."""

import os
import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver

from flag_gems.runtime.backend._ascend.ops import locality_vector

torch.npu.set_device(0)
driver.set_active(NPUDriver())
torch.npu.matmul.allow_hf32 = False
os.environ["PROTENIX_EAGER_INFERENCE_MODE"] = "1"
torch.manual_seed(17)


def rand(*s):
    return torch.randn(s, device="npu", dtype=torch.float32)


def test():
    fixtures = []
    for h, n, c in [(16, 117, 48), (4, 365, 32), (8, 443, 32)]:
        x = rand(4, h, n, c)
        y = rand(4, n, h, c)
        fixtures.extend(
            [
                (torch.mul, x.transpose(1, 2), y),
                (torch.div, y.transpose(1, 2), c**0.5),
                (torch.add, x, x.transpose(1, 2).contiguous().transpose(1, 2)),
            ]
        )
    fixtures += [
        (torch.mul, rand(53, 53, 1), rand(53, 53, 128)),
        (
            torch.add,
            rand(1, 1, 24, 32, 128),
            rand(1, 24, 32, 128, 4).permute(0, 4, 1, 2, 3),
        ),
    ]

    def timeit(fn, a, b):
        out = fn(a, b)
        t = []
        for i in range(4):
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(80):
                fn(a, b)
            torch.npu.synchronize()
            t.append((time.perf_counter() - start) * 1e6 / 80)
        return out, round(statistics.median(t), 2)

    refs = [timeit(*args) for args in fixtures]
    lib = torch.library.Library("aten", "IMPL")
    locality_vector.install(lib)
    for (fn, a, b), (old, ms) in zip(fixtures, refs):
        y, new = timeit(fn, a, b)
        print(
            "PAIR",
            fn.__name__,
            tuple(a.shape),
            ms,
            new,
            (old - y).abs().max().item(),
            torch.equal(old, y),
            flush=True,
        )
        torch.testing.assert_close(y, old, rtol=1e-6, atol=1e-6)
    print("DONE")


with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
    test()
