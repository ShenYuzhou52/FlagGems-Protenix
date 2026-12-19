"""Check the 910C FP32 product dispatcher against native ATen on a nondefault stream."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def check(route):
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(457)

    def tensor(*shape):
        return torch.randn(shape, device="npu", dtype=torch.float32)

    a = tensor(3, 80, 128)
    b = tensor(4, 112, 64)
    pairs = [
        (a, tensor(64, 128).t()),
        (a, tensor(128, 64)),
        (b, tensor(16, 64).t()),
        (tensor(2, 3, 7), tensor(7, 2)),
        (tensor(3, 2, 13, 8), tensor(1, 2, 8, 14)),
    ]
    for width, d in ((96, 48), (76, 32), (128, 32), (214, 48)):
        x = tensor(3, width, 8, d).transpose(1, 2)
        v = tensor(3, width, 8, d).transpose(1, 2)
        p = tensor(3, 8, width, width)
        pairs.extend([(x, v.transpose(-1, -2)), (p, v)])
    pairs.append((tensor(96, 32, 32), tensor(96, 32, 128)))
    fixtures = [
        (
            x.detach().requires_grad_(),
            w.detach().requires_grad_(),
            tensor(*(x.shape[:-1] + (w.shape[-1],))),
        )
        for x, w in pairs
    ]

    def sample(x, w, g):
        y = x @ w
        dx, dw = torch.autograd.grad(y, (x, w), g)
        return y, dx, dw

    def bench():
        values = []
        for _ in range(5):
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(8):
                for args in fixtures:
                    sample(*args)
            torch.npu.synchronize()
            values.append((time.perf_counter() - start) * 1e3 / 8)
        return statistics.median(values)

    native = [sample(*args) for args in fixtures]
    before = bench()
    lib = torch.library.Library("aten", "IMPL")
    route.install(lib)
    for args, expected in zip(fixtures, native):
        result = sample(*args)
        torch.npu.synchronize()
        print(
            "PAIR",
            args[0].shape,
            args[1].shape,
            [
                float((u.detach() - v.detach()).abs().max())
                for u, v in zip(result, expected)
            ],
            flush=True,
        )
        for u, v in zip(result, expected):
            torch.testing.assert_close(u, v, atol=2e-5, rtol=1e-5)
    after = bench()
    print("native and custom ms", before, after)
    print("PRODUCT CHECK PASSED")


if __name__ == "__main__":
    torch.npu.set_device(0)
    driver.set_active(NPUDriver())
    from flag_gems.runtime.backend._ascend.ops import train_product

    with torch.npu.stream(torch.npu.Stream()):
        check(train_product)
