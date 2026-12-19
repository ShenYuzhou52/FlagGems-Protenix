"""Accuracy and steady-state comparison for eager FP32 updates and row kernels."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def time_ms(fn):
    samples = []
    for _ in range(8):
        torch.npu.synchronize()
        t = time.perf_counter()
        fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(samples[2:]), 4)


def check():
    from flag_gems.runtime.backend._ascend.ops import (
        foreach_norm,
        foreach_updates,
        locality_vector,
    )

    def rand(*dims):
        return torch.randn(dims, device="npu", dtype=torch.float32)

    data = [
        rand(n)
        for n in (
            1,
            17,
            128,
            256,
            345,
            4096,
            16384,
            16480,
            32768,
            65536,
            131073,
            145408,
        )
        for _ in range(28)
    ]
    g = [torch.randn_like(x) for x in data]
    step = torch.tensor(0.97, device="npu")

    def adam():
        params = [x.clone() for x in data]
        grads = [x.clone() for x in g]
        torch._foreach_mul_(grads, step)
        grads = torch._foreach_add(grads, params, alpha=1e-8)
        m = [x.clone() for x in params]
        v = [x.abs() for x in params]
        torch._foreach_lerp_(m, grads, 0.1)
        torch._foreach_mul_(v, 0.95)
        torch._foreach_addcmul_(v, grads, grads, value=0.05)
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, [0.91] * len(v))
        torch._foreach_add_(denom, 1e-8)
        torch._foreach_addcdiv_(params, m, denom, [-0.001] * len(v))
        return [*grads, *m, *v, *denom, *params]

    x = rand(71, 128)
    y = rand(128, 71)
    u = rand(8, 32, 96)
    a = rand(16, 23, 80)
    h = rand(*a.shape)

    def rows():
        z = torch.empty_like(x)
        z.copy_(y.t())
        p = a.softmax(-1)
        return [
            z,
            x * y.t(),
            x.sum(0),
            torch.ops.aten.silu_backward(h, a),
            torch.ops.aten._softmax_backward_data(h, p, -1, torch.float32),
            torch.nn.functional.pad(u.transpose(0, 1), (0, 0, 3, 11)),
            torch.nn.functional.pad(u, (0, 0, 0, 8)),
            torch.nn.functional.pad(u, (0, 0, -1, 2)),
            a / 1.25,
        ]

    funcs = [rows, adam, lambda: torch._foreach_norm(data, 2)]
    reference = [fn() for fn in funcs]
    before = [time_ms(fn) for fn in funcs]
    owner = torch.library.Library("aten", "IMPL")
    locality_vector.install(owner, training=True)
    foreach_norm.install(owner, False)
    foreach_updates.install(owner, ["protenix_batched_updates"], False, training=True)
    for fn, ref, ms in zip(funcs, reference, before):
        actual = fn()
        assert len(ref) == len(actual)
        for k, (v, w) in enumerate(zip(actual, ref)):
            torch.testing.assert_close(v, w, rtol=2e-5, atol=2e-5)
        print(fn.__name__, len(ref), "native/gems ms", ms, time_ms(fn))
    print("Training checks passed")


def check_inference():
    from flag_gems.runtime.backend._ascend.ops import locality_vector

    inputs = []
    for heads, width in [(8, 71), (16, 90), (16, 295), (16, 411)]:
        scores = torch.randn(3, heads, width, width, device="npu")
        bias = torch.randn(1, width, width, heads, device="npu").permute(0, 3, 1, 2)
        inputs.append((scores, bias, (scores + bias).cpu()))
    owner = torch.library.Library("aten", "IMPL")
    locality_vector.install(owner)
    for scores, bias, ref in inputs:
        scores.add_(bias)
        torch.testing.assert_close(scores.cpu(), ref, rtol=0, atol=0)
    x = torch.randn(1, 1, 233, 480, device="npu")
    expected = x.cpu()
    expected[..., 48:128].fill_(3.0)
    x[..., 48:128].copy_(torch.tensor(3.0, device="npu").expand(1, 1, 233, 80))
    torch.testing.assert_close(x.cpu(), expected, rtol=0, atol=0)
    print("Inference checks passed")


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(2026)
    driver.set_active(NPUDriver())
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        check()
        check_inference()
