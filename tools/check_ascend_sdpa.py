"""Check and time the opt-in eager SDPA route on a single isolated Ascend device."""

import statistics
import time

import torch
import torch_npu  # noqa: F401
from torch.nn.functional import scaled_dot_product_attention as sdpa
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


class Owner:
    """Keep the dispatcher installed for just one half of a measurement pair."""


def inputs(m, n, d, heads, batch):
    def rand(*shape):
        return torch.randn(shape, dtype=torch.float32, device="npu")

    if batch is None:
        q = rand(heads, m, d)
        k, v = rand(heads, n, d), rand(heads, n, d)
        mask = rand(heads, m, n)
    else:
        q = rand(batch, heads, m, d)
        k = rand(batch, n, heads, d).transpose(1, 2)
        v = rand(batch, n, heads, d).transpose(1, 2)
        mask = rand(1, m, n, heads).permute(0, 3, 1, 2)
    mask[..., 0, :] = -float("inf")
    return q, k, v, mask


def timed(fn, iterations):
    for _ in range(4):
        fn()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e6 / iterations


@torch.inference_mode()
def compare(shape, install):
    args = inputs(*shape)
    copies = [t.clone() for t in args]

    def run():
        return sdpa(*args, scale=1.0)

    ref = run()
    other = [sdpa(*args, scale=scale) for scale in (None, 0.5)]
    no_bias = sdpa(*args[:3], scale=1.0)
    owner = Owner()
    install(owner)
    torch.testing.assert_close(run(), ref, rtol=0, atol=0)
    for scale, expected in zip((None, 0.5), other):
        torch.testing.assert_close(sdpa(*args, scale=scale), expected, rtol=0, atol=0)
    torch.testing.assert_close(sdpa(*args[:3], scale=1.0), no_bias, rtol=0, atol=0)
    for t, copy in zip(args, copies):
        torch.testing.assert_close(t, copy, rtol=0, atol=0)
    del owner
    timings = [[], []]
    for i in range(6):
        for enabled in (0, 1) if i % 2 == 0 else (1, 0):
            owner = Owner()
            if enabled:
                install(owner)
            timings[enabled].append(round(timed(run, 80), 3))
            del owner
    print(shape, "median us", [statistics.median(t) for t in timings], timings)


def check_backward(install):
    q, k, v, bias = inputs(16, 64, 32, 8, None)
    q.requires_grad_()

    def grad():
        return torch.autograd.grad(sdpa(q, k, v, bias, scale=1.0).sum(), q)[0]

    ref = grad()
    owner = Owner()
    install(owner)
    torch.testing.assert_close(grad(), ref)


if __name__ == "__main__":
    driver.set_active(NPUDriver())
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(53)
    import flag_gems
    from flag_gems.runtime.backend._ascend.ops import denoise_sdpa

    flag_gems.only_enable(include=["protenix_denoiser_softmax", "protenix40_vector"])
    check_backward(denoise_sdpa.install)
    for spec in [
        (32, 128, 32, 256, None),
        (32, 128, 32, 128, None),
        (27, 95, 32, 91, None),
        (80, 80, 48, 16, 5),
        (97, 97, 48, 16, 5),
        (128, 128, 48, 16, 5),
        (224, 224, 48, 16, 5),
        (320, 320, 48, 16, 5),
        (64, 64, 24, 8, None),
    ]:
        compare(spec, denoise_sdpa.install)
