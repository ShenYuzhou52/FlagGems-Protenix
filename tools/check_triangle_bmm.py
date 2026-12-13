"""Check strict FP32 packed QK/PV and report warm timings on one isolated 910C."""

import logging
import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def benchmark(fn, args):
    samples = []
    fn(*args)
    for _ in range(5):
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            fn(*args)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 5e4)
    return round(statistics.median(samples), 3)


def check_layout(router, batch, heads, rows, width):
    from flag_gems.runtime.backend._ascend.fused.pack_qkv import try_pack
    from flag_gems.runtime.backend._ascend.fused.triangle_attention import (
        _native_product,
    )
    from flag_gems.runtime.backend._ascend.ops.triangle_bmm import _static, _triton

    inputs = tuple(
        torch.randn(batch, rows, heads, width, device="npu").transpose(1, 2)
        for _ in range(3)
    )
    packed = try_pack(*inputs, allow_48=True)
    assert packed is not None
    q, k, v = packed
    for expected, actual in zip(inputs, packed):
        torch.testing.assert_close(actual[:, :, :rows], expected, rtol=0, atol=0)
        assert not torch.count_nonzero(actual[:, :, rows:]).item()

    state = torch.npu.get_rng_state()
    plan = router.plan(packed, batch)
    assert plan is not None and router.plan(packed, batch) is plan
    assert torch.equal(state, torch.npu.get_rng_state())
    assert router.plan(packed, 0) is None
    assert router.plan(inputs, batch) is None
    with torch.enable_grad():
        assert router.plan(packed, batch) is None

    for name, a, b, run in (
        ("QK", q, k.transpose(-1, -2), plan.qk),
        (
            "PV",
            torch.randn(batch, heads, rows, k.size(-2), device=q.device),
            v,
            plan.pv,
        ),
    ):
        spec = (batch * heads, rows, a.size(-1), b.size(-1), False, name == "QK")
        ref = torch.matmul(a, b)
        y = torch.empty_like(ref)
        args = a, b, y
        timings = {}
        for option, fn in [
            ("native", _native_product),
            ("source", _static(router.compilers[q.device], spec)),
            ("triton128", _triton(*args, spec, 128)),
            ("triton64", _triton(*args, spec, 64)),
            ("selected", run),
        ]:
            y.fill_(float("nan"))
            fn(*args)
            err = (ref - y).abs().max().item()
            if option == "selected":
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
            else:
                torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-5)
            timings[option] = [benchmark(fn, args), err]
        print(name, spec, "us/max_error", timings)


def check_direct(router, rows, width):
    from flag_gems.runtime.backend._ascend.fused.pack_qkv import try_pack
    from flag_gems.runtime.backend._ascend.fused.triangle_ascendc import normalize
    from flag_gems.runtime.backend._ascend.fused.triangle_direct import try_direct

    batch, heads = 64, 8
    mask = torch.randn(batch, 1, 1, rows, device="npu")
    bias = torch.randn(1, rows, rows, heads, device="npu").permute(0, 3, 1, 2)
    for _ in range(2):
        inputs = tuple(
            torch.randn(batch, rows, heads, width, device="npu").transpose(1, 2)
            for _ in range(3)
        )
        q, k, v = try_pack(*inputs, allow_48=True)
        ref = normalize(q @ k.transpose(-1, -2), mask, bias, reuse_scores=True) @ v
        state = torch.npu.get_rng_state()
        actual = try_direct(router, normalize, *inputs, mask, bias)
        assert torch.equal(state, torch.npu.get_rng_state())
        if actual is not None:
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        assert try_direct(router, normalize, q, k, v, mask, bias) is None
    print("Interleaved", rows, width, "direct" if actual is not None else "packed")


if __name__ == "__main__":
    driver.set_active(NPUDriver())
    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(132)
    logging.basicConfig(level=logging.INFO)
    from flag_gems.runtime.backend._ascend.fused.triangle_attention import (
        _native_product,
    )
    from flag_gems.runtime.backend._ascend.ops.triangle_bmm import TriangleBmm

    tuner = TriangleBmm(_native_product)
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        for layout in [
            (96, 8, 96, 32),
            (12, 8, 392, 32),
            (10, 8, 412, 32),
            (16, 4, 384, 48),
            (7, 4, 157, 48),
        ]:
            check_layout(tuner, *layout)
        for width in (32, 48):
            check_direct(tuner, 96, width)
    print("All packed BMM checks passed")
