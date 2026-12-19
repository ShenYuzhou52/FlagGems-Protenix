"""Check the double-buffer variant against the original vector binary."""

import ctypes as c
import statistics
import time

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def check():
    torch.npu.set_device(0)
    driver.set_active(NPUDriver())
    from flag_gems.runtime.backend._ascend.native import native_path
    from flag_gems.runtime.backend._ascend.native.acl_loader import _check, _runtime
    from flag_gems.runtime.backend._ascend.ops.locality_vector import _load

    torch.empty(1, device="npu")
    kernels = [
        _load(native_path("locality_vector.o"), 0)[1],
        _load(native_path("prefetch_vector.o"), 0, b"gems_prefetch_vector_0")[1],
    ]

    class Args(c.Structure):
        _fields_ = (
            [(k, c.c_void_p) for k in "aby"]
            + [(k, c.c_uint32) for k in "npq"]
            + [("scalar", c.c_float), ("op", c.c_uint32), ("status", c.c_void_p)]
        )

    torch.manual_seed(71)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        stream = torch.npu.current_stream()
        raw = stream.npu_stream
        for n in [
            65536,
            271448,
            423936,
            128 * 10240,
            2097152,
            4194304,
            8388608,
            9961472,
            21135360,
            33554432,
        ]:
            a = torch.randn(n, device="npu")
            b = torch.randn_like(a)
            ys = [torch.empty_like(a) for _ in kernels]
            for op in (0, 1, 3, 4, 6):
                args = [
                    Args(
                        a.data_ptr(), b.data_ptr(), y.data_ptr(), n, n, n, 1.0, op, None
                    )
                    for y in ys
                ]

                def run(i):
                    _check(
                        _runtime().aclrtLaunchKernelWithHostArgs(
                            kernels[i],
                            min(48, (n + 4095) // 4096),
                            raw,
                            None,
                            c.byref(args[i]),
                            c.sizeof(Args),
                            None,
                            0,
                        ),
                        "run",
                    )

                run(0)
                run(1)
                stream.synchronize()
                print("verify", n, op, (ys[0] - ys[1]).abs().max().item())
                assert torch.equal(ys[0], ys[1])
                us = [[], []]
                for j in range(8):
                    for i in (j % 2, 1 - j % 2):
                        stream.synchronize()
                        start = time.perf_counter()
                        for _ in range(24):
                            run(i)
                        stream.synchronize()
                        us[i].append(1e6 * (time.perf_counter() - start) / 24)
                print("speed", n, op, [round(statistics.median(x), 2) for x in us])
    print("Done")


if __name__ == "__main__":
    check()
