"""Run on a single 910C in the Protenix environment, with its repo on PYTHONPATH."""
import json
import statistics
import time

import torch
import torch_npu

from protenix.utils.flaggems import ascend_pair_masks_kernel


def reference(*ids):
    return tuple((x[:, None] == x[None, :]).long() for x in ids)


def latency(fn, inputs):
    for _ in range(5):
        fn(*inputs)
    torch.npu.synchronize()
    samples = []
    for _ in range(9):
        start = time.perf_counter()
        for _ in range(50):
            fn(*inputs)
        torch.npu.synchronize()
        samples.append(1e6 * (time.perf_counter() - start) / 50)
    return statistics.median(samples)


if __name__ == "__main__":
    kernel = ascend_pair_masks_kernel()
    checks = 0
    for dtype in (torch.int32, torch.int64):
        for n in (0, 1, 16, 76, 257):
            rows = torch.arange(2*n+1, dtype=dtype)
            if dtype == torch.int64:
                rows += 2**40
            cpu = (rows[1::2], rows[:n] % 3, rows[:n] % 5)
            ids = (rows.to("npu")[1::2], *(x.to("npu") for x in cpu[1:]))
            for out, expected in zip(kernel(*ids), reference(*cpu)):
                torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
            checks += 1
    inputs = tuple((torch.arange(76) % k).to("npu") for k in (1, 76, 2))
    print(json.dumps(dict(checks=checks, n=76, native_us=latency(reference, inputs),
                          fused_us=latency(kernel, inputs))))
