"""Check FP32 Linear and BMM dispatch, including a second call on a warm cache."""

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


@torch.inference_mode()
def check():
    import flag_gems
    from flag_gems.runtime.backend._ascend.ops.gemm_utils import gemm_cache

    torch.npu.matmul.allow_hf32 = False
    torch.manual_seed(207)
    x = torch.randn((3, 64, 128), device="npu")
    weight = torch.randn((96, 128), device="npu")
    bias = torch.randn((96,), device="npu")
    rhs = torch.randn((3, 128, 96), device="npu")

    def products():
        return (
            torch.nn.functional.linear(x, weight),
            torch.nn.functional.linear(x, weight, bias),
            torch.bmm(x, rhs),
        )

    expected = products()
    torch.npu.synchronize()
    flag_gems.only_enable(include=["protenix40_linear"])
    for _ in range(2):
        for result, reference in zip(products(), expected):
            torch.testing.assert_close(result, reference, rtol=1e-5, atol=2e-5)
    for namespace, keys in (
        ("source-linear", ["192-128-96-0", "192-128-96-1"]),
        ("source-bmm", ["3-64-128-96-0-0"]),
    ):
        for key in keys:
            entry = gemm_cache(namespace) / key / "entry.json"
            if not entry.is_file():
                raise RuntimeError(f"Missing compiled GEMM metadata: {entry}")
    print("Linear, biased Linear and BMM checks passed")


if __name__ == "__main__":
    torch.npu.set_device(0)
    driver.set_active(NPUDriver())
    with torch.npu.stream(torch.npu.Stream()):
        check()
