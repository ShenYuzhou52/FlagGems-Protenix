"""Check real Ascend exports and mixed registration in a fresh NPU process."""

import inspect
import os
from pathlib import Path


def main():
    import torch
    import torch_npu  # noqa: F401
    from triton.backends.ascend.driver import NPUDriver
    from triton.runtime import driver

    if not torch.npu.is_available():
        raise RuntimeError("An available Ascend device is required")
    driver.set_active(NPUDriver())
    os.environ["FLAG_GEMS_ASCEND_SIGMOID_VECTOR_FP32"] = "1"
    import flag_gems

    package = Path(__file__).resolve().parents[1] / "src/flag_gems"
    for name in ("sigmoid", "unfold_backward"):
        origin = Path(inspect.getfile(getattr(flag_gems, name))).resolve()
        if origin != package / "runtime/backend/_ascend/ops" / (name + ".py"):
            raise RuntimeError(f"Unexpected {name} implementation at {origin}")

    x = torch.randn(64, 128)
    grad = torch.randn(2, 7, 8, 4)
    expected = (
        x.sigmoid(),
        torch.ops.aten.unfold_backward(grad, [2, 16, 8], 1, 4, 2),
        torch.layer_norm(x, (128,)),
        torch.ops.aten._safe_softmax(x, -1),
    )
    flag_gems.only_enable(
        include=[
            "sigmoid",
            "unfold_backward",
            "protenix_ppu_row_norm",
            "protenix_denoiser_softmax",
        ]
    )
    with torch.inference_mode():
        device_x = x.to("npu")
        actual = (
            device_x.sigmoid(),
            torch.ops.aten.unfold_backward(grad.to("npu"), [2, 16, 8], 1, 4, 2),
            torch.layer_norm(device_x, (128,)),
            torch.ops.aten._safe_softmax(device_x, -1),
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result.cpu(), reference, rtol=2e-4, atol=2e-5)
    print("Ascend exports and four numerical checks passed")


if __name__ == "__main__":
    main()
