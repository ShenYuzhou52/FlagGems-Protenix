import subprocess
import sys
from pathlib import Path

import pytest
import torch


def test_native_dispatch(tmp_path):
    if not getattr(torch, "npu", None):
        pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or not hasattr(torch.library, "get_kernel"):
        pytest.skip("requires an Ascend device and torch.library.get_kernel")
    # Process-wide overrides must not leak into other operator tests.
    subprocess.run([sys.executable, __file__, str(tmp_path / "calls.log")], check=True)


def exercise(log):
    import torch_npu  # noqa: F401

    import flag_gems

    def evaluate():
        x = torch.arange(24, dtype=torch.float32, device="npu").reshape(2, 3, 4)
        x = (x / 24).requires_grad_()
        mm = torch.mm(x[0].T, x[1])
        bmm = torch.bmm(x, x.transpose(1, 2))
        sig = torch.sigmoid(mm)
        loss = torch.mean(sig, dtype=torch.float32) + torch.mean(bmm)
        (grad,) = torch.autograd.grad(loss, x)
        return [v.detach().cpu() for v in (mm, bmm, sig, loss, grad)]

    before = evaluate()
    flag_gems.enable_torch_npu(record=True, path=str(log))
    flag_gems.enable_torch_npu()
    after = evaluate()
    for native, forwarded in zip(before, after):
        assert torch.equal(native, forwarded)
    messages = log.read_text().splitlines()
    for op in ("mm", "bmm", "mean", "sigmoid"):
        assert any(line.endswith("GEMS TORCH_NPU " + op) for line in messages)


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
