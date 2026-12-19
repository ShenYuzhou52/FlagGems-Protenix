"""Validate thin rank-three products on reshaped NCDHW base tensors."""

import torch
import torch_npu
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver


def test():
    from flag_gems.runtime.backend._ascend.ops import locality_vector, train_product

    torch.manual_seed(232)

    def make(*s):
        return torch.randn(s, device="npu")

    pairs = []
    for h, w, d in [(4, 96, 32), (8, 128, 32), (8, 160, 48)]:
        rhs = make(3, 7, h, w, d).flatten(0, 2)
        print("format", torch_npu.get_npu_format(rhs), tuple(rhs.shape))
        assert torch_npu.get_npu_format(rhs) == 30
        pairs.extend(
            [(make(21 * h, 32, d), rhs.transpose(-2, -1)), (make(21 * h, 32, w), rhs)]
        )
    ref = [a @ b for a, b in pairs]
    additions = [b + torch.ones_like(b) for _, b in pairs]
    owner = torch.library.Library("aten", "IMPL")
    train_product.install(owner)
    locality_vector.install(owner)
    for (a, b), y, add in zip(pairs, ref, additions):
        t = torch.ones_like(b)
        t.add_(b)
        assert torch.equal(t, add)
        x = a @ b
        print("error", (x - y).abs().max().item(), flush=True)
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
    print("Passed")


if __name__ == "__main__":
    torch.npu.set_device(0)
    driver.set_active(NPUDriver())
    torch.npu.matmul.allow_hf32 = False
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        test()
