"""Check NPU training products, row statistics and input/parameter derivatives."""

import torch
import torch_npu  # noqa: F401
from triton.backends.ascend.driver import NPUDriver
from triton.runtime import driver

torch.npu.set_device(0)
driver.set_active(NPUDriver())
torch.npu.matmul.allow_hf32 = False

torch.manual_seed(17)


def rand(*s):
    return torch.randn(s, device="npu", dtype=torch.float32)


def test():
    from flag_gems.runtime.backend._ascend.ops import locality_vector, train_product

    sources = [
        (rand(3, 67, w), rand(w), rand(w), rand(3, 67, w))
        for w in [32, 128, 384, 768, 192, 56, 4096]
    ]

    def calc(entry, kind):
        x, w, b, g = entry
        x.requires_grad_(True)
        w.requires_grad_(True)
        b.requires_grad_(True)
        z, m, r = torch.native_layer_norm(
            x, (x.shape[-1],), w if kind > 0 else None, b if kind > 1 else None, 1e-5
        )
        a = torch.sigmoid(z)
        return (z, m, r, a) + torch.autograd.grad(a, (x, w, b)[: 1 + kind], g)

    opts = [(a, k) for a in sources for k in range(3)]
    ref = [calc(*a) for a in opts]
    owner = torch.library.Library("aten", "IMPL")
    a, b = rand(81, 128), rand(128, 256)
    pairs = [
        (a, b),
        (a.t(), rand(81, 125)),
        (b, rand(256, 45)),
        (rand(11, 9), rand(9, 3)),
    ]
    known = [x @ y for x, y in pairs]
    train_product.install(owner, training=True)
    locality_vector.install(owner, training=True)
    for (x, y), answer in zip(pairs, known):
        result = torch.mm(x, y)
        torch.testing.assert_close(result, answer, rtol=1e-5, atol=1e-5)
        print("MM checked", tuple(x.shape), tuple(y.shape), torch.equal(result, answer))
    for a, old in zip(opts, ref):
        new = calc(*a)
        print(
            "stats",
            a[0][0].size(),
            a[1],
            [(x - y).abs().max().item() for x, y in zip(old, new)],
            flush=True,
        )
        for x, y in zip(old, new):
            torch.testing.assert_close(x, y, rtol=2e-4, atol=5e-5)
    print("OK")


with torch.npu.stream(torch.npu.Stream()):
    test()
