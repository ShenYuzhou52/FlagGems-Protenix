import pytest
import torch


@pytest.mark.parametrize("n,channels", [(7, 13), (76, 128)])
@pytest.mark.parametrize("transposed_grad", [False, True])
def test_triangle_gate_layout(n, channels, transposed_grad):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend")
    from flag_gems.runtime.backend._ascend.fused.triangle_gate_layout import triangle_gate_layout

    generator = torch.Generator().manual_seed(76128)
    def tensor(shape):
        return torch.randn(shape, generator=generator).to("npu")

    gate = tensor((n, n, channels)).requires_grad_()
    value = tensor(gate.shape).requires_grad_()
    mask = tensor((n, n, 1))
    expected = ((mask * gate) * value).permute(2, 0, 1)
    actual = triangle_gate_layout(gate, value, mask)
    assert actual.is_contiguous()
    upstream = tensor(actual.shape)
    if transposed_grad:
        upstream = upstream.transpose(1, 2)
    ref = torch.autograd.grad(expected, (gate, value), upstream)
    got = torch.autograd.grad(actual, (gate, value), upstream)
    for x, y in zip((expected, *ref), (actual, *got)):
        torch.testing.assert_close(x.cpu(), y.cpu(), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("wide", [False, True])
def test_pack_unmasked_pair(wide):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend")
    from flag_gems.runtime.backend._ascend.fused.triangle_gate_layout import pack_unmasked_pair

    generator = torch.Generator().manual_seed(12876)
    with torch.no_grad():
        if wide:
            projected = torch.randn((76, 76, 640), generator=generator).to("npu")
            ga, gb, _, va, vb = projected.split(128, dim=-1)
            inputs = [ga, va, gb, vb]
        else:
            inputs = [torch.randn((76, 76, 128), generator=generator).to("npu") for _ in range(4)]
        a, b = pack_unmasked_pair(*inputs)
        for packed, gate, value in ((a, *inputs[:2]), (b, *inputs[2:])):
            assert packed.is_contiguous()
            torch.testing.assert_close(packed.cpu(), (gate * value).permute(2, 0, 1).cpu(), rtol=0, atol=0)
