"""Exercise the PPU packed bias through the public triangle attention operator."""

from importlib import import_module

import pytest
import torch


@pytest.mark.triangle_attention
@pytest.mark.parametrize(
    ("length", "kind"),
    [(193, "full"), (245, "mixed"), (511, "compact"), (545, "mixed")],
)
def test_packed_bias_keeps_output_and_gradients(monkeypatch, length, kind):
    att = import_module("flag_gems.ops.triangle_attention")
    if not att._BF16_BIAS_PANELS:
        pytest.skip("Requires the T-Head packed bias configuration")
    torch.manual_seed(6321)
    shape = (1, 24, length, 3, 32)

    def random(shape, dtype):
        return torch.randn(shape, dtype=dtype, device="cuda")

    q, k, v, upstream = [random(shape, torch.bfloat16) for _ in range(4)]
    mask = random((1, 24, 1, 1, length), torch.float32)
    mask[..., ::17] = -256.0
    data = random((1, length, length, 3), torch.float32)
    if kind != "full":
        compact = data.to(torch.bfloat16).float()
        if kind == "mixed":
            compact[:, length // 3 :, length // 2 :] = data[
                :, length // 3 :, length // 2 :
            ]
        data = compact
    bias = data.permute(0, 3, 1, 2).unsqueeze(1)

    def evaluate(enabled):
        monkeypatch.setattr(att, "_BF16_BIAS_PANELS", enabled)
        with torch.no_grad():
            inference = att.triangle_attention(q, k, v, mask, bias, scale=32**-0.5)
        *inputs, delta = [x.detach().requires_grad_() for x in (q, k, v, bias)]
        forward = att.triangle_attention(*inputs, mask, delta, scale=32**-0.5)
        gradients = torch.autograd.grad(forward, (*inputs, delta), upstream)
        return (inference, forward.detach(), *gradients)

    old = evaluate(False)
    new = evaluate(True)
    for a, b in zip(old, new, strict=True):
        assert torch.equal(a, b)


@pytest.mark.triangle_attention
def test_bias_packing_roundtrip_and_layout():
    att = import_module("flag_gems.ops.triangle_attention")
    if not att._BF16_BIAS_PANELS:
        pytest.skip("Requires the T-Head packed bias configuration")
    from flag_gems.runtime.backend._thead.ops.triangle_bias import pack_if_applicable

    b, s, h = 2, 257, 3
    patterns = [
        0,
        -2147483648,
        0x7F800000,
        -8388608,
        0x7FC10000,
        1,
        -2147483647,
        0x7FA32145,
        0x7FC00001,
    ]
    seq = torch.arange(b * s * s * h, device="cuda").reshape(b, s, s, h)
    bits = torch.tensor(patterns, dtype=torch.int32, device="cuda")[seq % len(patterns)]
    bits[:, :32] = bits[:, :32] & -65536
    bias = bits.view(torch.float32).permute(0, 3, 1, 2).unsqueeze(1)
    assert pack_if_applicable(bias.contiguous(), 24, 32, 32) is None
    payload, flags, panels, summarized = pack_if_applicable(bias, 24, 32, 32)
    rows = b * h * panels
    tile_flags = flags[: rows * panels].bool()
    assert summarized
    assert torch.equal(
        flags[rows * panels :].bool(), ~tile_flags.view(rows, panels).any(1)
    )
    high = payload.view(torch.int16).view(-1, 2048)[:, :1024].int() << 16
    restored = torch.where(tile_flags[:, None], payload.view(-1, 1024), high)
    restored = restored.view(b, h, panels, panels, 32, 32).permute(0, 1, 2, 4, 3, 5)
    out = restored.reshape(b, h, panels * 32, panels * 32)[:, :, :s, :s]
    assert torch.equal(out.permute(0, 2, 3, 1), bits)
