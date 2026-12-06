import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.mm


@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head ordered FP32")
@pytest.mark.parametrize(
    "m,k,n,tf32",
    [
        (56001, 256, 16, False),
        (225001, 16, 4, False),
        (23417, 23, 7, False),
        (131881, 16, 12, False),
        (23417, 23, 7, True),
        (131881, 16, 12, True),
    ],
)
@pytest.mark.parametrize("transpose", [True, False])
def test_strict_narrow_mm(m, k, n, tf32, transpose):
    generator = torch.Generator().manual_seed(11304)
    a = torch.randn(m, k, generator=generator).to(flag_gems.device)
    b = torch.randn((n, k) if transpose else (k, n), generator=generator).to(a.device)
    if transpose:
        b = b.T
    prev = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        with flag_gems.use_gems(), torch.no_grad():
            mods = [
                mod
                for mod in tuple(sys.modules.values())
                if str(getattr(mod, "__file__", "")).endswith(
                    "/_thead/ops/mm_fp32.py"
                )
                and hasattr(mod, "try_inline_split")
            ]
            assert mods
            with ExitStack() as off:
                for mod in mods:
                    off.enter_context(
                        patch.object(mod, "try_inline_split", return_value=None)
                    )
                ref = torch.mm(a, b)
            hits = []
            with ExitStack() as on:
                for mod in mods:

                    def observe(*args, fn=mod.try_inline_split):
                        result = fn(*args)
                        if result is not None:
                            hits.append(True)
                        return result

                    on.enter_context(patch.object(mod, "try_inline_split", observe))
                actual = torch.mm(a, b)
            assert hits and torch.equal(actual.view(torch.int32), ref.view(torch.int32))
            expect = a[:13].cpu().double() @ b.cpu().double()
            sample = actual[:13].cpu().double()
            if tf32:
                assert (sample - expect).norm() / expect.norm() < 0.002
            else:
                torch.testing.assert_close(sample, expect, rtol=1e-5, atol=1e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
