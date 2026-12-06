# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.conv2d,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU"),
]


@pytest.mark.parametrize("shape", [(2, 63, 17, 13, 19), (1, 128, 16, 21, 15)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_pointwise_channels_forward_backward(shape, with_bias):
    mod = import_module("flag_gems.runtime.backend._thead.ops.conv_pointwise")
    batch, ci, co, height, width = shape
    rng = torch.Generator(device=flag_gems.device).manual_seed(1813)

    def draw(*dims):
        return torch.randn(*dims, device=flag_gems.device, generator=rng)

    x = draw(batch, ci, height, width).requires_grad_()
    weight = draw(co, ci, 1, 1).requires_grad_()
    bias = draw(co).requires_grad_() if with_bias else None
    active = (x, weight, bias) if with_bias else (x, weight)
    upstream = draw(batch, co, height, width)
    with patch.object(mod, "try_pointwise", return_value=False):
        ref = flag_gems.conv2d(x, weight, bias)
        ref_grad = torch.autograd.grad(ref, active, upstream)
    launched = []
    impl = mod.try_pointwise

    def observe(*args):
        ok = impl(*args)
        launched.append(ok)
        return ok

    with patch.object(mod, "try_pointwise", observe):
        actual = flag_gems.conv2d(x, weight, bias)
        assert launched == [True]
        grads = torch.autograd.grad(actual, active, upstream)
    torch.testing.assert_close(actual, ref, rtol=2e-6, atol=3e-6)
    for result, want in zip(grads, ref_grad):
        torch.testing.assert_close(result, want, rtol=2e-6, atol=3e-6)


def test_pointwise_leaves_unsupported_layouts_to_general_convolution():
    mod = import_module("flag_gems.runtime.backend._thead.ops.conv_pointwise")
    x = torch.empty((2, 63, 13, 17), device=flag_gems.device)
    w = x.new_empty((17, 63, 1, 1))
    y = x.new_empty((2, 17, 13, 17))
    assert not mod.try_pointwise(x.to(memory_format=torch.channels_last), w, None, y)
    assert not mod.try_pointwise(x, w, x.new_empty(34)[::2], y)
    assert not mod.try_pointwise(x, x.new_empty((17, 63, 3, 3)), None, y)
