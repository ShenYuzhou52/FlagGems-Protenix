# 在昇腾上通过 FlagGems 调用 torch_npu

在已能运行 NPU 模型的环境中，将当前 checkout 的 `src` 加入 Python 的搜索路径。项目在 910C、CANN 9.0.0、PyTorch/torch_npu 2.10.0 和 FlagTree 0.6.1+ascend3.5 上验证。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

在每个训练或推理进程中，在首次运行模型之前启用一次。现有的张量和模型继续放在 NPU 上。

```python
import torch
import torch_npu
import flag_gems

flag_gems.enable_torch_npu()
```

这个入口接管 `aten::mm`、`aten::bmm`、`aten::mean`、`aten::sigmoid` 的默认重载。它先取出四个已注册的 `PrivateUse1` kernel 句柄，再注册转发实现，用原来的 dispatch key set 调用同一个句柄。PyTorch 继续负责自动求导。其余算子和重载沿用原分派，例如指定维度的 `mean.dim`。运行时仍需安装匹配的 torch_npu 和 CANN。

用新的 Python 进程切换模式；每个进程只选择一种注册方式。要核查命中，在第一次调用时传入 `record=True, path="/tmp/gems-native.log"`，搜索 `GEMS TORCH_NPU`。测速度时使用默认参数。下面的检查从同一份输入分别运行注册前后的前向和反向，并验证四个入口都被调用。

```bash
python -m pytest -q tests/test_torch_npu_native.py
```
