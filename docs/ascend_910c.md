# 昇腾 910C 后端

这个工作目录基于 FlagGems `protenix` 分支的 `d369ff6bdb`。新代码在 [`runtime/backend/_ascend`](../src/flag_gems/runtime/backend/_ascend) 内维护。历史 v20 快照保留原样，旧的 `build_mentor_eager.py` 仅用于复现历史目录。请勿用它重复修改本仓库。

## 从哪里读代码

```text
PyTorch ATen
  └─ FlagGems
     ├─ SpecOpRegistrar → _ascend/ops/__init__.py
     │                    └─ sigmoid、unfold_backward 等标准入口
     └─ only_enable → _ascend/registration.py
                     ├─ ops/       成组注册、按条件选择实现、原生回退
                     ├─ fused/     QKV 打包、三角注意力、双偏置归一化
                     └─ native/    C++ 调度、Ascend C 源码、运行库路径
```

[标准算子导出](../src/flag_gems/runtime/backend/_ascend/ops/__init__.py)沿用 T-Head 的厂商后端机制。通用 `ops/sigmoid.py` 和 `ops/unfold_backward.py` 保持学长原版。部署后，检查 `flag_gems.sigmoid`、`flag_gems.unfold_backward` 的实际来源应指向 `_ascend/ops/`。

[组合注册](../src/flag_gems/runtime/backend/_ascend/registration.py)保留既有选择项。未被消费的名称交回 FlagGems 通用注册器。按需导入本地扩展，普通算子不需要预装全部动态库。三角注意力仍使用模型定义的 `protenix_triangle::attention`，只有选择该组时才导入模型参考实现。该入口和成组的 C++ 覆写尚未迁移到普通 ATen 注册表。

| 旧配置或入口 | 后端文件 | 行为 |
|---|---|---|
| `sigmoid`、`unfold_backward` | `ops/sigmoid.py`、`ops/unfold_backward.py` | 标准后端导出，Sigmoid 保留原向量开关 |
| `scatter_add_` | `ops/scatter_dispatch.py`、`ops/scatter_rows.py` | 选择性注册共享行索引路径 |
| `ascend_shared_rows` | `ops/shared_rows.py` | 在 `aten::index.Tensor` 读取共享行索引，其他布局使用注册前的实现 |
| `protenix40_linear` | `ops/source_linear.py`、`ops/source_bmm.py`、`ops/source_gemm/` | 同时接管 BMM，移除重复的 `bmm` 选择项 |
| `protenix40_vector` | `ops/locality_vector.py`、`native/locality_vector_pressure_sampled.cpp` | 向量组含 Sigmoid，避免重复注册 |
| `protenix_ppu_row_norm` | `ops/row_norm.py`、`ops/row_norm_kernel.py` | 旧名称保留，实际调用 910C 实现 |
| `protenix_denoiser_softmax` | `ops/safe_softmax.py`、`ops/softmax_rows.py` | 安全 Softmax 的 C++ 分发与 Triton 核 |
| `protenix_triangle_attention`、`protenix_triangle_attention_cann`、`protenix_triangle_packed_qkv` | `fused/triangle_attention.py`、`fused/pack_qkv.py`、`fused/triangle_ascendc.py` | 三选一 |
| `protenix_foreach_norm` | `ops/foreach_norm.py` | 分组计算范数 |
| `protenix_batched_updates` 或 `protenix_adam_addcdiv`、`protenix_clip_mul` | `ops/foreach_updates.py` | C++ 与 Python 更新路径互斥 |

旧的内部路径如 `flag_gems.runtime.protenix_source_bmm` 已迁移到 `flag_gems.runtime.backend._ascend.ops.source_bmm`。使用旧私有导入的外部检查脚本需同步修改。公共调用保留 `flag_gems.only_enable(include=...)`。选择项名称和已注册设备核的统计口径与纯 Triton 覆盖率有区别。

## 910C 推理分块与整行读取

![三角注意力分块前后的显存读写和片上偏置复用](assets/triangle-locality-910c.svg)

图中展示两个层次的复用。[窗口执行器](../src/flag_gems/runtime/backend/_ascend/fused/triangle_attention.py)在显存里为当前块分配分数缓冲区，归一化将概率写回同一位置，乘 V 后下一块即可复用。以 600 个窗口、8 个头、长度 600、头宽 32 的 FP32 输入为例，每块取 11 个窗口，单份分数缓冲区从 6.44 GiB 降至 120.85 MiB。

[Ascend C 归一化核](../src/flag_gems/runtime/backend/_ascend/native/triangle_locality.cpp)在片上按头和查询行分配任务。图中一个任务固定一个头的 6 行，一次读入对应的偏置，依次处理 11 个窗口各自的分数与掩码。每个查询仍对完整的 600 个键归一化。块长和行数随输入布局及可用空间计算。

三角注意力沿用 `protenix_triangle_packed_qkv`。打包成功后，8 头、每头 32 通道的 FP32 推理可以沿独立窗口分块。每块顺序执行 QK、双偏置归一化和 PV，直接写入最终输出。所有键参与同一行的 Softmax，临时分数矩阵最多占 122 MiB。这个上限仅指分块路径的分数矩阵，不含 QKV 和输出。块长由宽度、对齐及每个窗口占用的字节数决定，最多 22 个窗口。块长不足 8、尾块只有 1–4 个窗口或布局不支持时沿用原路径。

可在 `only_enable` 的列表中追加 `ascend_shared_rows`。该选择项只加速无梯度的连续 FP32 三维输入 `x[:, ids]`。原生索引在紧凑的行号表上处理负索引和边界，Triton 按行连续读取特征。两者在当前流内执行。普通的 `index` 注册方式保持不变。此路线不缓存用户的索引数据。

本轮测量使用以下选择项。模型使用 FP32 eager，关闭 graph、torch.compile、HF32 和设备专用条件缓存。训练选择项不变。

```sh
export PROTENIX_TRIANGLE_TWO_BIAS=1
export FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE=1
export FLAG_GEMS_ASCEND_SIGMOID_VECTOR_FP32=1
export PROTENIX_FLAGGEMS=mm,bmm,mean,scatter_add_,protenix_triangle_packed_qkv,protenix_denoiser_softmax,protenix_ppu_row_norm,protenix40_linear,protenix40_vector,ascend_shared_rows
```

### 三角注意力矩阵乘选核

在上述 `protenix_triangle_packed_qkv` 组合上启用

```sh
export FLAG_GEMS_ASCEND_TRIANGLE_BMM=auto
```

未设置该变量时沿用原生 QK 和 PV。自动模式使用同一 910C 后端的 `general_bmm_queue.so`、CANN 静态编译工具和 Triton。只影响无梯度 FP32 三角注意力，不全局替换 `aten::matmul`。首次遇到新布局需要编译并同步测速，适合重复推理。该过程要求 eager 模式，不能在捕图期间执行。

- [矩阵乘](../src/flag_gems/runtime/backend/_ascend/ops/triangle_bmm.py)按设备、窗口数、头数、查询行数、头宽和补齐宽度缓存执行函数。输入必须是对齐的连续打包结果。QK 直接读转置步长，PV 读取概率矩阵。两次乘法都使用调用方的输出空间。对超出临时存储预算或不符合布局要求的输入保留原路径。
- 首次用独立随机数生成器构造相同布局的 FP32 输入，分别比较原生、CANN 源码静态核、两种 Triton 分块。与原生输出逐值一致、六轮交错计时中至少五轮胜出且耗时中位数降低超过 2% 才进入候选。主块和尾块独立选择。缓存不保留模型输入或输出，重新启动进程会重新测速。
- [单块核](../src/flag_gems/runtime/backend/_ascend/fused/triangle_direct.py)对一个 128 行块内能容纳的交错布局直接读 Q/K/V。另测含打包和归一化的完整注意力段，达到相同标准才省略打包。头宽支持 32 和 48。选择不依赖输入文件名、测例编号或模型张量内容。
- 设备轨迹中的 `_triangle_bmm_fp32`、`_triangle_direct_qk`、`_triangle_direct_pv` 属于 Triton。`gems_src_bmm_v2_*` 是 FlagGems 从 CANN 源码生成的静态核。原生 ACLNN 回退单独统计。日志中的打包选核为中间结果，出现 `direct=True` 时以直接读取路径为准。

## 运行库和复现

[源码和校验表](../src/flag_gems/runtime/backend/_ascend/native)随代码保存。六份源文件取自 `generic-runtime-v20/source`，训练扩展取自 `train-foreach-cpp.tgz`。向量设备源码取自 `generic-runtime-v6/source/locality_vector.cpp`，其配套的 `locality_vector.o` 与 v20 文件 SHA-256 相同。未重新编译这些库。

本地源码版的八个文件位于 `native/lib/`，Git 忽略该目录。重新检出后，在仓库根目录可从同级工作区的归档恢复。脚本先校验所有选定文件的 SHA-256，拒绝覆盖不同内容的文件。仅使用推理库时可以省略训练归档参数。

```powershell
$archive = "../outputs/protenix-cases-1204/mentor-d369ff6bdb"
$runtime = "$archive/triangle-910c/coverage60/shape-general-v20/src/flag_gems/runtime"
python tools/stage_ascend.py $runtime --training-library "$archive/train-foreach-cpp.tgz"
```

原始二进制面向 Linux、Ascend910_9382、CANN 9.0.0 和归档对应的 Torch / torch_npu 2.10 ABI。安装 wheel 或改用重新编译的库时，设置 `FLAG_GEMS_ASCEND_LIB_DIR` 指向兼容文件所在目录。此变量优先于源码目录。校验表只适用于原始归档。

## 可选的去噪注意力路径

在上述 Linux 环境中先恢复归档库，再用当前 Torch、torch_npu 和 Ascend Triton 编译扩展。该扩展复用原安全 Softmax 的双指针启动代码，独立生成 `denoise_sdpa_host.so`。它不在 v20 校验表中。

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export BASE_DEVICE=npu TORCH_COMPILE_DISABLE=1
python tools/build_ascend_sdpa.py
python tools/check_ascend_sdpa.py
```

在已有推理选择中同时包含 `protenix_denoiser_softmax` 和 `ascend_unit_sdpa`。后者在 ATen 的两个 NPU 分派键上接管 `scaled_dot_product_attention`。仅处理无梯度、FP32、显式 `scale=1`、无 dropout、非因果、无 GQA 的稠密输入，键长度上限为 512。内层矩阵乘沿用后端实际分派。

- 连续三维、头宽 32、同形状偏置时，Triton 在新生成的分数缓冲区中合并偏置和安全 Softmax。全屏蔽行输出零。非对齐缓冲区使用已有偏置和 Softmax 路径。
- 头宽 48 的四维自注意力支持连续 Q、按序列交错的 K/V 和跨批广播的头维连续偏置。跳过单位缩放，沿用原生偏置加法和 FlagGems 安全 Softmax。
- 不满足分派条件时调用注册前的 SDPA。训练不选择该组。去掉 `ascend_unit_sdpa` 可恢复原有推理路径。

本轮推理还在进程启动前配置 `TASK_QUEUE_ENABLE=2` 和 `PROTENIX_EAGER_INFERENCE_MODE=1`。前者由 torch_npu 读取，后者使配套 Protenix 的 `InferenceRunner.predict` 使用 `torch.inference_mode()`。如果下游需要在梯度计算中复用推理张量，请关闭后者。两项都独立于注意力分派。模型侧不启用 graph、torch.compile 或条件缓存。

## 验证

在仓库根目录运行以下检查。注册测试使用模拟模块，验证选择项、冲突、缺库行为和向通用注册器传递的名称。

```sh
python tests/test_ascend_registration.py
python tools/ci_checks/check_init_exports.py
```

在已经分配独占设备并配置好 910C 环境的 Linux 进程中，从本仓库的 `src` 导入。现有 Protenix 运行器使用 `PROTENIX_FLAGGEMS_ROOT` 和 `PROTENIX_FLAGGEMS_STACK` 选择源码，保留原有算子列表。下方独立的算子检查不依赖模型权重。

```sh
export PROTENIX_FLAGGEMS_ROOT="$PWD"
export PROTENIX_FLAGGEMS_STACK=source
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python tools/check_ascend_910c.py
python tools/check_ascend_inference.py
python tools/check_triangle_bmm.py
```

设备检查核对标准导出来源，并将 Sigmoid、Unfold 反向、LayerNorm 和 Safe Softmax 的输出与 CPU 参考比较。数值通过仍需结合设备轨迹判断实际命中情况。历史 v20 的计时、精度和覆盖率不能直接当作本目录的实测结果。

`check_ascend_inference.py` 在非默认流上检查整行索引、负索引、重复索引及回退，逐值比较四种宽度下的分块和整块注意力，打印同步计时。整块对照需要能容纳完整的 FP32 分数矩阵。

`check_triangle_bmm.py` 在非默认流上验证打包、补齐、交错读取、候选输出和缓存复用，核对选核前后的设备随机状态，并列出各实现的热态调用时间与最大绝对误差。
