# FlagGems-910C · Protenix

[模型补丁与部署](examples/protenix_910c/README.md) · [910C 算子指南](docs/ascend_910c.md) · [后端源码](src/flag_gems/runtime/backend/_ascend/) · [FlagGems 通用文档（中文）](README_cn.md) · [FlagGems overview (English)](README_en.md)

这个分支为 **Protenix 在昇腾 910C 上的 FP32 训练和推理**提供算子实现。配套启动器在每个工作进程中调用一次 `flag_gems.enable()`。标准算子通过 PyTorch ATen 分派，三角注意力通过模型补丁保留独立的掩码和偏置。全程使用 eager 模式，关闭计算图和 `torch.compile`。

**训练依赖可以从源码构建。** 完整推理还需要与当前环境匹配的 v20 运行库。仓库提供校验清单和安装脚本，模型权重、数据集和预编译运行库需另行准备。

## 实测结果

以下是 [`9c5de1adf` 完整回归版本](https://github.com/ShenYuzhou52/FlagGems-Protenix/commit/9c5de1adfc9179d753c85cd8fc3c959103bcab3b) 的结果。十例推理逐例达到相对 MFU 和设备任务接入率两项 80% 目标。

| 工作负载 | 910C 用时 | 相对 H100 的 MFU | FlagGems 设备任务接入率 |
|---|---:|---:|---:|
| Protenix v2 推理，十例合计 | 946.63 s | 96.04% | 87.83% |
| Tiny v0.5.0 训练，1UBQ 单卡稳态 | 350.54 ms/步 | 83.05% | 81.39% |

- **相对 MFU** = `(H100 耗时 × 67 TFLOP/s) ÷ (910C 耗时 × 对应卡实测 FP32 峰值)`。十例合计先分别对分子、分母求和，再相除。推理的相对 MFU 为 96.04%，910C 绝对矩阵 MFU 为 19.41%。
- **设备任务接入率** = `命中 FlagGems 自定义核的设备任务数 ÷ 全部设备任务数`。按设备轨迹统计，原生回退只计入分母。

<details>
<summary>查看十例明细、精度对照和测试条件</summary>

每例执行 10 次循环、200 步去噪，生成 5 个样本。预热一次后同步计时三次，取中位数。精度和设备轨迹另跑。FP32 测试关闭 HF32。

| 编号 | 910C 中位用时（s） | 相对 MFU | 任务接入率 |
|---|---:|---:|---:|
| G01 | 116.972 | 93.60% | 90.28% |
| G02 | 16.889 | 83.57% | 81.65% |
| G03 | 473.301 | 104.56% | 90.83% |
| G04 | 95.114 | 85.36% | 84.69% |
| R01 | 8.998 | 82.34% | 82.28% |
| T01 | 108.635 | 88.41% | 90.02% |
| T02 | 30.343 | 84.69% | 83.33% |
| T03 | 8.957 | 88.48% | 81.33% |
| T04 | 43.710 | 83.58% | 86.78% |
| T05 | 43.713 | 82.10% | 86.78% |

- **推理精度**。与上一版 910C 比较，50 份输出的落盘坐标、pLDDT 和 pTM 均一致。与 H100 归档比较，九例的最大对齐 RMSD 为 0.002600 Å。G03 的历史多序列比对（MSA）特征不同，原始 RMSD 最大为 1.083881 Å。统一 MSA 后单独复测为 0.00007028 Å，复测未计入性能数据。
- **训练精度**。使用 Adam、固定输入和噪声。两次独立的 100 步测试中，相对 H100 的 loss 和裁剪前梯度范数最大偏差分别为 0.000557% 和 0.496774%。尚未验证长程收敛或断点恢复后的逐位一致性。
- **训练计时**。每轮取第 3 至 100 步的中位数，再取三轮中位数。训练接入率来自独立采集的第 5 步，命中 17,284 / 21,237 个设备任务。十例推理合计命中 8,812,096 / 10,032,569 个任务。

</details>

[目录整理版 `8019d6e6b`](https://github.com/ShenYuzhou52/FlagGems-Protenix/commit/8019d6e6ba4dcedde0000da8ac1eff438a66755a) 在 910C 上复核了默认训练入口、矩阵乘前反向、编译缓存和跨窗口流水。跨窗口测试中，7 组输出与参考逐值一致，另 1 组超出预算，跳过双流候选。该版本尚未重跑完整训推回归。

## 快速开始

### 1. 获取两个同级仓库

在空的工作目录中执行。补丁对应指定的 Protenix v2.0.0 提交，请使用干净检出。命令只在新克隆的两个仓库中保留原始换行符，避免 Windows 自动转换换行符导致补丁无法应用。

```bash
set -e
git clone -c core.autocrlf=false --branch protenix https://github.com/ShenYuzhou52/FlagGems-Protenix.git FlagGems-910C
git clone -c core.autocrlf=false https://github.com/bytedance/Protenix.git Protenix
git -C Protenix checkout --detach 2475421477ab414b571149ad4a875c390ff8a35d
patch="$PWD/FlagGems-910C/examples/protenix_910c/protenix-v2.0.0.patch"
git -C Protenix apply --check "$patch"
git -C Protenix apply --index "$patch"
cd FlagGems-910C
```

没有 NPU 时也可以先检查注册规则、路径和缓存协议。

```bash
python -m unittest discover -s tests -p 'test_ascend_*.py'
(cd ../Protenix && python -m unittest discover -s tests -p test_flagos_training.py)
```

### 2. 加载源码环境

实测环境为 Linux、`Ascend910_9382`、CANN 9.0.0、Ascend Triton，以及配套的 PyTorch 和 torch_npu 2.10。先安装模型依赖、加载 CANN 环境，并让当前进程只看到已分配的一张 NPU。

从 `FlagGems-910C/` 根目录执行。自定义目录时，在 `source` 之前将 `PROTENIX_FLAGGEMS_ROOT` 和 `PROTENIX_MODEL_ROOT` 设为两个仓库的绝对路径。

```bash
export BASE_DEVICE=npu PROTENIX_COMMON_EAGER=1 TASK_QUEUE_ENABLE=1
export TORCH_COMPILE_DISABLE=1 PROTENIX_CUDA_GRAPH=0 PROTENIX_ASCEND_DENOISE_GRAPH=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source examples/protenix_910c/source_stack.sh
```

### 3. 选择训练或推理

下面两个入口使用独立的库目录，避免训练构建产物与推理归档互相覆盖。启动模型前按 Protenix 的要求配置数据和权重，把 `"$@"` 换成对应的训练或推理参数，或从 Bash 脚本传入参数。

**训练** · 默认由 `runner.flagos` 选择 `all`。日志中可检查 `Ascend 910C enable routes` 和 `FlagGems operator selection: all`。

```bash
cd "$PROTENIX_FLAGGEMS_ROOT"
export FLAG_GEMS_ASCEND_LIB_DIR="$HOME/.cache/flag_gems/910c/train"
unset PROTENIX_FLAGGEMS FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE
unset PROTENIX_EAGER_INFERENCE_MODE PROTENIX_TRIANGLE_TWO_BIAS
python tools/build_ascend_products.py --training
(cd "$PROTENIX_MODEL_ROOT" && python -m runner.flagos train "$@")
```

**推理** · 将 `V20_RUNTIME` 指向已解包的 v20 `src/flag_gems/runtime/` 目录。安装脚本按 [SHA-256 清单](src/flag_gems/runtime/backend/_ascend/native/v20.sha256.json) 校验归档。双偏置选项需要在导入模型前设置。

```bash
cd "$PROTENIX_FLAGGEMS_ROOT"
export FLAG_GEMS_ASCEND_LIB_DIR="$HOME/.cache/flag_gems/910c/infer"
python tools/stage_ascend.py "${V20_RUNTIME:?请先设置 v20 运行库目录}"
python tools/build_ascend_products.py
python tools/build_ascend_sdpa.py
export PROTENIX_FLAGGEMS=all FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE=1
export PROTENIX_TRIANGLE_TWO_BIAS=1 PROTENIX_EAGER_INFERENCE_MODE=1
(cd "$PROTENIX_MODEL_ROOT" && python -m runner.flagos infer "$@")
```

首次遇到新布局时会编译和选择计算核。请分开记录首次运行与预热后的耗时。默认注册会跳过缺少配套库的组，确认实际接入率需要采集设备轨迹。可选的去噪和 MSA 扩展见 [910C 算子指南](docs/ascend_910c.md)。

## 从一次模型调用读懂后端

```text
Protenix
  ├─ PyTorch ATen                   标准算子
  └─ protenix_triangle::attention   保留独立的掩码和偏置
          ↓
FlagGems  ·  runtime/backend/_ascend/
  ├─ registration.py               按设备、训练或推理模式选组
  ├─ ops/                          矩阵乘、归一化、向量运算和优化器更新
  ├─ fused/                        QKV 打包、三角注意力和跨窗口调度
  └─ native/                       AscendCL、C++ 调度和 Ascend C 核
          ↓
昇腾 910C  ·  Cube / Vector
```

| 想了解的实现 | 代码入口 |
|---|---|
| 标准 ATen 导出、默认分派和回退 | [ops/__init__.py](src/flag_gems/runtime/backend/_ascend/ops/__init__.py) · [registration.py](src/flag_gems/runtime/backend/_ascend/registration.py) |
| 三角注意力 QK、PV 的 FP32 选核 | [bmm_fp32.py](src/flag_gems/runtime/backend/_ascend/ops/bmm_fp32.py) · [gemm_utils.py](src/flag_gems/runtime/backend/_ascend/ops/gemm_utils.py) |
| 偏置复用、Softmax 和跨窗口流水 | [triangle_square.py](src/flag_gems/runtime/backend/_ascend/fused/triangle_square.py) · [window_loop.cpp](src/flag_gems/runtime/backend/_ascend/native/window_loop.cpp) · [triangle_pipe.cpp](src/flag_gems/runtime/backend/_ascend/native/triangle_pipe.cpp) |
| 去噪阶段的注意力和行归一化 | [denoise_sdpa.py](src/flag_gems/runtime/backend/_ascend/ops/denoise_sdpa.py) · [softmax_fp32.py](src/flag_gems/runtime/backend/_ascend/ops/softmax_fp32.py) · [row_norm.py](src/flag_gems/runtime/backend/_ascend/ops/row_norm.py) |
| 训练矩阵乘反向和批量参数更新 | [train_product.py](src/flag_gems/runtime/backend/_ascend/ops/train_product.py) · [foreach_updates.py](src/flag_gems/runtime/backend/_ascend/ops/foreach_updates.py) |
| 设备数值和性能检查 | [基础检查](tools/check_ascend_910c.py) · [专项脚本](tools/ascend/) |

### 三角注意力如何减少显存读写

沿窗口维分块后，Vector 核把同一头、同一行范围的偏置读入片上缓冲，供多个窗口复用。Cube 在调用流上执行 QK 和 PV，Vector 在另一条流上处理掩码、偏置和 Softmax。两个工作区交替使用，事件保证 PV 读完概率后才允许覆盖。分数和概率仍经全局内存传递。

双流候选按设备、布局和工作区预算选择。只有随机输入的输出逐值一致，且六轮交错计时至少五轮胜出、相对最快单流方案的中位耗时降低超过 3%，才会启用。完整判断见 [分块与选核代码](src/flag_gems/runtime/backend/_ascend/fused/triangle_square.py)。

![三角注意力分块前后的显存读写与片上偏置复用](docs/assets/triangle-locality-910c.svg)

## 项目来源与许可

本分支基于 [FlagGems](https://github.com/flagos-ai/FlagGems)，目录沿用 [T-Head 后端](src/flag_gems/runtime/backend/_thead/) 的组织方式。模型适配对应 [Protenix v2.0.0](https://github.com/bytedance/Protenix/tree/2475421477ab414b571149ad4a875c390ff8a35d)。FlagGems 代码遵循 [Apache License 2.0](LICENSE)。
