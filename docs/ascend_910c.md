# 昇腾 910C 后端

这个工作目录基于 FlagGems `protenix` 分支的 `d369ff6bdb`。新代码在 [`runtime/backend/_ascend`](../src/flag_gems/runtime/backend/_ascend) 内维护。历史 v20 快照保留原样，旧的 `build_mentor_eager.py` 仅用于复现历史目录。请勿用它重复修改本仓库。

## 仓库布局与路径约定

从干净检出开始，请先按[模型补丁和启动说明](../examples/protenix_910c/README.md)准备同级目录。训练与推理共用一份源码。自定义目录时设置 `PROTENIX_FLAGGEMS_ROOT` 和 `PROTENIX_MODEL_ROOT`，两者都指向仓库根目录。前者下的 `src/` 才是 Python 搜索路径。

```text
workspace/
├── Protenix/                           runner/flagos.py → protenix/utils/flaggems.py
└── FlagGems-910C/
    ├── examples/protenix_910c/          模型补丁、环境与启动脚本
    ├── src/flag_gems/runtime/backend/
    │   ├── _thead/                      真武 PPU 参考实现
    │   └── _ascend/                     昇腾 910C 实现
    │       ├── registration.py          选择、排除和注册
    │       ├── ops/                     ATen 算子和 FP32 专用核
    │       ├── fused/                   跨算子融合和窗口调度
    │       └── native/                  AscendCL、C++、Ascend C、lib/
    ├── tools/                           构建、归档恢复和设备入口检查
    │   └── ascend/                      专项数值和性能检查
    └── tests/                           无卡注册、路径和编译缓存测试
```

| 计算环节 | 真武 `_thead/` | 昇腾 `_ascend/` |
|---|---|---|
| 标准 BMM 导出 | `ops/bmm.py` | `ops/bmm.py` |
| FP32 BMM | `ops/bmm_fp32.py` | [ops/bmm_fp32.py](../src/flag_gems/runtime/backend/_ascend/ops/bmm_fp32.py) 负责三角 QK、PV 选核，通用静态编译入口在 `ops/source_bmm.py` |
| GEMM 公共逻辑 | `ops/gemm_utils.py` | [ops/gemm_utils.py](../src/flag_gems/runtime/backend/_ascend/ops/gemm_utils.py) 管理 Linear、BMM 的编译、文件锁、缓存和校验 |
| FP32 Softmax | `ops/softmax_fp32.py` | [ops/softmax_fp32.py](../src/flag_gems/runtime/backend/_ascend/ops/softmax_fp32.py) 提供行核，由 `ops/safe_softmax.py` 调用 |
| 三角偏置和注意力 | `ops/triangle_bias.py` | `fused/triangle_attention.py` 调度双偏置、打包、分块和窗口流水，设备端在 `native/triangle_pipe.cpp` |

两个后端采用相同的标准算子目录和命名。910C 的跨窗口调度、AscendCL 加载与 CANN 编译仍由昇腾后端管理。公共入口保持 `flag_gems.enable()` 和 `flag_gems.only_enable()`。旧私有导入 `ops.triangle_bmm`、`ops.softmax_rows`、`ops.acl_loader` 分别改为 `ops.bmm_fp32`、`ops.softmax_fp32`、`native.acl_loader`。原 `tools/check_*.py` 专项脚本移到 `tools/ascend/`，总入口 `tools/check_ascend_910c.py` 保持原位。

## 一次启用 Protenix 的 910C 算子

在当前 Protenix 启动器中，910C 源码模式的 common eager 训练默认由每个 worker 调用一次 `flag_gems.enable()`。显式传入算子清单时仍调用 `only_enable`。独立程序可在选定 NPU、导入 Protenix 训练器后直接调用同一 API。两种方式择一。

```sh
# 从 FlagGems-910C 根目录配置现有启动器
export BASE_DEVICE=npu PROTENIX_FLAGGEMS_STACK=source
export PROTENIX_FLAGGEMS_ROOT="$PWD"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PROTENIX_COMMON_EAGER=1
export TORCH_COMPILE_DISABLE=1 PROTENIX_CUDA_GRAPH=0 PROTENIX_ASCEND_DENOISE_GRAPH=0
export TASK_QUEUE_ENABLE=1
# 纯训练部署可直接从干净检出编译，无需恢复 v20 归档
python tools/build_ascend_products.py --training
```

在同一环境中进入 Protenix 根目录，使用 `python -m runner.flagos train` 和常规训练参数。默认训练不设置 `PROTENIX_FLAGGEMS`、`FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE`、`PROTENIX_EAGER_INFERENCE_MODE` 或 `PROTENIX_TRIANGLE_TWO_BIAS`。旧容器启动脚本若预先注入 `torch_npu`，请先清除该覆盖。训练构建输出至 `native/lib`，或输出至显式指定的 `FLAG_GEMS_ASCEND_LIB_DIR`。训练向量库同时导出通用接口，干净构建时 `locality_vector_host.so` 指向该库。仅训练构建不包含推理专用库。推理仍需下文完整安装，并在导入三角层之前设置 `PROTENIX_FLAGGEMS=all PROTENIX_TRIANGLE_TWO_BIAS=1`。

- **生效范围**。设备名为 `Ascend910_9382`，且进程已导入 `protenix` 或设置了 `PROTENIX_COMMON_EAGER=1`，`enable()` 才启用下面的专用组合。其他进程保留原有注册行为。在该组合中，`all` 表示后端针对 Protenix 选择的算子集合。通用注册器只接收剩余的标准入口，避免重复覆盖。
- **推理**。注册矩阵乘、均值、散射、共享行索引、线性层和 BMM、向量组、行归一化、安全 Softmax、去噪 SDPA。检测到 `protenix_triangle::attention` 时再启用打包 QKV 和 QK、PV 自动选核。标准 ATen 接口看不到分开传入的 mask 和 bias，三角融合继续使用模型已有的双偏置接口。未定义该接口时保留模型原有路径。
- **训练**。注册 `unfold_backward`、分组范数和批量参数更新。旧启动脚本可用 `FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE=1` 只装推理组，设为 `0` 只装训练组。未设置时，若 `runner.train` 或 `__main__` 暴露 `AF3Trainer`，且未启用 eager 推理标志或双偏置算子，默认在训练组上增加向量、线性及 BMM 组。有配套库时还接管 FP32 `matmul` 及其一阶反向。完整编译后，训练扩展还接入独立 `mm`、保存统计量的 LayerNorm、Sigmoid 反向和跨步向量运算。推理 Softmax 和散射保留原实现。其余未标记进程仍尝试注册两组。只通过 `torch.is_grad_enabled()` 无法在初始化时判断进程用途。混合进程可显式选组，复现 D4 单用途进程时保留原分组设置。
- **回退和验证**。缺少某组的二进制文件时跳过该组并记录警告。排除某组的成员（例如 `flag_gems.enable(unused=["bmm"])`）会跳过整个对应组。显式的 `only_enable` 继续严格检查依赖，适合消融。先检查 INFO 日志中的 `Ascend 910C enable routes`，再用设备轨迹核对实际命中的核。注册成功本身不能说明接入率。

## 从哪里读代码

```text
PyTorch ATen
  └─ FlagGems
     ├─ SpecOpRegistrar → _ascend/ops/__init__.py
     │                    └─ sigmoid、unfold_backward 等标准入口
     └─ enable / only_enable → _ascend/registration.py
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
| `protenix_denoiser_softmax` | `ops/safe_softmax.py`、`ops/softmax_fp32.py` | 安全 Softmax 的 C++ 分发与 Triton 核 |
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

以下为旧版 `only_enable` 分块实验的选择项。模型使用 FP32 eager，关闭 graph、torch.compile、HF32 和设备专用条件缓存。训练选择项不变。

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

显式 `only_enable` 未设置该变量时沿用原生 QK 和 PV。新 `enable()` 的三角组默认自动选核，显式设置 `FLAG_GEMS_ASCEND_TRIANGLE_BMM=native` 可关闭选核。自动模式使用同一 910C 后端的 `general_bmm_queue.so`、CANN 静态编译工具和 Triton。只影响无梯度 FP32 三角注意力，不全局替换 `aten::matmul`。首次遇到新布局需要编译并同步测速，适合重复推理。该过程要求 eager 模式，不能在捕图期间执行。

- [矩阵乘](../src/flag_gems/runtime/backend/_ascend/ops/bmm_fp32.py)按设备、窗口数、头数、查询行数、头宽和补齐宽度缓存执行函数。输入必须是对齐的连续打包结果。QK 直接读转置步长，PV 读取概率矩阵。两次乘法都使用调用方的输出空间。对超出临时存储预算或不符合布局要求的输入保留原路径。
- 首次用独立随机数生成器构造相同布局的 FP32 输入，分别比较原生、CANN 源码静态核、两种 Triton 分块。与原生输出逐值一致、六轮交错计时中至少五轮胜出且耗时中位数降低超过 2% 才进入候选。主块和尾块独立选择。缓存不保留模型输入或输出，重新启动进程会重新测速。
- [单块核](../src/flag_gems/runtime/backend/_ascend/fused/triangle_direct.py)对一个 128 行块内能容纳的交错布局直接读 Q/K/V。另测含打包和归一化的完整注意力段，达到相同标准才省略打包。头宽支持 32 和 48。选择不依赖输入文件名、测例编号或模型张量内容。
- 设备轨迹中的 `_triangle_bmm_fp32`、`_triangle_direct_qk`、`_triangle_direct_pv` 属于 Triton。`gems_src_bmm_v2_*` 是 FlagGems 从 CANN 源码生成的静态核。原生 ACLNN 回退单独统计。日志中的打包选核为中间结果，出现 `direct=True` 时以直接读取路径为准。

### 长序列的双轴对齐和选核

长序列建议在启动进程前设置 `TASK_QUEUE_ENABLE=1`。模式 2 下，若原路径没有分块且校验需要至少 1 GiB 分数缓冲区，直接保留原路径。实测模式 2 在大工作区下可能预热成功而后续迭代显存不足。

当启用三角矩阵乘自动选核时，[对齐路径](../src/flag_gems/runtime/backend/_ascend/fused/triangle_square.py)为多窗口、8 头、头宽 32 的 FP32 推理增加一个候选。旧分块路径及其 QK、PV 选核继续作为对照。两条路径按同一顺序计算 QK、加 mask、加共享偏置、整行 Softmax、PV。

- [打包核](../src/flag_gems/runtime/backend/_ascend/fused/pack_qkv.py)在原有一次搬运中把 Q、K、V 的行数同时向上补齐到 128 的倍数。新增向量填零，额外键的 mask 设为负无穷，额外偏置填零。新查询行独立计算，PV 后裁掉并返回连续输出。原有打包默认仍保留真实 Q 行数。
- 长度在 192 至 1536、至少 64 个窗口时才考虑对齐。长度小于 512 时每轴最多补 25%，按 128 对齐超过预算时再尝试按 64 对齐。其余长度最多补 20%。根据 112 MiB 分数缓存预算求块长。至少分得两个窗口，每个打包张量上限为 640 MiB，整块校验分数矩阵上限为 4 GiB。这些上限分别约束单个张量，不代表总显存。
- 首次在对应设备上用私有随机数生成器构造相同布局，要求完整输出与原路径逐值一致。再交错计时六轮，包含打包、偏置整理、矩阵乘、片上偏置复用、裁剪和输出整理。至少五轮更快且中位时间节省超过 3% 才启用。未通过时保留原路径。按设备和张量形状缓存选择，不保留模型输入或调优缓冲区。使用大块完整参考矩阵校验后，首次选核结束会释放空闲显存缓存。
- 日志 `Square tile` 记录实测决定。`previous` 保留原始分块，`candidate` 使用双轴对齐和原生矩阵乘，`queued` 由 [C++ 循环](../src/flag_gems/runtime/backend/_ascend/native/window_loop.cpp)在当前流依次提交静态 QK、AscendC 归一化、静态 PV。完整块和尾块各自编译，循环复用同一份分数缓冲区。只有最后一种的两个静态乘法计入 `gems_src_bmm_v2_`。命中数会受窗口块长影响，需结合设备时间和端到端耗时解释。

### 对齐窗口内的向量流水

[窗口调度](../src/flag_gems/runtime/backend/_ascend/native/window_loop.cpp)沿用 FP32 QK 和 PV 核。中间的[归一化核](../src/flag_gems/runtime/backend/_ascend/native/triangle_pipe.cpp)只处理真实查询行，仍在完整的补齐键宽上计算。每个头的一组查询行加载一次偏置，保留在 UB 中，最多供 16 个窗口共享。输入队列先搬入下一个窗口的分数和掩码，向量指令对当前窗口先加掩码、再加偏置、最后做 Softmax，输出队列将概率写回原分数区。最后一轮只排空队列。

```text
QK → 当前窗口块的显存分数区
        ↓ MTE2 读下一窗口的分数和掩码
    双缓冲输入 → Vector 加掩码、加共享偏置、整行 Softmax
        ↑                          ↓
    UB 中的偏置块                 双缓冲输出
                                   ↓ MTE3 写回同一显存分数区
                                  PV → 裁掉补齐的查询行
```

按每块最多 6144 个 FP32 分数选择行数。输入、输出各有两块，偏置用一块，另有两行掩码及 32 KiB 计算空间。在 1536 列上界内，这些缓冲区合计不超过 168 KiB。对齐的键宽是 64 的倍数，可用连续搬运。只跳过最终被裁掉的查询，PV 逐行计算，不会把这些行混入真实输出。QK、归一化与 PV 仍有流内依赖，分数区仍在显存，不能据此推断矩阵乘和向量单元同时运行。

安装后重新执行 `python tools/build_ascend_products.py`，构建 `triangle_pipe.o` 和带新入口的 `window_loop.so`。缺少新产物时保留原有候选。首次遇到一种布局时，使用独立随机输入，只有完整输出逐值一致的候选才进入计时。新候选还需比下一个可用方案快至少 2%，并在六轮中赢下至少五轮。选择只缓存执行计划，日志显示 `selected=pipeline` 时，需结合轨迹中的 `gems_triangle_pipe_0` 核对实际命中。

`TASK_QUEUE_ENABLE=1 python tools/ascend/check_triangle_pipeline.py` 可在非默认流上对比旧版与新版本。检查有限掩码、负无穷掩码、交错偏置、尾块、输出一致性以及完整注意力段的十轮交错耗时。

### 训练矩阵乘和梯度布局

[训练分派器](../src/flag_gems/runtime/backend/_ascend/native/train_product.cpp)只注册 PrivateUse1，保留 PyTorch 的自动微分记录。排除 `matmul` 或 `matmul_backward` 即跳过整组。前向 AD、非 FP32、不支持的布局和编译失败的描述符走原分派。一阶反向根据梯度掩码只计算所需的输出。

- 输入前缀展平为行，末维作为归约轴。线性层使用转置权重时，直接按参数存储顺序计算 `dYᵀ X`，用转置步长把结果返回给自动微分，减少梯度累积前的布局复制。
- [Triton 批量乘](../src/flag_gems/runtime/backend/_ascend/ops/head_product.py)由批次、头、行列的真实步长计算地址。梯度用交换步长表达转置。只处理无批次广播的三维或四维稠密布局，每个张量最多 48 Mi 个元素，最窄矩阵轴为 16 至 64。禁用 TF32。当前热路径使用 Ascend Triton 3.5 的三个指针参数，仅接受无需工作区和同步锁的混合核。
- 向量组对有梯度的非原位加、减、乘及保留布局的克隆开放。原位运算仍使用原有梯度保护。自动微分的回调与设备二进制和注册一起释放。

### 保留五维格式的三维注意力视图

五维输入沿批次和头维展平为三维时，可以继续带有 `ACL_FORMAT_NCDHW` 标记。该标记对应未分块的基础格式。批量乘使用三维视图的实际形状与步长，在满足原先对齐、设备和稠密无重叠条件时接受这种布局。推理向量组也接受这一布局。保留分块存储、其他数据类型和不满足约束的输入原有回退。

### 训练扩展和跨步读取

默认 `flag_gems.enable()` 在识别出训练器、矩阵乘与向量组均可用时追加 `ascend_train_extensions`。排除 `mm`、`sigmoid_backward`、`layer_norm` 或 `native_layer_norm` 会一并关闭该扩展。推理与训练都可接入 `matmul`，推理的独立 `mm` 沿用已有注册。

- [行运算](../src/flag_gems/runtime/backend/_ascend/ops/strided_rows.py)根据最多五维的真实步长读取交错输入，无需预先转置。推理一般使用末轴连续的输入，另有受布局和别名检查保护的偏置累加与切片写入。训练支持有限广播，根据最内层步长缩小每块行数。跨度、类型、布局或 Triton 启动参数不满足要求时回退。
- 对连续的 FP32 输入，训练 LayerNorm 逐行求均值和方差，保存均值与标准差倒数。一阶反向按行重建标准化值，直接写入输入梯度。各核心独立累加权重和偏置梯度，第二个核按列归约，避免跨核原子累加。Softmax 反向在片上完成梯度与概率的行内点积。SiLU 和 Sigmoid 反向直接计算导数与上游梯度的乘积。形状、输出掩码或梯度模式不满足时回退。
- 在项目训练回归中使用 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`TASK_QUEUE_ENABLE=1`。同时启用 Protenix 侧的数据分组、置换批处理和显存缓存复用。线程设置由训练启动器传入，FlagGems 不修改全局线程数。共享机器上可通过 torch_npu 的 CPU_AFFINITY_CONF 为训练进程指定可用的 CPU 核范围。本轮单卡容器只看到一个逻辑设备，按宿主机拓扑划出同一 NUMA 节点的一段核。换机需重新选择可用范围。
- 更新后请重新执行 `python tools/build_ascend_products.py`。已安装的旧动态库可能没有扩展符号。性能和接入率须用实际设备任务和单独的端到端计时验证。

### 训练列表算子和向量流水

[训练归约](../src/flag_gems/runtime/backend/_ascend/ops/train_reduce.py)同时处理按列求和、分块转置、转置后乘和分段 L2 范数。常见的等长小梯度仍沿用分组范数。剩下的连续 FP32 梯度足够多时，每个张量按 2048 元素分段求平方和，最后对各核部分和归约并开方。

[批量更新](../src/flag_gems/runtime/backend/_ascend/native/gradient_lists.h)在原有 ATen 列表入口处理裁剪、权重衰减、矩估计、开方、分母缩放、加 epsilon 和参数更新。仅在无梯度模式处理 256 至 4096 项的同设备连续 FP32 列表。先检查所有布局、读写区间和标量，任一项不匹配时整批回退。裁剪系数留在设备上。每次调用提交一个队列命令，在当前流中按张量启动计算核。未合并 Adam 算法步骤，未调整优化器超参数。

这会改变原生分组更新的任务粒度。用设备轨迹统计实际接入率时，需同时给出自定义任务数、总数、耗时占比及去掉列表更新后的占比。单独计时比较完整训练步骤，避免用发核数量推断速度。

[向量预取](../src/flag_gems/runtime/backend/_ascend/native/prefetch_vector.cpp)在单流内按 4096 个 FP32 元素分块，双缓冲在计算前发出下一块的读取，队列依赖负责读后使用和写完再复用。对满足对齐条件的等长张量，训练使用 64 Ki 至 8 Mi 个元素，推理扩展到 32 Mi 个元素。覆盖单位系数加法、乘法、SiLU、Sigmoid 和复制。广播与其他大小仍走原来的向量实现。计时能比较方案开销，确认具体指令并发度还需要流水线计数器。

推理的交错注意力偏置通过 [Triton 行核](../src/flag_gems/runtime/backend/_ascend/ops/strided_rows.py)成块读取，片上交换头和键维，跨样本复用同一偏置块，再写回连续分数。按设备、数据类型、步长和缓冲区大小选路。此处沿用 eager 执行。切片复制在首次编译时也使用按目标行距分配的试跑缓冲区，避免把带间距的输出写入仅按元素数分配的连续张量。

## 运行库和复现

[源码和校验表](../src/flag_gems/runtime/backend/_ascend/native)随代码保存。六份源文件取自 `generic-runtime-v20/source`，训练扩展取自 `train-foreach-cpp.tgz`。向量设备源码取自 `generic-runtime-v6/source/locality_vector.cpp`，其配套的 `locality_vector.o` 与 v20 文件 SHA-256 相同。未重新编译这些库。

本地源码版的八个文件位于 `native/lib/`，Git 忽略该目录。重新检出后，在仓库根目录可从同级工作区的归档恢复。脚本先校验所有选定文件的 SHA-256，拒绝覆盖不同内容的文件。仅使用推理库时可以省略训练归档参数。

```powershell
$archive = "../outputs/protenix-cases-1204/mentor-d369ff6bdb"
$runtime = "$archive/triangle-910c/coverage60/shape-general-v20/src/flag_gems/runtime"
python tools/stage_ascend.py $runtime --training-library "$archive/train-foreach-cpp.tgz"
```

原始二进制面向 Linux、Ascend910_9382、CANN 9.0.0 和归档对应的 Torch / torch_npu 2.10 ABI。安装 wheel 或改用重新编译的库时，设置 `FLAG_GEMS_ASCEND_LIB_DIR` 指向兼容文件所在目录。构建、归档恢复和运行时查找均优先使用该变量。归档恢复时显式传入的 `--destination` 优先级最高。校验表只适用于原始归档。

## 可选的去噪注意力路径

在上述 Linux 环境中先恢复归档库，再用当前 Torch、torch_npu 和 Ascend Triton 编译扩展。该扩展复用原安全 Softmax 的双指针启动代码，独立生成 `denoise_sdpa_host.so`。它不在 v20 校验表中。

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export BASE_DEVICE=npu TORCH_COMPILE_DISABLE=1
python tools/build_ascend_sdpa.py
python tools/ascend/check_ascend_sdpa.py
```

在已有推理选择中同时包含 `protenix_denoiser_softmax` 和 `ascend_unit_sdpa`。后者在 ATen 的两个 NPU 分派键上接管 `scaled_dot_product_attention`。仅处理无梯度、FP32、显式 `scale=1`、无 dropout、非因果、无 GQA 的稠密输入，键长度上限为 512。内层矩阵乘沿用后端实际分派。

- 连续三维、头宽 32、同形状偏置时，Triton 在新生成的分数缓冲区中合并偏置和安全 Softmax。全屏蔽行输出零。非对齐缓冲区使用已有偏置和 Softmax 路径。
- 头宽 48 的四维自注意力支持连续 Q、按序列交错的 K/V 和跨批广播的头维连续偏置。跳过单位缩放，沿用原生偏置加法和 FlagGems 安全 Softmax。
- 不满足分派条件时调用注册前的 SDPA。仅训练的配置不选择该组。用 `enable(unused=["ascend_unit_sdpa"])` 或从显式清单去掉该组可恢复原有推理路径。

旧版 D4 推理还在进程启动前配置 `TASK_QUEUE_ENABLE=2` 和 `PROTENIX_EAGER_INFERENCE_MODE=1`。前者由 torch_npu 读取，后者使配套 Protenix 的 `InferenceRunner.predict` 使用 `torch.inference_mode()`。如果下游需要在梯度计算中复用推理张量，请关闭后者。两项都独立于注意力分派。模型侧不启用 graph、torch.compile 或条件缓存。

### QK 输出列对齐

在[方阵选核](../src/flag_gems/runtime/backend/_ascend/fused/triangle_square.py)已有的形状和显存检查之后，若分数矩阵列数 P 是 64 的奇数倍，可额外比较 rectangular。该候选仅把 K 的行数补到 P + 64。QK 写出宽度为 P + 64 的分数，向量核按行跳过多出的 64 列。掩码、共享偏置、Softmax 和 PV 仍用原宽度 P，最后裁去补齐查询。

分数和概率使用分离缓冲区。每次处理的窗口数减半，临时分数与概率的总字节数相对原单缓冲区至多扩大到 1 + 32/P 倍。K 的打包区另计。完整段输出需逐值匹配，交错计时需同时通过原有的收益和胜出次数检查。缺少新目标文件时保留原候选。打包和归一化核的实现见 [pack_qkv.py](../src/flag_gems/runtime/backend/_ascend/fused/pack_qkv.py) 和 [triangle_pipe.cpp](../src/flag_gems/runtime/backend/_ascend/native/triangle_pipe.cpp)。

### Cube 与 Vector 的跨窗口流水

启用 910C 的三角注意力后，[窗口计划](../src/flag_gems/runtime/backend/_ascend/fused/window_loop.py)会为满足约束的 FP32 推理布局多测一个 `cross_window` 候选。调用流执行 QK 和 PV，独立流执行掩码、共享偏置和 Softmax。每个块由两次跨流事件建立依赖。向量核处理第 i 块时，矩阵核可以处理下一块 QK 或上一块 PV。QK 和 PV 仍共用矩阵单元，分数和概率仍通过全局内存传递。

[提交循环](../src/flag_gems/runtime/backend/_ascend/native/window_loop.cpp)交替使用两个工作区。当前块的 PV 在调用流等到向量核完成后才能开始，同一槽位要等到 PV 读完才可供下下块 QK 复用。尾块按实际窗口数编译。每个计划独占事件和辅助流，锁保护整批入队，退出时主流已排入所有 PV。正常提交无需主机逐块同步。

分块目标是控制活跃数据量。每槽分数和概率合计上限为 80 MiB，双槽最多 160 MiB，另计 Q、K、V、偏置、掩码和输出。这个数值是实测选用的工作区预算，不能用来推断芯片的物理 L2 容量。对于 8 头、头宽 32 的布局，令 P 为对齐后的行数，每窗按以下大小估算。

- 方阵就地归一化需 `4 × 8 × P × P` 字节。
- 矩形 QK 单独存概率，需 `4 × 8 × P × (2P + 64)` 字节。

块长向下取 3 个窗口的整数倍，让窗口数与头数的乘积是 24 的整数倍。至少分成四块，无法容纳一组时保留单流路径。新候选须在独立随机输入上与原实现逐值相等，六次交错测试中至少五次快于单流最快候选，且中位耗时降低超过 3%。计时包含打包、计算和裁剪。缺少新符号或无法创建辅助流时沿用原选核逻辑。可在新进程启动前设置 `FLAG_GEMS_ASCEND_CV=0` 做单流对照。选择结果按设备和布局缓存。

### 去噪与 CPU 调度

仅有缩放权重的连续 FP32 LayerNorm 在宽度为 64 至 256 的二次幂时使用 8192 元素分块。每行的归约宽度和顺序保持不变。训练和切片路径各自沿用原有实现。

推理时，非连续但无重叠且占据连续存储的 FP32 视图可以直接在原存储区执行标量 `div_`。只处理对齐的标准格式、普通浮点除数或 CPU 浮点零维张量。切片有孔洞、开启梯度或除数不满足条件时回退。连续 FP32 向量的推理预取上限扩大至 32 Mi 个元素。

配套 Protenix 可选编译 `scripts/build_eager_token.py`。密集去噪块由 C++ 逐次调用标准 ATen 接口，FlagGems 仍通过 `enable()` 接管底层算子。每次重新读取参数、计算 bias 和两次条件归一化，不捕图，不保留上一步的输出。训练、带前向钩子的模块、局部注意力、显式缓存及不兼容布局保留 Python 入口。单纯安装 FlagGems 不会修改模型或编译这个前端。

在两仓库已配置好 Python 导入路径的 910C 环境中，可在 Protenix 根目录执行以下命令。先安装匹配版本的 PyTorch、torch_npu 和 FlagGems 运行库。在使用其他 PyTorch ABI 时要重新编译。

```sh
python scripts/build_eager_token.py
python scripts/build_alignment_rows.py
python -m scripts.check_alignment_rows
LAYERNORM_TYPE=torch BASE_DEVICE=npu PROTENIX_COMMON_EAGER=1 PROTENIX_EAGER_INFERENCE_MODE=1 FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE=1 TASK_QUEUE_ENABLE=1 python -m scripts.check_eager_token
```

可选 CPU 扩展 `_alignment_rows` 使用已有查找表，逐行扫描一次同时写入编码和缺失计数。列数由原始首行决定，补零和截断规则保持不变。缺少扩展时调用原 NumPy 实现。

CPU 绑核在启动器配置。根据机器可用 CPU 列表为每个进程分配独立的 CPU 集合。示例测试采用 6 个相邻逻辑 CPU、2 个 OpenMP 线程和 1 个 OpenBLAS 线程。绑定范围和线程数应随主机拓扑实测。

## 验证

在安装历史运行库后，可在目标 910C 容器内追加构建。沿用当前 torch、torch_npu 和 CANN 的 ABI。缺少可选库时保留原有路径。静态形状第一次出现时有编译开销，预热与稳态计时应分开报告。

```bash
python tools/build_ascend_products.py
python tools/ascend/check_ascend_products.py
python tools/ascend/check_gemm_cache.py
python tools/ascend/check_strided_rows.py
python tools/ascend/check_training_rows.py
PROTENIX_EAGER_INFERENCE_MODE=1 python tools/ascend/check_gradient_lists.py
python tools/ascend/check_prefetch_vector.py
python tools/ascend/check_flat_heads.py
TASK_QUEUE_ENABLE=1 python tools/ascend/check_triangle_square.py
TASK_QUEUE_ENABLE=1 python tools/ascend/check_triangle_pipeline.py
TASK_QUEUE_ENABLE=1 python tools/ascend/check_cross_window.py
TASK_QUEUE_ENABLE=1 python tools/ascend/check_wide.py
PROTENIX_COMMON_EAGER=1 PROTENIX_EAGER_INFERENCE_MODE=1 FLAG_GEMS_ASCEND_PROTENIX_SELECTIVE=1 TASK_QUEUE_ENABLE=1 python tools/ascend/check_dense_div.py
```

在仓库根目录运行以下检查。注册测试使用模拟模块，验证选择项、冲突、缺库行为和向通用注册器传递的名称。

```sh
python -m unittest discover -s tests -p 'test_ascend_*.py'
python tools/ci_checks/check_init_exports.py
```

在已经分配独占设备并配置好 910C 环境的 Linux 进程中，从本仓库的 `src` 导入。现有 Protenix 运行器使用 `PROTENIX_FLAGGEMS_ROOT` 和 `PROTENIX_FLAGGEMS_STACK` 选择源码，保留原有算子列表。下方独立的算子检查不依赖模型权重。

```sh
export PROTENIX_FLAGGEMS_ROOT="$PWD"
export PROTENIX_FLAGGEMS_STACK=source
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python tools/check_ascend_910c.py
python tools/ascend/check_ascend_inference.py
python tools/ascend/check_triangle_bmm.py
python tools/ascend/check_triangle_square.py
```

在新的 `FLAGGEMS_CACHE_DIR` 下运行 `tools/ascend/check_gemm_cache.py` 可验证首次编译和再次调用。两个缓存子目录 `source-linear/` 和 `source-bmm/` 保留各自的形状键，只对 `ops/source_gemm/` 下的编译器源码计算摘要。

设备检查核对标准导出来源，并将 Sigmoid、Unfold 反向、LayerNorm 和 Safe Softmax 的输出与 CPU 参考比较。数值通过仍需结合设备轨迹判断实际命中情况。历史 v20 的计时、精度和覆盖率不能直接当作本目录的实测结果。

`check_ascend_inference.py` 在非默认流上检查整行索引、负索引、重复索引及回退，逐值比较四种宽度下的分块和整块注意力，打印同步计时。整块对照需要能容纳完整的 FP32 分数矩阵。

`check_triangle_bmm.py` 在非默认流上验证打包、补齐、交错读取、候选输出和缓存复用，核对选核前后的设备随机状态，并列出各实现的热态调用时间与最大绝对误差。

`check_triangle_square.py` 验证显存预算回退、补齐后的三个张量、非默认流、随机状态、带掩码的完整注意力输出及热态耗时。被数值校验拒绝的候选也会打印误差。
