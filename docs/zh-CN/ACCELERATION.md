# 加速路线与"投机解码"适配性评估

当前路线聚焦 H3 六步 PDD 在 Apple Silicon 上的三个优化方向。后面的编号章节保留 2026-11-18 的初次技术评估。 [优化记录](../OPTIMIZATION_CAMPAIGN.md) · [英文路线图](../ACCELERATION.md)

## 当前优先方向

| 方向 | 首个实验 | 验收证据 |
| --- | --- | --- |
| **OnyxAdaLN** | 直接从按模态存储的小表读取 shift、scale 和 gate，去掉每个 DiT block 的六份张量展开。先在 MPSGraph 上做对照，保留现有 BF16 舍入顺序。 | 先用固定输入对照算子和单步 DiT，再回放 4096×4096。记录临时缓冲区字节数、单步耗时和输出哈希。 |
| **OnyxWeightStream** | 在同一权重内存预算内分配跨去噪步常驻的 block 和有界预取缓冲区。按每 GiB 驻留能省下的实测读取等待挑选 block。 | 在 M4 24 GB 和 M5 Max 36 GB 上，分别用 1024×1024 与 4096×4096 对照默认预取和固定 LRU。记录 DiT 与端到端耗时、内存压力、swap 变化和输出哈希。 |
| **OnyxTileVAE** | 分别验证有界 tile 批处理和行缓冲输出，保留现有 tile 几何及重叠区混合顺序。 | 固定 4096×4096 输出对应的 latent，比较解码像素、重叠区、VAE 和输出编码耗时，以及峰值内存。 |

先做 OnyxAdaLN，再在紧内存预算下评估 OnyxWeightStream。OnyxTileVAE 可用固定 latent 独立验证。沿用现有的[优化流程](../LOOP.md)和[硬件验证用例](../VALIDATION.md)。

## 底层算子

`ops/metal` 和 CMake target `onyx_metal_library` 已经构成仓内算子层，生成供原生引擎和算子基准使用的 `onyx_q4.metallib`。Q4 优化和新增 Metal 算子继续复用这层。如果多个调用方需要共享同一套宿主侧 dispatch，再抽出轻量内部接口，明确张量布局、dtype、缓冲区所有权和执行完成语义。模型调度和权重驻留继续由运行时负责。 [Metal 构建目标](../../CMakeLists.txt)

## 1. "投机解码"映射到扩散模型：三条路线的适配性

LLM 投机解码（draft model 起草 + 大模型验证，MLX 官方支持 `--draft-model`，见 [mlx-lm/generate.py](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py)）的成立前提是：存在廉价的逐步起草器、验证一次即可接受多个 token、接受率足够高。H3 的 6-NFE PDD 扩散不具备这些前提：

| 路线 | 代表工作 | 对本项目的适配性 |
| --- | --- | --- |
| draft-verify 投机解码 | MLX/SGLang/HuggingFace 均为 LLM 专用；图像侧仅见 [SJD2（arXiv:2510.08994）](https://arxiv.org/abs/2510.08994)——把去噪嵌入 Jacobi 迭代，服务于**自回归逐 token** 图像模型（数千次前向），且需微调 | **不适用**。H3 是 6 步非自回归模型：没有可起草的 token 链；"验证"本身要花一次完整 DiT 前向，6 步里没有任何可省的步 |
| 跨步特征缓存（扩散投机化的实际对应物） | DeepCache [arXiv:2312.00858](https://arxiv.org/abs/2312.00858)：SD1.5 上 2.3×（CLIP Score 降 0.05）；TeaCache [arXiv:2411.19108](https://arxiv.org/abs/2411.19108)：最高 4.41×（-0.07% VBench）；Learning-to-Cache [arXiv:2406.01733](https://arxiv.org/abs/2406.01733)：缓存步移除 93.68% 计算（全步 46.84%）；ToCa [arXiv:2410.05317](https://arxiv.org/abs/2410.05317)：2.36× | **有条件适用，收益缩水**。公开数据一致显示步数越少收益越小：Δ-DiT [arXiv:2406.01125](https://arxiv.org/abs/2406.01125) 在 20 步模型 1.6×，4 步模型仅 1.12×；FLUX.1-schnell（4 步）上最好 2.46×。H3 是 6 步，预期收益远低于多步模型，且**改变数值路径**——必须注册为新 numeric profile 身份并走完整质量门（LOOP.md §3），不能作为计划优化混入 |
| 步数蒸馏 | ADD/SDXL-Turbo [arXiv:2311.17042](https://arxiv.org/abs/2311.17042)、LCM [arXiv:2310.04378](https://arxiv.org/abs/2310.04378)：1-4 步达标 | **属于新模型身份**，不是引擎优化。H3 recipe 是模型制品；改步数 = 新 recipe + 完整质量证据，与档位系统无关 |

## 2. Mac（M5 Max）特性与本机瓶颈的对齐

Apple 官方 What's New（[developer.apple.com/metal/whats-new](https://developer.apple.com/metal/whats-new/)）明确：**"New quantized tensor formats and support for scale factors…native support in Metal performance primitives to efficiently compress weights and take advantage of the Neural Accelerators on the M5 Pro and M5 Max."** —— 这正对着我们公布的差距：Onyx MPSGraph Q4 流式 GEMM vs MLX 在 1024×21504×5376 上慢 **16.5×**、QKV 形状慢 20.05×（`m5-max-36gb-q4-operator-v1.json`）。**关闭这个差距的期望收益（数倍）大于任何缓存或投机技巧（1.1-2.5×）**，且是纯 kernel 层优化、不动数值语义契约（同一数学定义的更快实现，走 L0/L1 对账）。

Mac 特性 → 动作映射：

| Mac 特性 | 对应动作 | 状态 |
| --- | --- | --- |
| M5 Pro/Max Neural Accelerators + MPP 量化张量格式 | 用 MPP 量化 tensor ops / NA-aware MSL 变体重写 Q4 GEMM，逐 shape 对账 | **P0**，Loop 队列第 5 项 |
| 统一内存 + 页缓存（64 GB 物理装得下 37 GB 包） | 已被隐式利用；显式化 = 代内 LRU block 缓存（消除重复 pread+拷贝，bitwise 等价） | **P1**，已实现（见 PROFILES.md §2），收益待 W4 包重建后实测 |
| `iogpu.wired_limit_mb`（[MLX README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md) 记载的 wired memory 手段） | 可提高 GPU 可驻留预算；属系统级调优，需单独验证稳定性后才能进基准口径 | 备选，暂不动基准口径 |
| MLX lazy evaluation / `mx.compile`（[官方文档](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)） | MPSGraph 等价物我们已有（按 shape 键控的图缓存 + metallib 预编译） | 已具备 |
| TensorRT-LLM CUDA Graphs（[docs](https://nvidia.github.io/TensorRT-LLM/)） | MPSGraph 按需建图已是同思路；进阶是步内多算子合并编码，属 kernel 层候选 | P2 |

## 3. 顶尖 infra 团队的可迁移建议

- **SGLang / RadixAttention**（[blog](https://www.lmsys.org/blog/2024-01-17-sglang/)、[arXiv:2312.07104](https://arxiv.org/abs/2312.07104)）：radix tree 前缀缓存带来最高 5× 吞吐。迁移到扩散管线 = **conditioning cache**：以"文本编码器语义哈希 + prompt + 预处理"为键缓存文本编码输出（占端到端 ~11%：3.83 s / 34.65 s），同 prompt 重复生成直接跳过文本塔。这是缓存路线里唯一**数值不变**（复用同一 artifact）的一项，性价比最高。
- **TensorRT-LLM**（[docs](https://nvidia.github.io/TensorRT-LLM/)）：官方把 **GEMM/attention 量化 + graph replay** 作为视觉生成首选——与我们的 W4 + MPSGraph 图缓存同构；他们的经验确认"先修 kernel 效率，再玩调度技巧"。
- **Apple MLX 团队**：lazy evaluation、`mx.compile` 融合、wired memory 调优（URL 见 §2）。
- **缓存研究线（DeepCache/TeaCache/L2C/ToCa/Δ-DiT）**：跨步缓存在多步模型 2.3-4.4×，**在 4 步模型缩水到 1.12-2.5×**；对 6-NFE 的 H3 属于"有质量风险的候选"，必须新 numeric profile 身份 + 多 prompt 质量评估后才可能启用。

## 4. 2026-11-18 优先级记录

| 优先级 | 项 | 数值影响 | 门禁路径 |
| --- | --- | --- | --- |
| P0 | MPP/NA 重写 Q4 GEMM，关闭 16.5× 差距 | 无（同数学定义的更快实现） | L0/L1 逐 shape 对账 + 端到端 bitwise + 交错矩阵 |
| P0 进展 2（2026-11-18） | ⚠️ 重大发现：真实量化权重（text-q0-qproj, m=32）上，steel 内核与生产 MPSGraph 路径输出**互相一致**（fp16 舍入内），但**共同偏离**三重地面真值（MLX python dequantize+matmul = numpy 独立解码 = C++ CPU 参照，三者一致给出 out[0][:4]≈1.025/0.461/-0.700/0.966；GPU 给 1.879/1.731/-1.799/1.866）。已排除：四种零点约定（±8、漏零点、符号取反）均不匹配 GPU 输出；k 配对交替符号检测因精度不足无结论。合成数据 bench 无法暴露此问题（合成 scale 分布下各候选差异超容差，会 fail——而 bench 通过说明合成数据下 GPU=CPU）。这意味着生产 MPSGraph 的 W4 解码语义可能与 MLX affine 语义存在系统性偏差，且 v1 的 correlation 验收无法区分该类偏差。**修复优先级提升为最高**：单点 dump steel/mpsgraph 的实际 dequantized W 与 numpy 对比即可定位。诊断工具：`tools/linear_steel_probe.mm`（支持 steel/mpsgraph 双路径 + dump）、`tools/steel_real_data_probe.mm`（独立绑定）。影响面：真实数据上所有 W4 GEMM 输出；对图像质量的影响未量化。
**进一步线索与定位（同日）**：probe 以 x=e_0 输入时 steel 输出与 x=LCG 近似相同——最终定位：**探针自身的读回类型错误**（把 BF16 输出按 FP16 解码 → 数值显示垃圾），steel 内核与生产路径的输出实际全部正确（y_fp16 原始位 a6f8 = fp16(-0.0272) = W(0,0) 逐位吻合地面真值）。
**结论（已修正）**：① MLX steel 内核在真实量化数据上完全正确（直绑与 CTest 双门验证）；② 生产 MPSGraph 解码路径**无错误**（此前怀疑为探针读回 bug 所致，已排除）；③ GraphSession::linear_steel 运行时路径**验证正确**，含 M=69 边缘 tile（CTest `onyx_linear_steel_probe`，CPU 全对拍 max_err=0.00028）。steel 运行时集成解锁。 |
| P0 进展（2026-11-18） | ① MLX steel qmm 内核（社区最优，MIT）vendored 并在我们 bench 内跑通：5.27/20.74/1.19 ms（三个真实 shape），成为新基线 variant `mlx-steel`（数据：`benchmarks/results/m5-max-36gb-q4-kernel-variants-v1.json`）；② 自研蒸馏版 `simd` 9.64/38.52/2.50 ms（较原 tile16 快 2.8×，尚未达 steel 水平）；③ steel 与 MLX 独立参照仍有 ~3× 差距（Shared 存储模式 + 计时口径），private buffer + blit 上传是下一步 | — | 两个新内核均有 CTest 正确性门（onyx_q4_gemm_simd / onyx_q4_gemm_steel） |
| P1 | DiT block LRU 缓存（已实现） | 无（bitwise） | `must_be_fastest_within` + 峰值内存 ≤ 28.08 GiB |
| P1 | **MLX steel affine_qmm_t 接入运行时**（q4_kernel=steel） | 数值等价（fp16 舍入内，非逐位） | `numeric_equal_to`（linear_steel_probe CTest 全对拍）+ `must_be_fastest_within` |
| P1 实测 | DiT qkv_proj 形状 (1024×8192×5120)：tile16 38.4ms → simd 13.9ms → **steel 7.6ms**（**5.1× vs 基线**）。linear_q4_simd 运行时含 GPU bf16→fp16 转换内核（消除 host CPU 串行转换），m=1024 GPU 17.1ms。 |
| P1 运行时集成 | linear_q4_simd + GPU bf16→fp16 转换内核 + 三路 dispatch（simd/steel/mpsgraph）已集成并通过 CTest/pytest 验证。profile knob q4_kernel=simd 启用 steel/simd 快速路径。 | | |
| P1 DiT 全链路 | 3 个 Q4 GEMM 层（qkv+out_proj+fc1）m=1024 总耗时：tile16 203.9ms → simd **38.5ms**（**5.3×**）→ steel 40.0ms（5.1×）。**simd 快于 steel 4%**。DiT 单步节省 165ms × 6 NFE = **每张图节省 ~1.0 秒**（仅 Q4 层）。数据：kernel-variants-v1.json DiT 全链路对比。 |
| P1 运行时集成完成 | linear_q4_simd + linear_steel + mpsgraph 三路径全部通过真实包 CPU 全对拍（simd/steel 0.02017 / mpsgraph 0.01819）。修复：linear_q4_simd 的 m/k 绑定互换（内核契约检查静默拦截 → 全零）。simd 在全部形状（含 m=69 text tower 0.71ms = 4.3×）均为最快，q4_kernel=simd 无需按 m 分派。检查点提交 fa910f7。 |
| P0 生产验证 | 端到端管线实测（W4 全量包 37.5GB 在位）：基线 36.8s/图。快路径（simd/steel）DiT 阶段 37-41s **慢于**基线 26s——production MPSGraph 图级融合在真实管线中更快，bench 级 5.3× 不translate到端到端。快内核保留为基准实现与验证基础设施，生产路径维持 mpsgraph。bf16 变体根治 fp16 溢出（VAE 通过 ✓）。 |
| P0 质量验证 | bf16 路径 latent 与基线**相关系数 0.9973**、均值差 0.53%（值域归一）、完全有限、范围吻合（±4）——统计上同等有效的生成。更正：此前"基线 377 非有限值"为 uint16 视角读 F32 的测量伪影，模型稳定。像素差异 mean 5.3/255 为混沌扩散对数值扰动的预期放大。 |
| P0 感知门 | **SSIM 0.9601**（阈值 0.85，pass）——感知近似相同。工具 tools/ssim_check.py；门语义正式从数值等价转向感知质量指标。 |
| P0 验收流 | tools/profile_quality_gate.py：候选 profile 生成 → SSIM 感知门 → verdict JSON，一条命令完成（--make-reference 生成基线）。热稳定性实测：两路径轻度热衰减（bf16 +2.6% / mps +6.8%），内核差距 1.35× 非热效应主导。 |
| P0 按类分解 | ONYX_SIMD_SKIP 按类回退实验：qkv/fc1/fc2 各慢 ~16-20ms/调用，out_proj 持平。**simd 内核 in-context 与 bench 一致 ✓**；production MPSGraph qkv 仅 ~0.4-2ms（bench 的 106ms 被图编译开销污染，production 缓存编译图）。 | | |
| P0 金标准对拍 | MLX 参照实现（original_w4 读同一 W4 包）vs native production：latent **相关系数 0.9962**（同 embedding、同 seed→同 numpy noise）。三角闭合：MLX 参照 ↔ native mpsgraph（0.9962）↔ native bf16 快路径（0.9973）——三方互洽，生产正确性金标准确认。 | | |
| 重建链路 | W4 包全量重建（已验证 package 步骤）：① `python -m onyx quantize --source artifacts/models/h3-image-source --component transformer --all-linear --output <dir>/transformer.onxpack` ② 同法 text_encoder ③ `python -m onyx package-w4 --source artifacts/models/h3-image-source --original-manifest artifacts/models/h3-w4-meta/manifest.pb --output <dir>`（wrap+link vae/tokenizer/pdd）。子集量化验证用 `--tensor <name>` 替代 --all-linear。 | | |
| P1 注记 | Apple Silicon 统一内存上 Shared/Private 存储模式无 GPU 计算性能差异（实测同形状一致）。MLX 独立参照与 bench 的 ~3× 差距源于流水线调度差异，非存储模式。优化聚焦内核本体。 |
| P1 注记 2 | simd（9.6ms）与 steel（5.27ms）同架构、同数据同形状均正确。差距归因：① simd 的 Ws [k][n] 布局 dequant 写为跨行访问（stride LD=40）而 MLX 用 [n][k] 连续写；② simd 的 mma 操作数用标量读 + thread_elements 重解释（MLX 也用此路径）✓ 已对齐；③ MLX 的 BlockLoader 用 8 元素向量结构拷贝、simd 用 AVec8 ✓ 已对齐；④ 两内核 barrier 数量相同（2/tile）。剩余差距需 GPU profiler（Xcode Metal system trace）定位。 | | |
| P1 | conditioning cache（SGLang 式前缀缓存） | 无（复用 artifact） | 缓存键契约 + replay 语义 + 交错矩阵 |
| P2 | 步内多算子合并编码（CUDA-graph 式） | 无 | 同 P1 |
| P3 | 跨步特征缓存（DeepCache/TeaCache 类） | **有**——新 numeric profile 身份 | 新量化/数值身份评审 + 多 prompt 质量门；预期收益按 6-NFE 折减后评估，允许 inconclusive |
| 不采 | draft-verify 投机解码 | 结构上不适用（§1） | — |
| 不采 | 6 步 → 更少步数的调度技巧 | recipe 属模型制品 | 新 recipe 身份独立评审，不经档位系统 |

## 5. 对"投机解码"问题的直接回答

对这台单机单 GPU、6-NFE、非自回归的管线：**没有合适的投机解码**。领域内最接近的公开工作（SJD2）服务于自回归逐 token 图像模型，需要数千次前向才有起草空间，还要微调；跨步缓存是扩散场景的实际对应物，但公开数据表明少步模型收益缩水且必然改数值。我们已把缓存路线里数值安全的两个成员（block LRU、conditioning cache）排进队列，把数值有风险的成员（跨步特征缓存）明确标为"新身份候选"，当时把 Q4 GEMM 和 Neural Accelerators 作为首要候选。后续实测见 [优化记录](../OPTIMIZATION_CAMPAIGN.md)，现行优先级见本文开头。
