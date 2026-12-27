<p align="center">
  <picture>
    <img alt="Onyx Infer" src="assets/banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-blue" alt="English README"></a>
  <img src="https://img.shields.io/badge/protocol-onyx.*.v1%20%E5%B7%B2%E5%86%BB%E7%BB%93-success" alt="v1 已冻结">
</p>

# onyx-infer

[源码版本 0.6.0](CHANGELOG.md) · [最新正式发布 ![版本号](https://img.shields.io/github/v/release/phantom5125/onyx-infer?label=)](https://github.com/phantom5125/onyx-infer/releases/latest)

在 **Apple Silicon Mac 上本地直出 4096×4096 图像**。Onyx Infer 用 C++20 和 Metal 4 执行 MiniMax-H3-Image 的文本编码器、33.1B DiT 和 VAE。

[生成第一张图](docs/QUICKSTART.md) · [用参考图编辑](#用参考图编辑) · [性能实测](#性能实测) · [自动化优化](#自动化优化) · [Onyx Studio](plugin/onyx-studio/README.zh-CN.md)

PyTorch 和 Diffusers 用于离线导入和参考验证。原生推理由 MPSGraph 和 Metal 内核执行。

## 性能实测

<!-- release-benchmark:start -->

[v0.5.3](https://github.com/phantom5125/onyx-infer/releases/tag/v0.5.3) · M5 Max（36 GiB）· MiniMax-H3-Image W4 · 单张茶壶图，6 步采样，DiT 调制缓存已预热。

| 分辨率 | 最快端到端 | 最低峰值物理内存 | 每档运行次数 |
| --- | ---: | ---: | ---: |
| 1024×1024 | **11.0 秒** (`performance`) | **4.82 GiB** (`performance`) | 3 |
| 4096×4096 | **168.2 秒** (`performance`) | **12.15 GiB** (`low-memory`) | 3 |

两种 `--priority` 均使用稠密 DiT attention 和 FP32 VAE，表中比较测量中位数。内存为生成进程树的物理内存采样峰值。[原始数据](benchmarks/results/current-release.json) · [复现方法](docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)

在同一构建上，4096×4096 的实验选项 `--dit-attention block-sparse` 将 DiT 中位耗时从 **149.3 秒降到 138.3 秒**，整图从 **168.2 秒降到 157.2 秒**。使用 `performance` 和 FP32 VAE，每种 attention 路径 6 次交替测量。[画质验证与复现](docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)

<!-- release-benchmark:end -->

### 0.6.0 连续出图与参考图编辑

以下为开发期间在 M5 Max（36 GiB）上完成的三组 1024×1024 端到端对照实验。均使用 H3 W4、`performance` 和已预热的 DiT 调制缓存。每行比较同一任务的耗时中位数，两种配置的输出 PNG 逐字节一致。

| 任务 | 对照 | 优化后 | 使用条件与取舍 |
| --- | ---: | ---: | --- |
| [同一提示词换种子](docs/OPTIMIZATION_CAMPAIGN.md#reuse-text-conditioning-across-seeds) | 重新编码 11.26 秒 | **8.69 秒** | [`--text-cache DIR`](docs/QUICKSTART.md#reuse-a-prompt-across-seeds) 缓存命中后可复用文本嵌入。首次仍需编码提示词。 |
| [两条提示词各出一张图](docs/OPTIMIZATION_CAMPAIGN.md#paired-generation-from-the-cli) | 串行共 22.37 秒 | **共 19.52 秒** | [`native-pair`](docs/QUICKSTART.md#generate-two-images-together) 共用一次文本权重读取。首张图从 11.08 秒延至 11.16 秒。 |
| [单参考图编辑](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits) | 逐次提交 32.69 秒 | **25.27 秒** | 图文合计 1,280 个 token，视觉和参考图 VAE 缓存均命中。采用双块流水线后，进程树物理内存采样峰值从 5.01 升至 6.36 GiB。 |

## 自动化优化

我们正在 Apple Silicon 真机上持续运行自动化优化实验。每轮只改一个环节，用固定请求回放，核对图像哈希、端到端耗时与峰值内存。[实验记录](kernel-agent/candidates.jsonl)同时保留采用和淘汰的方案。

![同一条 1,280 token 参考图编辑请求的三轮对照。NAX 和索引调制同时降低耗时和内存。双块流水线把耗时从 32.69 秒降至 25.27 秒，峰值内存从 5.01 升至 6.36 GiB。](site/assets/edit-progress-zh-CN.svg)

每条实线比较同一轮的两个构建，轮次之间会重新测量基线。[如何选择优化方案](docs/zh-CN/LOOP.md#同一条编辑请求的三轮实验) · [原始测量](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits)

## 在 Apple Silicon 上生成

以下均为 Onyx 实际出图的缩放预览，原始生成分辨率见图注。

<table>
  <tr>
    <td align="center" width="50%"><img src="site/assets/gallery/pelican-bicycle.jpg" width="480" alt="海边骑着红色自行车的鹈鹕"><br><b>骑自行车的鹈鹕</b><br><sub>4096×4096 · 16 MP 直出</sub></td>
    <td align="center" width="50%"><img src="site/assets/gallery/red-agate.jpg" width="480" alt="具有半透明矿物纹理的抛光红玛瑙"><br><b>红玛瑙</b><br><sub>4096×4096 · 16 MP 直出</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="site/assets/gallery/moon-surface.jpg" width="480" alt="黑色天空下细节清晰的月球表面与环形山"><br><b>月球表面</b><br><sub>4096×4096 · 16 MP 直出</sub></td>
    <td align="center"><img src="site/assets/gallery/moka-pot-w4.jpg" width="480" alt="标题 MOKA POT 清晰准确的摩卡壶蓝图"><br><b>摩卡壶蓝图</b><br><sub>1024×1024 · W4 · 短标题逐字准确</sub></td>
  </tr>
</table>

## 为什么要有这个项目

H3 原始权重约 **135 GB**。M5 Max 基准机推荐的 GPU 工作集上限为 28.08 GiB。
Onyx 通过分组 W4 量化、权重流式读取和分块注意力，在该预算内运行 H3。

## 核心特性

- **原生推理**。在 Apple Silicon 上使用 MPSGraph 和 Metal 内核，流式读取分组 W4 权重。
- **16 MP 直出**。支持 4096×4096 生成与 VAE 分块解码。
- **参考图编辑**。H3 W4 每次请求可传入最多 16 张参考图。[命令示例](#用参考图编辑)
- **可回放的运行记录**。使用版本化的 Protobuf 契约、RunRecord 和 SHA-256 校验。
- **版本化模型包**。固定上游版本，支持断点续传和逐文件 SHA-256 校验。

## 快速开始

[从零生成第一张图](docs/QUICKSTART.md)列出了原生构建、锁定版本下载、W4 转换和 1024×1024 出图的完整命令。
用 `uv run onyx --version` 查看本地 CLI 版本。

- **系统** — Apple Silicon、macOS 26.2 或更新版本、Xcode Metal 4 工具链，以及 `uv` 和 Python 3.12 或更新版本。
- **磁盘** — W4 推理文件约 **62 GB**，包含 VAE、PDD heads 和 tokenizer。原始权重与转换产物合计预留约 **200 GB**，构建工具另计。
- **实测硬件** — 各分辨率的耗时与峰值物理内存见[当前版本实测](#性能实测)。

用 `--priority performance` 选择已验证的设备加速路径，或用 `--priority low-memory` 流式加载 VAE 权重并串行读取权重。[执行策略](docs/PROFILES.md)

原生推理默认将 DiT 调制表缓存在 `~/Library/Caches/onyx-infer/modulation`。可通过 `--modulation-cache <目录>` 指定位置，或使用 `--no-modulation-cache` 关闭缓存。[原生推理调优](docs/NATIVE_TUNING.md)

[Onyx Studio](plugin/onyx-studio/README.zh-CN.md) 为 DeepSeek Harness 提供本地出图、引擎观测和图文阅读器。生成图中文字和标注可参阅[图中文字指南](docs/IMAGE_TEXT.md)。

请为 `--text-cache DIR` 指定私有目录，存放由提示词生成的嵌入。每次请求仍会重新采样噪声。

## 用参考图编辑

Apple Silicon 上的 CLI 可以用 H3 W4 模型编辑图像，每次最多传入 16 张参考图。从当前源码构建引擎并安装可选的 `reference` 依赖。每张图写一个 `--reference`，提示词中的 `<Picture 1>`、`<Picture 2>` 按传入顺序对应图片。

```bash
uv run --frozen --no-dev --extra reference onyx native-generate \
  --models artifacts/models/h3-w4 \
  --reference room.png --reference chair.png \
  --prompt '把 <Picture 2> 里的椅子放进 <Picture 1> 的房间。' \
  --output artifacts/edit.png
```

反复编辑同一组图片时，加上 `--priority performance` 可复用本地视觉特征。默认每次请求都会重新编码参考图。再加上 [`--reference-vae-cache DIR`](docs/PROFILES.md#reference-vae-conditioning) 可复用采样前的均值和对数方差。每张图仍按输入顺序独立采样。

上表的单参考图测试使用了已预热的视觉和参考图 VAE 缓存。保持这两个缓存命中，在同一条 1,280 token 请求上，[首次写入 DiT 调制缓存](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-fills)时整图耗时中位数为 **29.28 秒**，[关闭调制缓存](docs/OPTIMIZATION_CAMPAIGN.md#one-block-submission-with-modulation-caching-disabled)时为 **32.97 秒**。[使用一张或两张参考图的加速条件](docs/PROFILES.md#user-priorities)

[参考图编辑指南](docs/QUICKSTART.md#edit-with-reference-images)说明了安装、输入限制、回放用法和 DiT 实验性内存优化开关。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/zh-CN/ARCHITECTURE.md) | 产品定位、来自官方资料的约束、模块边界 |
| [docs/PROTOCOLS.md](docs/zh-CN/PROTOCOLS.md) | 六组版本化 Protobuf 契约 |
| [docs/LOOP.md](docs/zh-CN/LOOP.md) | 自动化优化、交替测量与淘汰标准 |
| [docs/V1_REVIEW.md](docs/V1_REVIEW.md) | v1 冻结评审与验收证据 |
| [docs/PROFILES.md](docs/PROFILES.md) | 执行档位与验收门禁 |
| [docs/ACCELERATION.md](docs/zh-CN/ACCELERATION.md) | 加速方案与验证优先级 |
| [docs/OPTIMIZATION_CAMPAIGN.md](docs/OPTIMIZATION_CAMPAIGN.md) | 正式版复现方法与开发版性能对照实验 |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | 2026 年 11 月的历史基准报告 |
| [docs/VALIDATION.md](docs/VALIDATION.md) | 本地与硬件验证 |
| [docs/LORA_ADAPTERS.md](docs/zh-CN/LORA_ADAPTERS.md) | LoRA 适配器说明 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 贡献入口 |

项目主页与工程博客：**https://phantom5125.github.io/onyx-infer/**
（源码在 [`site/`](site/)，博客由 [`tools/build_blog.py`](tools/build_blog.py) 构建）。

## 指南

工程博客上已发布的指南，按时间倒序：

- [2026-11-18：四轮优化，一只逐字节一致的 teapot](site/blog/posts/four-rounds-one-byte-identical-teapot.md)——四项早期内核与权重读取实验的测量记录。
- [2026-11-18：36 GB 统一内存上的十六百万像素](site/blog/posts/sixteen-megapixels-on-36gb.md)——引擎如何为 4096×4096 直出管理内存。
- [2026-11-18：为什么从零写一个推理引擎](site/blog/posts/why-native-from-scratch.md)——135 GB → 28.08 GiB 的数学，以及由此得出的设计原则。

## 许可证

Onyx Infer 自有源码采用 [MIT 许可证](LICENSE)。仓库内的 MLX 代码及其派生部分保留 [Apple MLX 许可证](ops/metal/mlx_root/LICENSE)。参考图编码器包含改编自 h3-image-mlx 的代码，采用 [Apache-2.0](LICENSE.h3-image-mlx)。H3 模型文件须单独获取，适用 [MiniMax 上游许可证](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/LICENSE)。

## 引用

如果 onyx-infer 对你的研究有帮助，欢迎按如下格式引用：

```bibtex
@misc{onyx-infer,
  author = {Daocheng Ying},
  title = {onyx-infer: native image generation for Apple Silicon},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/phantom5125/onyx-infer}
}
```
