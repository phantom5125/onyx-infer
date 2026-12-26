<p align="center">
  <picture>
    <img alt="Onyx Infer — native image generation for Apple Silicon" src="assets/banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/phantom5125/onyx-infer/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/phantom5125/onyx-infer/ci.yml?label=CI" alt="CI"></a>
  <img src="https://img.shields.io/badge/platform-Apple%20Silicon%20%C2%B7%20macOS%2026.2%2B%20%C2%B7%20Metal%204-blue" alt="Platform">
  <img src="https://img.shields.io/badge/C%2B%2B-20%20%C2%B7%20Metal%20MSL-blue" alt="C++20 / MSL">
  <img src="https://img.shields.io/badge/Python-3.12%2B-orange" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>
<p align="center">
  <a href="README.zh-CN.md">中文 README</a>
  &middot;
  <a href="https://phantom5125.github.io/onyx-infer/">Project site</a>
</p>

# onyx-infer

[Source version 0.5.3](CHANGELOG.md) · [Latest release ![Version](https://img.shields.io/github/v/release/phantom5125/onyx-infer?label=)](https://github.com/phantom5125/onyx-infer/releases/latest)

Generate **4096×4096 images directly on Apple Silicon** with MiniMax-H3-Image. Onyx Infer runs the text encoder, 33.1B DiT, and VAE locally in C++20 and Metal 4.

[Generate your first image](docs/QUICKSTART.md) · [Edit with reference images](#edit-with-reference-images) · [Measured performance](#benchmarks) · [Onyx Studio](plugin/onyx-studio/README.md)

PyTorch and Diffusers support offline import and reference validation. Native generation uses MPSGraph and Metal kernels.

## Benchmarks

<!-- release-benchmark:start -->

[v0.5.3](https://github.com/phantom5125/onyx-infer/releases/tag/v0.5.3) · M5 Max (36 GiB) · MiniMax-H3-Image W4 · one teapot image, six steps, warm DiT modulation cache.

| Resolution | Fastest end to end | Lowest peak physical memory | Runs per priority |
| --- | ---: | ---: | ---: |
| 1024×1024 | **11.0 s** (`performance`) | **4.82 GiB** (`performance`) | 3 |
| 4096×4096 | **168.2 s** (`performance`) | **12.15 GiB** (`low-memory`) | 3 |

Results are the best medians across the two `--priority` settings with dense DiT attention and FP32 VAE decoding. Peak physical memory is sampled across the generation process tree. [Raw measurements](benchmarks/results/current-release.json) · [Reproduce](docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)

The experimental `--dit-attention block-sparse` option reduced median 4096×4096 DiT time from **149.3 to 138.3 s** and median end-to-end time from **168.2 to 157.2 s**. Both arms used `performance` and FP32 VAE on the same build, with 6 interleaved runs per attention path. [Quality validation and reproduction](docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)

<!-- release-benchmark:end -->

## Generated on Apple Silicon

Resized previews of actual Onyx output, with the original generation resolution noted in each caption.

<table>
  <tr>
    <td align="center" width="50%"><img src="site/assets/gallery/pelican-bicycle.jpg" width="480" alt="Pelican riding a red bicycle by the sea"><br><b>Pelican on a bicycle</b><br><sub>4096×4096 · direct 16 MP generation</sub></td>
    <td align="center" width="50%"><img src="site/assets/gallery/red-agate.jpg" width="480" alt="Polished red agate with translucent mineral bands"><br><b>Red agate</b><br><sub>4096×4096 · direct 16 MP generation</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="site/assets/gallery/moon-surface.jpg" width="480" alt="Detailed lunar surface with crisp craters against a black sky"><br><b>Lunar surface</b><br><sub>4096×4096 · direct 16 MP generation</sub></td>
    <td align="center"><img src="site/assets/gallery/moka-pot-w4.jpg" width="480" alt="Moka pot blueprint with the exact title MOKA POT"><br><b>Moka pot blueprint</b><br><sub>1024×1024 · W4 · exact short title</sub></td>
  </tr>
</table>

## Why it exists

The H3 checkpoint is about 135 GB. The M5 Max benchmark machine has a recommended GPU
working set of 28.08 GiB. Onyx uses group-wise W4 quantization, weight streaming, and
chunked attention to run H3 within that budget.

## Key features

- **Native inference** on Apple Silicon with MPSGraph, Metal kernels, and streamed group-wise W4 weights.
- **Direct 16 MP generation** at 4096×4096 with tiled VAE decoding.
- **Reference-image editing** with up to 16 images per H3 W4 request. [Example](#edit-with-reference-images)
- **Replayable runs** with versioned Protobuf contracts, a RunRecord, and SHA-256 output verification.
- **Versioned model packages** with pinned source revisions, resumable downloads, and per-file SHA-256 checks.

## Quick start

The [first-image guide](docs/QUICKSTART.md) covers the native build, verified checkpoint download, W4 conversion, and a 1024×1024 run.
Use `uv run onyx --version` to check your local CLI.

- **System** — Apple Silicon, macOS 26.2 or later, the Xcode Metal 4 toolchain, and `uv` with Python 3.12 or later.
- **Disk** — About **62 GB** of inference files, including the VAE, PDD heads, and tokenizer. Allow about **200 GB** for the original checkpoint and converted files, plus space for build tools.
- **Measured hardware** — See [current release benchmarks](#benchmarks) for time and peak physical memory by resolution.

Use `--priority performance` for the verified device-specific fast path, or `--priority low-memory` to stream VAE weights and read weights serially. [Execution priorities](docs/PROFILES.md)

Native generation caches DiT modulation tables by default in `~/Library/Caches/onyx-infer/modulation`. Use `--modulation-cache <directory>` to choose a location or `--no-modulation-cache` to disable it. [Native tuning guide](docs/NATIVE_TUNING.md)

[Onyx Studio](plugin/onyx-studio/README.md) adds local image generation, engine inspection, and an illustrated book reader to DeepSeek Harness. For lettering and annotations, see the [image text guide](docs/IMAGE_TEXT.md).

Have two prompts ready? The development build can [generate two 1024² images](docs/QUICKSTART.md#generate-two-images-together) with one text weight scan. This reduces time to the second image and can delay the first.

On the development branch, [reuse a text-only prompt across seeds](docs/QUICKSTART.md#reuse-a-prompt-across-seeds) with `--text-cache DIR`. Each request still draws fresh noise. Use a private directory for these prompt-derived embeddings.

## Edit with reference images

On Apple Silicon, the CLI accepts up to 16 ordered reference images with the H3 W4 model. Build from the current source and install the optional `reference` extra. Use one `--reference` flag per image, and refer to them as `<Picture 1>`, `<Picture 2>`, and so on.

```bash
uv run --frozen --no-dev --extra reference onyx native-generate \
  --models artifacts/models/h3-w4 \
  --reference room.png --reference chair.png \
  --prompt "Add the chair from <Picture 2> to the room in <Picture 1>." \
  --output artifacts/edit.png
```

For repeated edits on the development branch, add `--priority performance` to reuse local vision features. By default the VAE encodes each image on every request. Add [`--reference-vae-cache DIR`](docs/PROFILES.md#reference-vae-conditioning) to reuse the image’s VAE parameters before sampling. Each reference still gets a fresh draw in input order. On M5 Max 36 GiB, eligible 1K edits with one reference use FP32-scale NAX projections through 1,280 conditioning tokens on [successful modulation writes](docs/OPTIMIZATION_CAMPAIGN.md#longer-single-reference-fills) and [cache hits](docs/OPTIMIZATION_CAMPAIGN.md#longer-single-reference-hits). Hits use [indexed modulation](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-single-reference-hits) through 1,280 tokens. Both [hits](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits) and [successful writes](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-fills) pipeline two blocks through 1,280 tokens, trading higher peak memory for lower latency. With two references, eligible edits use [NAX and indexed modulation](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-fills) on both fills and hits. [Profile limits](docs/PROFILES.md#user-priorities)

The [reference-image guide](docs/QUICKSTART.md#edit-with-reference-images) covers setup, input limits, replay, and the experimental DiT memory option.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Positioning, constraints from official specs, module boundaries |
| [docs/PROTOCOLS.md](docs/PROTOCOLS.md) | The six versioned protobuf contracts |
| [docs/LOOP.md](docs/LOOP.md) | Loop engineering and controlled RSI |
| [docs/V1_REVIEW.md](docs/V1_REVIEW.md) | v1 freeze review with acceptance evidence |
| [docs/PROFILES.md](docs/PROFILES.md) | Execution profiles and acceptance gates |
| [docs/ACCELERATION.md](docs/ACCELERATION.md) | Acceleration options and validation priorities |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Aggregated benchmark capability report (generated) |
| [docs/VALIDATION.md](docs/VALIDATION.md) | Local and hardware validation |
| [docs/LORA_ADAPTERS.md](docs/LORA_ADAPTERS.md) | LoRA adapter notes |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution entry points |

Project site & engineering blog: **https://phantom5125.github.io/onyx-infer/**
(sources in [`site/`](site/), blog built by [`tools/build_blog.py`](tools/build_blog.py)).

## Guides

Guides we've published on the engineering blog, most recent first:

- [Nov 18 2026: Four rounds, one byte-identical teapot](site/blog/posts/four-rounds-one-byte-identical-teapot.md) — measurements from four early kernel and weight-loading experiments.
- [Nov 18 2026: Sixteen megapixels on 36 GB of unified memory](site/blog/posts/sixteen-megapixels-on-36gb.md) — how the engine manages memory for 4096×4096 direct generation.
- [Nov 18 2026: Why we're building an inference engine from scratch](site/blog/posts/why-native-from-scratch.md) — the 135 GB → 28.08 GiB math and the design principles that follow from it.

## License

Onyx Infer source code is available under the [MIT License](LICENSE). Vendored and derived MLX code retains its [Apple MLX license](ops/metal/mlx_root/LICENSE). The reference encoders include code adapted from h3-image-mlx under [Apache-2.0](LICENSE.h3-image-mlx). H3 model files are obtained separately and governed by the [upstream MiniMax license](https://github.com/MiniMax-AI/MiniMax-H3-Image/blob/main/LICENSE).

## Cite

If you find onyx-infer useful in your research, cite it as:

```bibtex
@misc{onyx-infer,
  author = {Daocheng Ying},
  title = {onyx-infer: native image generation for Apple Silicon},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/phantom5125/onyx-infer}
}
```
