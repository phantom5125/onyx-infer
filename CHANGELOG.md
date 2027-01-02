# Changelog

## Unreleased

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with two 32×32 grids [index the modulation table on cache hits](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-low-memory-cache-hits) through 2,216 combined tokens. Full wall time fell 2.93–3.06% and DiT physical peaks fell 346–351 MiB across two requests. Logical weight reads stayed unchanged.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with two 32×32 grids [reuse DiT projection buffers on modulation cache hits](docs/OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-two-reference-modulation-cache-hits) through 2,216 combined tokens. Sampled peaks fell 1.22–1.23 GiB and wall time fell 3.90–4.04% across two requests. Reuse adds 6,021,120,000 logical scale bytes per hit.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with two 32×32 grids [index the modulation table](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-two-references-with-caching-disabled) through 2,216 combined tokens with `--no-modulation-cache`. Full wall time fell 2.54–2.98% and DiT physical peaks fell 313–374 MiB in two measured edits.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with two 32×32 grids [reuse DiT projection buffers](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-for-two-references-with-modulation-caching-disabled) through 2,216 combined tokens with `--no-modulation-cache`. Sampled process-tree peaks fell 14.83–14.88% and wall time fell 3.73–3.85%. Each edit reads 6,021,120,000 additional logical scale bytes.

- On M5 Max 36 GiB, 1024² low-memory edits with two references now [limit MLX free-buffer retention during preparation](docs/OPTIMIZATION_CAMPAIGN.md#two-reference-preparation). The measured edit used 4.21 GiB less at the sampled peak and took 0.93 s longer.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [index the in-memory modulation table](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-long-edits-with-caching-disabled) at 1,281–1,536 combined tokens with caching disabled. Measured wall time fell 2.99–3.25% and DiT physical peaks fell 310–332 MiB.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [reuse DiT projection buffers with modulation caching disabled](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-for-long-edits-with-modulation-caching-disabled) at 1,281–1,536 combined tokens. Measured DiT peaks fell 1.17–1.26 GiB and wall time fell 4.17–4.44%. Reuse adds 6,021,120,000 logical scale bytes per edit.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [index the modulation table after a successful save](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-fills) at 1,281–1,536 combined tokens. Measured wall time fell 2.33–2.80% and DiT physical peaks fell 318–357 MiB.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [index the modulation table on hits](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-hits) at 1,281–1,536 combined tokens. Measured wall time fell 2.97–3.02% and DiT physical peaks fell 255–334 MiB.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [reuse DiT projection buffers on modulation hits](docs/OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-long-low-memory-cache-hits) at 1,281–1,536 combined tokens. DiT peaks fell 16.05–17.23% and wall time fell 5.12–5.38% in the measured edits. Rereading scales adds 6,021,120,000 logical bytes per hit.

- On M5 Max 36 GiB, 1024² H3 W4 low-memory edits with one 32×32 grid now [reuse DiT projection buffers on successful modulation saves](docs/OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-long-low-memory-cache-fills) at 1,281–1,536 combined tokens. DiT peaks fell 15.71–17.35% and wall time fell 4.92–5.23% in the measured edits. Rereading scales adds 6,021,120,000 logical bytes per fill.

- On M5 Max 36 GiB, H3 W4 performance edits with one 32×32 grid and 1024² output now [keep two DiT blocks in flight on successful modulation saves](docs/OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-single-reference-cache-fills) at 1,281–1,536 combined tokens. Against individual NAX submissions, wall time fell 23.46–23.89% and sampled peak memory rose 1.63–1.72 GiB.

- H3 W4 performance edits on M5 Max 36 GiB now use [FP32-scale NAX on successful modulation cache saves](docs/OPTIMIZATION_CAMPAIGN.md#nax-on-long-single-reference-cache-fills) at 1,281–1,536 combined tokens with one 32×32 reference grid and 1024² output. In the projection comparison both builds used individual submissions. Wall time fell 3.20–3.70% and sampled process-tree peaks fell 2.13–2.18 GiB.

- On M5 Max 36 GiB, eligible H3 W4 performance edits at 1024² with one 32×32 reference grid now [keep two DiT blocks in flight on modulation cache hits](docs/OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-indexed-cache-hits) at 1,281–1,536 combined tokens. Compared with individual submissions on the indexed path, measured wall time fell 22.62–22.81% and sampled peak memory rose 1.36–1.44 GiB.

- On M5 Max 36 GiB, eligible H3 W4 performance edits with one 32×32 reference grid and 1024² output now [index the modulation table on cache hits](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-single-reference-cache-hits) at 1,281–1,536 combined tokens. Measured wall time fell 4.25–4.42% and sampled peak memory fell 216–229 MiB.

- H3 W4 performance edits on M5 Max 36 GiB now use [FP32-scale NAX on modulation cache hits](docs/OPTIMIZATION_CAMPAIGN.md#nax-on-long-single-reference-cache-hits) at 1,281–1,536 combined tokens with one 32×32 reference grid and 1024² output. The measured edits took 4.27–4.72% less time and used 2.11–2.17 GiB less sampled peak memory.

- With `--no-modulation-cache`, H3 W4 performance edits at 1024² on M5 Max 36 GiB now use [FP32-scale NAX at 1,281–1,536 combined tokens](docs/OPTIMIZATION_CAMPAIGN.md#nax-with-individual-submissions-on-lazy-edits) with one 32×32 reference grid. The runtime [keeps two DiT blocks in flight](docs/OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-lazy-nax-edits) to reduce latency at a higher memory peak.

- The optional [DiT weight profile](docs/NATIVE_TUNING.md) now reports `first_step_prefetch_wait_ns` per tensor, separating the first sampling step from setup and later steps.

- With `--no-modulation-cache`, eligible 1024² performance edits on M5 Max 36 GiB now [pipeline two DiT blocks at 1,186–1,280 combined tokens](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-lazy-nax-edits) with a single 32×32 reference. This trades higher peak memory for lower latency.

- On M5 Max 36 GiB, H3 W4 performance edits with one 32×32 reference at 1024² now use [FP32-scale NAX through 1,185 combined tokens](docs/OPTIMIZATION_CAMPAIGN.md#two-block-nax-with-modulation-caching-disabled) with `--no-modulation-cache`. The two-block pipeline stays enabled.

- Low-memory H3 W4 edits with `--no-modulation-cache` now [index in-memory modulation tables](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-with-caching-disabled-in-low-memory-mode) on M5 Max 36 GiB at 1024² with one 32×32 reference grid and up to 1,280 combined tokens.

- With `--no-modulation-cache`, H3 W4 performance edits on M5 Max 36 GiB now use [FP32-scale NAX](docs/OPTIMIZATION_CAMPAIGN.md#nax-with-modulation-caching-disabled) at 1024² with one 32×32 reference grid and 1,186–1,280 combined tokens. The later two-block change above keeps this precision path.

## 0.6.0

- [Reuse a text prompt across seeds](docs/QUICKSTART.md#reuse-a-prompt-across-seeds) with `--text-cache DIR`. On a warm hit, median 1024² generation fell from 11.26 to 8.69 s on M5 Max 36 GiB. The first request still encodes the prompt.
- [Generate two 1024² images](docs/QUICKSTART.md#generate-two-images-together) with `onyx native-pair`. Reading text weights once reduced total time from 22.37 to 19.52 s in the paired CLI test. The first image took 0.09 s longer.
- Repeated edits can reuse [reference VAE parameters](docs/PROFILES.md#reference-vae-conditioning) before sampling. The [automated optimization case study](docs/LOOP.md#one-edit-three-experiments) tracks time and memory across three paired experiments on the same reference edit, including the limits on pipelining.
- On M5 Max 36 GiB, 1024² text-only requests with `--priority low-memory` [reuse streamed DiT buffers](docs/OPTIMIZATION_CAMPAIGN.md#serial-dit-read-buffers) on cache hits, fills and with modulation caching disabled.
- On M5 Max 36 GiB, low-memory H3 W4 edits with `--no-modulation-cache` now [reuse serial DiT projection buffers](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-with-modulation-caching-disabled) for a single 32×32 reference grid at 1024² through 1,280 combined tokens. This reduces peak memory at the cost of extra scale reads.

- H3 W4 performance edits with `--no-modulation-cache` now [submit one DiT block at a time](docs/OPTIMIZATION_CAMPAIGN.md#one-block-submission-with-modulation-caching-disabled) at 1,186–1,280 combined tokens on M5 Max 36 GiB with 1024² output and one 32×32 reference grid. This shortens edits at the cost of a higher memory peak.

- On M5 Max 36 GiB, H3 W4 low-memory 1024² edits with one 32×32 reference grid and up to 1,185 conditioning tokens [reuse DiT projection buffers on successful modulation saves](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-single-reference-fills). Buffer reuse trades extra scale reads for lower memory usage. The same requests now [index the compact table](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-low-memory-fills) in both norms and residuals. At 1,186–1,280 tokens, [fills](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-fills) and [hits](docs/OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-hits) reuse the buffers. Both [hits](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-hits) and [successful fills](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-fills) index the table.
- A failed background weight read can be queued again on the same `WeightStore` after `finish_prefetch()` reports its error. The caller still decides whether to retry.
- H3 W4 `--priority performance` reuses local vision features for repeated edits. On M5 Max 36 GiB, eligible 1K edits with one reference now use FP32-scale NAX projections on [successful saves](docs/OPTIMIZATION_CAMPAIGN.md#longer-single-reference-fills) and [hits](docs/OPTIMIZATION_CAMPAIGN.md#longer-single-reference-hits) through 1,280 conditioning tokens. [Indexed hit modulation](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-single-reference-hits) also extends to 1,280 tokens. Two-block submission now covers [hits](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits) and [successful fills](docs/OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-fills) through 1,280 tokens, trading higher peak memory for lower latency. [Two references](docs/OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-fills) keep individual submissions, indexed modulation and NAX on both hits and successful fills. Text-only 1K requests on the verified M5 Max path [queue FC1 earlier](docs/NATIVE_TUNING.md#first-step-read-order).
- The native runtime can be [packaged with its Metal library](docs/QUICKSTART.md#using-a-runtime-archive). An installer supports [verified preconverted bundles](docs/QUICKSTART.md#install-an-existing-preconverted-bundle) from a trusted provider. Neither change publishes binaries or model weights.
- [Candidate validation](docs/VALIDATION.md) checks 1K before optional 4K replay. The [community runner](docs/VALIDATION.md#compare-h3-runtimes-on-the-same-mac) checks pinned inputs and records failed runs. Published benchmark tables are verified against the tagged release.
- Optional profiling reports [VAE tile and PNG timings](docs/NATIVE_TUNING.md#vae-stage-timing) and [DiT weight read phases](docs/NATIVE_TUNING.md#dit-weight-read-diagnostics), including pre-sampling wait, per-tensor wait and consumed prefetch bytes.

## 0.5.3

- Native H3 generation accepts `--dit-attention block-sparse` for text-only 4096×4096 with `--priority performance` on M5 Max. The mode groups attention heads, fuses Q/K preparation and skips selected K/V tiles in later sampling steps. Native replay records the effective attention path. [Usage](docs/QUICKSTART.md#try-block-sparse-attention-at-4k) · [4K comparison](docs/OPTIMIZATION_CAMPAIGN.md#block-sparse-dit-attention)

## 0.5.2

- H3 image generation accepts `--vae-precision bf16-ffn`, an experimental VAE path that combines the BF16 FFN input projection and FP32 gated activation. Native replay records the VAE numerical path. [Usage](docs/QUICKSTART.md#try-mixed-precision-vae-decoding) · [4K comparison](docs/OPTIMIZATION_CAMPAIGN.md#mixed-precision-vae-ffn)
- The English and Chinese READMEs and project homepage use the same validated release benchmark record. The record identifies the measured revision, input source hash and native binary.

## 0.5.1

- The English and Chinese READMEs and project site show the source version alongside the latest GitHub release.
- Use `onyx --version` for the Python CLI and `onyx-native --version` for the native runtime. Both report the same source version used by the Python package and the CMake build.

## 0.5.0

Changes since v0.4.0.

- Native image RunRecords include the native binary SHA-256 and observed DiT normalization, residual gate, Q4 dispatch counts, graph reuse, and weight policy. These fields extend the v1 schema and keep existing records replayable. [Trace schema](schema/onyx/trace/v1/trace.proto) · [Inspect the actual DiT path](docs/NATIVE_TUNING.md#inspect-the-actual-dit-path)
- H3 W4 image editing accepts up to 16 ordered reference images through the CLI. [Setup and examples](docs/QUICKSTART.md#edit-with-reference-images)
- OnyxTileVAE adds fused decoder subgraphs and rolling image assembly on top of batched tiles. In a fixed-latent 4K decode on M5 Max, the median fell from 26.35 s to 18.87 s, with byte-identical PNGs. [OnyxTileVAE measurements](site/blog/posts/onyx-tile-vae.md)
- The default profile overlaps DiT weight reads with GPU work and persists DiT modulation tables across requests. The optional `m5-fast` profile uses M5 neural accelerators for Q4 linear layers and follows a separate numerical path. [Prefetch results](docs/OPTIMIZATION_CAMPAIGN.md#dit-weight-prefetch-on-m5-max) · [Cache behavior](docs/NATIVE_TUNING.md) · [Execution profiles](docs/PROFILES.md)
- OnyxAdaLN adds an opt-in in-place Metal residual gate and a standalone indexed RMSNorm option for text-only DiT. [Metal gate results](docs/OPTIMIZATION_CAMPAIGN.md#onyxadaln-in-place-gated-residual) · [Indexed RMSNorm results](docs/OPTIMIZATION_CAMPAIGN.md#indexed-rmsnorm-for-text-only-adaln)
- The DiT trace change passed bitwise latent and PNG checks on a pinned 1024×1024 request. The integrated build passed 26 native tests and 82 Python tests. The clean stock-path repeat measured 17.13 s on main and 17.20 s with the new counters. Both outputs matched in all 12 timed requests. [Release validation](benchmarks/results/m5-max-36gb-release-050-main-parity.json)

- Single-image generation and replay accept `--priority performance` and `--priority low-memory`. The DiT record includes the requested priority and effective submission depth. [Execution priorities](docs/PROFILES.md#user-priorities)

## Earlier releases

[GitHub Releases](https://github.com/phantom5125/onyx-infer/releases)
