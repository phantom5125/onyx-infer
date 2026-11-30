# Task contract for Q4 linear on the M5 Max

- The framework baseline is native H3 W4 on the 36 GiB M5 Max, with the `max-quality` profile, six PDD steps, and a warm modulation cache. [Issue #18](https://github.com/phantom5125/onyx-infer/issues/18)
- The profiled default at `d525893` took 18.71 s per 1024² image and attributed 11.41 s to 1,208 Q4 linear calls. The [previous real-weight comparison](../benchmarks/results/campaign-20261123/round4-nax-q4-kernel.json) measured an optional BF16 affine NAX path and a 1.08× end-to-end speedup with changed numerics. Remeasure the production operator path after the framework trials and use the fastest passing baseline for this episode.
- Inputs use BF16 activations, `Q4S64` weights with low nibble first and zero point 8, FP32 scales per 64 weights, and the existing packed weight layout. The output is BF16 with FP32 accumulation. Typical shapes at 1024² use roughly 1,093 rows. Exercise QKV `(N,K) = (21504,5376)`, out projection `(5376,7168)`, FFN expansion `(28672,5376)` and FFN contraction `(5376,14336)`.
- The initial candidate should unpack `(nibble - 8) * scale_f32` and round the product once to BF16. It should use the existing supported, aligned NAX tile and retain the MPSGraph fallback for unsupported device, dtype, shape, group and alignment combinations. Keep model packing and output shape unchanged. The previous double-buffered affine NAX path remains a reference for separating the dequantization change from the matrix primitive.
- For a sampled CPU reference, first compute each effective weight as the BF16 rounding of the FP32 dequantized value, then accumulate products in FP64 to get the expected result. All checked results must be finite and satisfy `abs(actual - expected) <= 0.05 + 0.005 * abs(expected)`. Compare observed error relative to the same incumbent and keep the candidate within twice its maximum relative error. Include a one-row case, a ragged row tile, and fallback coverage for incompatible inner dimensions or groups.
- Build in Release mode and run full native CTest. Measure warmed real-weight times through `GraphSession::linear` in at least three ABBA/BAAB/ABBA blocks. Treat a block-median spread over 5% as drift requiring a rerun. Time unprofiled whole-image requests at the normal entry point, holding the framework configuration, weights, schedule and prompt fixed.
- Promotion requires a repeatable improvement with no CTest or numeric failures and identical latent and PNG hashes. A candidate that changes output hashes may be recorded with image metrics and its operator evidence. Keep it out of the accepted preset.

## Prior evidence and scope

Earlier Onyx work measured a slowdown from small software-pipeline K tiles and extra FP16 conversions. Public SIMD-group matrix instructions and the M5 Neural Accelerator use different interfaces. The existing staged NAX kernel moves weights through threadgroup memory, so this episode can test the original FP32 scales without assuming a public register-only matrix API. MLX small-M split-K results apply to the text encoder's short-token regime. The DiT projection shapes should be measured separately. [Onyx Q4 archive](../benchmarks/kernel-experiments/q4-mma-v1.md) · [MLX split-K implementation](https://github.com/ml-explore/mlx/pull/3120)

Apple subsequently exposed directly initialized cooperative tensors as `matmul2d` inputs in Metal 4.1. The local Metal compiler and macOS 27 SDK can compile that API, which permits a separate register-path test with the original W4S64 pack. The implementation uses one SIMD group per output tile and unpacks nibbles with the original FP32 scales. [Metal TensorOps](https://developer.apple.com/videos/play/wwdc2026/330/)

## E1. Cooperative right input (2026-11-28)

Rejected for latency. The 32 × 32 × 64 tile at real H3 QKV shape `1093 × 21504 × 5376` matched all 23,503,872 baseline BF16 values. Sampled maximum absolute error against the BF16-dequantized CPU reference was 0.01483 in both arms. The medians of the three pair blocks were 8.71 ms for MPSGraph and 12.46 ms for this tile. The other three tiles were 12.47, 18.51 and 19.03 ms. The successful bitwise test establishes that the public Metal 4.1 API can express the original Onyx dequantization. The measured latency keeps this variant out of native generation. [Samples](../benchmarks/results/m5-max-36gb-graph-critical-path-v1.json)

## E2. Operand layout and staged FP32 scales (2026-11-28)

The `W × Xᵀ` cooperative-left variants matched the QKV reference bytes with the original weight scales. Their medians ranged from 13.62 to 67.40 ms. The staged 64 × 64 × 64 kernel instead shares each block of dequantized weights across four SIMD groups. It uses the existing MLX NAX machinery with a symmetric FP32-scale load and a single BF16 rounding point, preserving the physical W4 file layout.

| 1,093-row projection | MPSGraph median | Staged median | BF16 output comparison |
| --- | ---: | ---: | --- |
| QKV | 8.637 ms | 6.096 ms | 23,503,872 identical |
| Attention output | 3.039 ms | 2.157 ms | 5,875,968 identical |
| FFN expansion | 11.667 ms | 8.299 ms | 31,338,496 identical |
| FFN contraction | 6.167 ms | 3.991 ms | 5,875,968 identical |

The 1-row attention projection produced four BF16 differences in both custom layouts and passed the sampled CPU-reference tolerance. Native dispatch therefore uses a minimum of 256 rows, BF16 input, matching alignments, group size 64, and no bias. Native CTest exercises the large aligned dispatch and the small or unaligned fallbacks. [Samples](../benchmarks/results/m5-max-36gb-graph-critical-path-v1.json)

Promoted as an opt-in candidate. The native H3 run exercised the FP32-scale path 1,200 times, with identical latent and PNG output hashes across the three full 1024² ABBA/BAAB/ABBA comparison blocks. The combined candidate measured 17.661 → 10.930 s in generation and 14.013 → 7.306 s in DiT. CTest passed 25/25. The candidate includes the framework batching and Metal gate changes, so those end-to-end deltas describe the combined path. [Native samples](../benchmarks/results/m5-max-36gb-graph-critical-path-v1.json)

## E3. 4K projection layout (2026-11-29)

Keep the staged dispatch for the tested combined path. At 16,453 rows, transposing the MPSGraph contraction measured 93.404 ms against 93.727 ms staged NAX for QKV, and 124.307 ms against 124.649 ms staged NAX for FFN expansion. QKV and FFN expansion matched all 353,805,312 and 471,740,416 BF16 cells respectively. The layout change offered less than 0.35 ms per projection, within the observed timing spread. The clean native 4K pair preserved both output hashes and measured 221.774 → 174.661 s end to end. The separate stock profile attributed 69.79 s to fused QKV attention graphs at this size. [4K evidence](../benchmarks/results/m5-max-36gb-graph-critical-path-v1.json)
