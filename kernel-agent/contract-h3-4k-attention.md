# Task Contract for H3 4K DiT attention

- Target. Issue #22 on M5 Max 36 GiB, native MiniMax-H3-Image W4S64, batch one, six PDD evaluations. Baseline is v0.5.2 with performance priority, depth two, warm modulation, and FP32 VAE. Its checked-in 4K performance samples give a 171.7 s launcher median. The separate November stock profile measured 69.79 s in the fused attention graph. A rejected 16,453-token synthetic replacement measured 220.319 ms for the full MPSGraph region and 249.279 ms with a separate preparation graph and dense 64×32 NAX SDPA.
- Input. Capture packed BF16 QKV, Q/K RMSNorm weights and 96-lane RoPE tables from the first block of a native request using the regular W4 weights. Preserve 56 heads of width 128, the text and reference prefix, and the partial tail. Use the incumbent equations to prepare the comparator inputs.
- Output. BF16 token-major attention with FP32 online softmax. For real sampled rows, require a finite output, absolute error within 0.02 + 0.016 × the absolute reference output and RMSE at most 0.008 against a double-precision masked reference. Also compare dense and block-list outputs using the same mask.
- Kernel screen. Compare all-visible unmasked MPSGraph, Boolean-mask NAX, and list-based NAX over identical captured inputs. Warm each arm and rotate at least three ABBA blocks. Report both Metal execution and the full region including layout, mask or list materialization, and any selector. Reject timing batches with more than 5% per-arm block drift. Screen 1K, native 4K, and the reference-extended 4K shape.
- End-to-end gate. An opt-in candidate uses a distinct numerical identity and repeats its PNG and latent hashes. Require launcher and DiT improvement in each of three rotated 4K blocks, with at most 5% within-arm block drift over the same build. Require no positive swap delta and allow at most a 5% increase in median peak DiT and process-tree physical footprint. Check a photographed object, a lettered diagram, and a detail-rich subject using matched prompts and seeds, with luminance SSIM at least 0.95 and visual parity for layout, lettering, and texture. Retain the dense default for verified replay and hardware fallback.
- Scope and budget. Work from the v0.5.2 tag. Reuse the vendored Steel online softmax. Keep packaging, DiT sampling, and VAE settings fixed for paired tests. Budget eight episodes and review after two consecutive episodes without a strict improvement.

## Prior dense screening

The 64×32 NAX candidate regressed at 16,453 and 17,477 tokens after including QKV preparation. The 64×64 alternative also regressed at 17,477 tokens. The archived depth-two trace recorded the SDPA pipeline name and could not measure its exclusive GPU intervals. Measure standalone GPU time and whole-image wall time under their own scopes.

## Block-list screening on captured QKV

The native capture produced 1,093 tokens at 1K, 16,453 at 4K and 18,508 with a reference at 4K. Text-only captures reported depth two and the FP32-scale NAX QKV projection. The reference capture matched the existing depth-zero MPSGraph path.

On 16,453 tokens, the fixed 26.16% key-block mask took 285.25 ms with the Boolean-mask NAX region and 98.46 ms with the block list. The list's standalone GPU median was 62.11 ms. The unmasked MPSGraph region measured 220.47 ms in that run. At 50.77% retention, the full block-list region took 146.90 ms. The list and Boolean-mask outputs had zero absolute difference at all measured densities and shapes. Sampled FP64 masked RMSE was below 0.002. The short 1K timing batches exceeded the drift limit and are retained as numerical coverage. [Raw screening data](../benchmarks/results/m5-max-36gb-h3-4k-attention-block-list-v1.json)

Use `benchmarks/capture_dit_attention.py` with the pinned case and W4 package. Replay with `onyx-dit-attention-probe CAPTURE PREFIX_TOKENS KEEP_PERCENT`. The captured tensors are required because the fixed-mask speed result describes actual native activations and shapes.

## Spatial selection quality screen

Start from the exact block-list kernel. Retain text and reference-prefix keys, keep dense query tiles that overlap the prefix, and preserve local image patches and distributed global blocks. Apply the prototype late in denoising first. Compare the recorded ordinary 4K generation path against the experimental path on the same build. Advance coverage only where text, layout and detail hold up under paired requests.

## Fused Q/K preparation and grouped attention

The first Metal preparation rounded intermediate BF16 operations and exceeded the error bound. The corrected implementation uses FP32 across each RMSNorm and rounds after multiplying by the norm weights. RoPE then uses FP32 before casting its result to BF16. The same-mask attention comparison against MPSGraph-prepared inputs had RMSE below 0.000043 on all tested shapes.

Processing seven heads per dispatch reuses a single QKV allocation and output buffer. Grouped results matched the all-head outputs byte for byte on 1K, 4K and reference-extended 4K. The three rotated 4K blocks at 26.16% retention measured 84.59 to 59.62 ms for the whole region, including preparation. The grouped command used 59.28 ms on the GPU. With every K/V block visible, the full region measured 223.84 ms for MPSGraph and 192.83 ms for grouped Metal.

The strongest footprint screen used grouped attention for all six steps. The first two keep every K/V block, followed by spatial radii of 48, 36, 24 and 12 patches. The teapot screen took 140.04 s with 11.32 GiB peak process-tree physical footprint and luminance SSIM 0.96227. The Moka pot blueprint holdout reached 0.71457. Its main title remained legible, with changes to the internal cross-section and dimension labels. Retain the dense graph for the first four steps and validate wider final-step masks on the paired holdouts. [Raw operator and screening results](../benchmarks/results/m5-max-36gb-h3-4k-attention-campaign-v1.json)

Pass `metal` after the keep percentage to compare the Metal preparation and grouped dispatch. The probe prints GPU time for the combined grouped command, region wall time, and per-arm rotated blocks. Separately timed mask creation describes the fixed probe input. The release runner reports the runtime spatial plan creation time in the DiT execution metadata.

## Release decision, December 7–10, 2026

The blueprint and detail holdouts passed with spatial radii of 48 and 32 in the final two evaluations. Moving early evaluations to the grouped Metal kernel with every K/V tile visible lowered blueprint SSIM to 0.73110. The release uses the original dense graph in the early evaluations.

The selected 0.5.3 build passed the five fixed-mask operator checks. Across three complete 4K blocks, wall and DiT medians improved in every block. Timing drift stayed below 5% and the accepted blocks had no positive system swap deltas. The 1K fallback and all dense release-priority samples repeated the v0.5.2 PNG and latent hashes. The lowest luminance SSIM among the three 4K cases was 0.98668. [Release measurements and quality checks](../benchmarks/results/current-release.json)
