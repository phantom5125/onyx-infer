# Task Contract: H3 VAE mixed-precision FFN projection

- Task name: `h3-vae-bf16-v1`
- Baseline: The #26 batch-25 fixed-latent profiler on main `09b9438` measured 16.30 s for 4K decoder execution and 11.90 s in FP32 raw linear graphs at the median. The large FFN input projection has 8,192 FP32 output channels and 1,024 input channels.
- Objective: Screen an alternate numerical path for the FFN input projection. Test casting operands to BF16 inside the graph and converting the matmul result back to FP32 before adding bias. The graph API does not expose the internal accumulator precision. All other decoder operations retain FP32 during the first episode.
- Inputs and output: Use the shipping VAE weights and rolling-strip output. Test fixed FP32 H3 latents at 1024² and 4096² with batch 25 and resident weights. The opt-in candidate uses a distinct VAE numeric identity in its stage output.
- Correctness: Require independently repeatable PNG hashes per resolution and mode. For the first screen require PSNR ≥ 40 dB, luminance SSIM ≥ 0.99 and bounded RGB8 error (99th percentile ≤ 3 levels). Check the image and overlap seams before considering even opt-in adoption. Arithmetic changes require additional content and whole-generation validation.
- Validation: Release native build, full CTest, and fixed-latent PNG comparisons. Compare with unprofiled same-binary baseline and three ABBA blocks per target shape, rejecting either arm above 5% block-median drift.
- Promotion: Require lower 4K VAE latency and no material 1K regression, with quality and repeatability gates passing. Require whole-generation and memory evidence before a default change.

## E1 — BF16 FFN input matmul (2026-12-01)

Promoted as an opt-in candidate on M5 Max. The fixed-latent VAE median fell from 16.830 to 13.563 s at 4096² and from 1.229 to 1.062 s at 1024². The 4K VAE peak physical footprint increased by approximately 29 MiB. The first two 1024² timing batches exceeded the drift bound and were excluded. Repeating ABBA three times per block resolved the 1024² gate. Release CTest passed 25/25.

At 4K the RGB8 maximum difference was two levels and luminance SSIM was 0.999995. PNG hashes repeat within each numerical path. The 1024² teapot and one-reference moka-pot complete-generation pairs preserved their individual DiT latent hashes, with RGB SSIM of 0.999952 and 0.999985 respectively. They provide correctness evidence. End-to-end speed remains unmeasured with a valid paired timing design.

Run the native `vae` stage with `ONYX_VAE_BATCH=25` and set `ONYX_VAE_BF16_FFN_INPUT=0` or `1` for the FP32 and candidate arms. Use the same Release binary, FP32 latent, H3 VAE safetensors, VAE config, `--profile max-quality`, and `--weights resident` in both arms. The candidate stage reports `vae.ffn-input.bf16-matmul.v1` and produces a distinct PNG hash. [Raw samples](../benchmarks/results/m5-max-36gb-h3-vae-bf16-v1.json)

## 0.5.0 end-to-end replay result

The `586e304` tree with the experimental projection passed all 26 CTests. The 1024² teapot on M5 Max measured 11.513 s (FP32) and 11.378 s (BF16) in complete process wall time, with six samples per arm and respective block spreads of 1.95% and 0.53%. Each of the three blocks favored BF16. The BF16 VAE-stage spread was 8.67%, above the 5% gate for a separate stage timing claim from this run.

The DiT latent SHA-256 matched in every sample. PNG hashes repeated within each numerical path and differed across paths. RGB SSIM was 0.9999524, PSNR was 66.78 dB, and the largest RGB8 delta was one level. The 4K fixed-latent gain stays a stage-level result. Keep BF16 experimental while the two paths produce distinct outputs. [Measurements](../benchmarks/results/m5-max-36gb-h3-vae-bf16-v1.json)

## E2 release qualification

The v0.5.1 performance run recorded 176.095 s for the 4096² launcher and 21.091 s for its VAE stage. Use the next release candidate for both comparison arms. Expose the FFN-input projection as `--vae-precision bf16-ffn`, record the native numerical identity in replay, and retain FP32 as the generation default. Measure the same H3 W4 package at 1024² and 4096² with six PDD evaluations, warm modulation, the `performance` priority and batch 25. Use three warm ABBA/BAAB/ABBA blocks with the same binary. Record launcher wall time, VAE wall time, sampled process-tree physical footprint and swap. Require lower median 4K VAE and complete-image latency with stable block measurements and no material 1K regression. Require identical DiT latent hashes across arms, repeatable PNGs within each numerical identity and the E1 image thresholds across paired requests. Check high-frequency content and tile overlap. Keep the FP32 release-priority measurements and comparison evidence tied to the measured source revision.

## E3 fused FFN input projection and activation screen

The first 0.5.2 candidate recorded 21.161 s for the 4K FP32 VAE stage and 22.091 and 22.059 s for the adjacent BF16 stages. These initial runs motivate a follow-up while the interleaved comparison continues. Flatten batch and token rows for the BF16 input projection and encode FP32 bias and gated activation in the same MPSGraph to reduce synchronization and temporary output traffic. Reuse the FP32 decoder path in the same build as the baseline. Use a distinct numerical identity, the same VAE and latent bytes, and batch 25. Apply the E1 quality gate to both resolutions and require a strict 4K isolated improvement before repeating the E2 whole-generation validation. Verify the full CTest and Python suites.

The first 4K whole-image ABBA block measured 172.393 s with FP32 and 173.559 s with the unfused BF16 projection. The corresponding VAE stage medians were 20.997 and 22.075 s. The first block was retained as a screening result and the campaign moved to the fused projection.

The fused candidate passed three isolated blocks per resolution. Native VAE medians were 16.407 to 10.733 s at 4096² and 1.198 to 0.870 s at 1024². The 4K block drift was below 0.65% for both arms. The largest RGB8 difference was two levels and 4K luminance SSIM was 0.999997. Release CTest passed 27/27 and Python passed 89/89. [Screening data](../benchmarks/results/m5-max-36gb-h3-vae-052-screen-v2.json)

## 0.5.2 release qualification

Promoted the fused projection and gate as the experimental `--vae-precision bf16-ffn` path. On the measured 0.5.2 build, six samples per precision put the 4096² launcher median at 171.552 s for FP32 and 166.154 s for BF16. The decoder medians were 20.421 and 15.003 s. All four 4K wall and decoder block spreads stayed below 1%. Process-tree physical footprint was approximately 13.24 and 13.23 GiB, respectively, and swap stayed constant. The 1024² launcher medians were 11.011 and 10.799 s. The 1024² BF16 decoder-stage block spread was 6.12%.

The 4K teapot DiT latent hashes matched. PNG hashes repeated within each numerical path. The largest 4K RGB8 difference was one level, including tile overlaps, with luminance SSIM 0.999955. The lettered moka-pot and rectangular reference-edit replays passed the quality contract, preserved the matching DiT latents and recorded the actual VAE numerical path. FP32 replay also matched the v0.5.1 latent and PNG hashes. [Release measurements](../benchmarks/results/current-release.json)
