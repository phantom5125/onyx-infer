# VAE output projection screen

Issue [#52](https://github.com/phantom5125/onyx-infer/issues/52), 2026-12-12, base 0059ecb. Goal: reduce the measured 2.929 s of FFN output projection time within a 12.123 s 4K tile decoder with BF16 FFN inputs. The prior FP32 control spent 2.506 of 15.874 s in the same operation. These are single-run sizing observations.

Use the H3 W4 resident decoder, fixed profile matrix latents for seed 42, 25 tiles per batch, 261 tokens per tile, and the existing bf16-ffn input path. Test only ff.w2, [rows,4096] times [1024,4096] transposed. Allow BF16 activation and cached weight buffers in a private diagnostic build. Require FP32 accumulation, bias, result and residual. Preserve all other math, contracts and model layout. Count first-use conversion and synchronous completion in VAE time. Do not enable the candidate in the shipped runtime.

Run Release CTest and Python tests before comparing. Use a fixed-latent FP32 reference, bf16-ffn control A and candidate B. Require deterministic repeats within each mode and matching control hashes. Reject nonfinite values, obvious new seam artifacts, PSNR below 40 dB versus A or maximum absolute 8-bit channel error over 32. Test both the normal and partial final batches. Inspect gradients and edges separately. A numerical screen is not sufficient for promotion.

Run the fixed-latent 4K VAE in fresh processes with ONYX_PROFILE=1 and the existing performance priority. Warm both arms. Rotate ABBA / BAAB / ABBA on the same binary. Report median of block medians, cumulative projection and first-use cost, physical peak, swap and request wall time. Repeat unstable blocks on positive swap, overlap or greater than 5% spread. Require repeatable reduction in both VAE and projection timings and satisfactory image checks before any full generation test. A changed PNG is ineligible as an exact replacement. Any new numerical profile needs separate validation and explicit identity. Stop after two misses or eight total episodes across this campaign.

## Episode 1, 2026-12-12

REJECTED for transparent use. On M5 Max 36 GiB, the temporary Metal 4 probe packed activations per call and weights on first use, multiplied 64×64 output tiles with BF16 operands and FP32 accumulation, then added FP32 bias. Each process initialized the pipelines on demand and waited for each projection. In 441 tiles (17 full batches plus 16 tiles), the first 24 calls took 0.193 → 0.112 s including first use. Across 432 calls the projection measured 3.648 → 1.620 s. VAE time fell in all three blocks, 15.569 → 15.375 s overall. The 1.25% reduction is smaller than the candidate's 2.97% spread. Peak footprint rose 2.55 → 2.79 GiB. Three 1K series failed the 5% spread gate.

The fixed 4K latent gave 60.11 dB PSNR against A with maximum channel difference 4. The 1K Moka lettering case gave 62.94 dB with maximum difference 3. Both controls repeated within their own modes. The candidate changed the PNG. Keep the existing numerical identities and remove the probe. A broader profile requires quality validation and a full-generation speed comparison.

[Samples and pixel errors](../benchmarks/results/m5-max-36gb-vae-w2-v1.json)

## Validation protocol

Build Release and run `ctest --test-dir .build --output-on-failure` and `.venv/bin/python -m pytest`. For each fixed profile-matrix latent, run a fresh process with `ONYX_PROFILE=1`, the native `vae` stage, the same VAE model and config, `--profile performance --weights resident` and either `--vae-precision fp32` (F) or `--vae-precision bf16-ffn` (A). B added the temporary output kernel to A. Only F and A are available in the shipped binary. Process peak is from macOS time -l. Pixel differences use RGB channel values from decoded PNGs. Dark pixels have all control channels below 64. Edge samples use a horizontal channel jump above 32. Overlap includes the 64-pixel bands where adjacent tiles intersect.

For a second 4K input, the teapot parity run in the [buffer experiment](contract-dit-buffer-pool.md) supplied the exact release latent and FP32 PNG. Independent control and candidate decodes of that latent measured 67.84 dB PSNR, maximum absolute RGB channel difference 1 and overlap-band mean absolute error 0.0098. This single pair is a quality check only.

A visual review of the 4K teapot previews found no obvious new discontinuity at the handle, specular highlights or table edges. The Moka poster retained legible lettering. A custom Onyx process outside the process-name filter ran during the teapot re-decode. Exclude both teapot decodes from performance comparisons.
