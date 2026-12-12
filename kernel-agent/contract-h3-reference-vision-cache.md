# Task Contract for H3 reference vision reuse

- Issue [#25](https://github.com/phantom5125/onyx-infer/issues/25).
- Baseline. The December 1 local screen on `09b9438` measured 2.686 seconds for two-reference preparation without a cache and 2.135 seconds with hits. The cached and uncached full-image pair had identical latent and PNG SHA-256. Recheck on the tree of `586e304`.
- Inputs and output. Reuse the merged BF16 vision features, three BF16 DeepStack arrays and their grid. Reassemble tokens, positions and reference VAE latents in request order. The VAE and its RNG stay on the existing path.
- Constraints. Use the existing `performance` priority for automatic local reuse. Key the cache by the reference contents and local weight, preprocessing and numerical identity. Bound completed entries to 512 MiB. Cache write or eviction errors must leave generation usable.
- Correctness. Require byte-identical conditioning artifacts with a changed prompt and reversed references. Require identical latent and PNG hashes between a cold and warm full-image run. Test invalidated weights, modified images, corrupted entries and concurrent writers.
- Evaluation. Use two real gallery references, three ABBA blocks after warmup and a 5% limit on each arm's between-block drift. Compare full reference preparation time. Treat the single cold/warm end-to-end pair as a correctness check.
- Promotion. Keep the change only if the reference preparation median improves, the correctness checks pass, and the regression suite passes.

## E1. Vision reuse under the performance priority, 2026-12-01

Promoted as a local candidate. On the `586e304` tree, warm reference preparation improved from 2.717 to 2.157 seconds (20.6%) with block drift of 0.26% and 0.33%. All twelve measured preparations produced identical tokens, vision features and reference latents after changing the prompt and reversing the images. The same two-reference 1024² request through `--priority performance` went from zero to two cache hits and preserved the native DiT latent and PNG hashes. The full-image pair establishes correctness. [Samples](../benchmarks/results/m5-max-36gb-h3-reference-vision-cache-v2.json)

## Integration with the v0.5.3 runtime

Three rotated blocks on M5 Max measured 2.752 s without reuse and 2.192 s with two cache hits. Median spreads were 0.71% and 1.18%. All twelve measured requests produced identical conditioning files. The separate 1024² Moka pot replay on the 2915000 runtime produced identical latent and PNG hashes with the original launcher and the cache-enabled launcher. The full-image pair checks correctness only. [Raw integration samples](../benchmarks/results/m5-max-36gb-reference-cache-053.json)
