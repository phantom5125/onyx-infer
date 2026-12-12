# Bounded reference graph submission

Issue [#44](https://github.com/phantom5125/onyx-infer/issues/44). Baseline 489928e excludes reference edits from the integrated text-only fast path. The earlier two-image Moka edit in #36 spent 53.161 s in DiT. Use a single 1024² teapot reference from site/assets/gallery/teapot-1024.jpg and the teapot-1024 seed-42 request to isolate submission cost. The two-image timing is context only.

On M5 Max 36 GiB, H3 W4 performance priority, six PDD evaluations and FP32 VAE, compare synchronous execution (A) with two-deep graph submission (B). Preserve the MPSGraph W4 projections, gathered modulation, reference order, attention, masks, reference noise and target RNG. Do not enable NAX or change gating. Check Release CTest and Python tests first. Use one build, private vision and modulation caches and one warmup per arm. Compare SHA-256 digests of the vision and reference tensors, generated latent and PNG on every request. Stop on any mismatch.

Run ABBA, BAAB and ABBA. Reject a whole block with a positive swap delta or foreign native job. Require stable block medians (spread below 5%), lower median wall and DiT time, matching weight bytes and Q4 dispatch counts. Report peak physical footprint. Test changed prompts, lettering and reordered references before any change in defaults. Keep all other paths unchanged. Limit this direction to eight episodes and stop after two consecutive misses.

## Result

Promote B for the measured performance path only. A 1024² output with one 32×32 reference patch grid and at most 1,185 conditioning tokens can use two in-flight graph submissions on an Apple M5 Max with at least 36 GiB and MPSGraph linears. The teapot and lettering prompts produced 1,100 and 1,185 conditioning tokens. Multi-image requests use the existing synchronous path. Gathered modulation remains unchanged.

Three paired blocks measured 35.491 to 29.421 s wall and 29.555 to 23.489 s DiT. DiT physical peak grew from 7.30 to 10.15 GiB. The sampled process tree peaked at 10.84 GiB for both arms. Each measured run read 59,516,883,008 bytes with 1,208 MPSGraph Q4 dispatches. No measured run increased swap or overlapped a foreign job. All 14 runs including warmups matched conditioning tensors, latent and PNG. The final build also reproduced both orders of the two-image lettering request, with the original order compared against the #36 replay.

Use the [raw samples and selected checks](../benchmarks/results/m5-max-36gb-reference-graph-v1.json) for scope and hashes. The comparison build used a temporary depth selector on 489928e. Reproduce the two behaviors with the parent and selected code under the same performance priority. Supply the gallery teapot JPEG as the only reference. Warm the vision and modulation caches first.
