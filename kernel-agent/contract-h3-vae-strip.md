# Task Contract: H3 VAE rolling-strip assembly

- Task name: `h3-vae-strip-v1`
- Objective: Bound the remaining 4K VAE CPU assembly opportunity after #7. Its prior matched batch-25 fixed-latent comparison measured the current VAE stage at 16.93 s median. Separate latent tile packing, decoder, rolling strip assembly, and PNG encoding on main `09b9438` before adding a GPU path.
- Inputs and output: Use the existing FP32 latent fixture, resident VAE weights, batch 25, and 4096² output. Preserve existing tile geometry and vertical-before-horizontal FP32 overlap, RGB8 conversion and exact PNG.
- Constraints: Stage-only profiling under `ONYX_PROFILE`; no changes to reported stage latency for unprofiled runs or the numeric path. The sum of measured packing plus assembly is an upper bound on the gain from moving this work to the GPU before dispatch and synchronization costs.
- Validation: Release native build and full CTest. Compare profiled output with the same executable without profiling; require identical PNG SHA-256.
- Evaluation: Report raw 4K fixed-latent observations and fractions of VAE time. Try GPU assembly only if measured assembly is a material part of this stage. If eligible, use matched ABBA, require an exact PNG, and check rectangular images and partial batches before considering promotion.

## Diagnostic result (2026-12-01)

Rejected as an optimization target: the 4096² fixture executes 441 tiles in 18 batches. Across three profiled runs, CPU tile packing and rolling assembly accounted for 0.36% of VAE wall time at the median. Decoder time was 16.30 s and PNG output 0.951 s at the median. Raw linear graphs alone accounted for 11.90 s at the median, supporting a projection-first investigation for #27.

Profiling-on and profiling-off runs produced the same PNG hash at each of 1024² and 4096². Release CTest passed 25/25. The baseline path remains in use. The new breakdown is emitted with `ONYX_PROFILE`. Evidence is in `benchmarks/results/m5-max-36gb-h3-vae-strip-v1.json`.

## 0.5.0 profiling validation

The diagnostic was carried forward to the `586e304` tree. The clock starts inside each batch pool so releasing the previous decoder buffers is outside packing and assembly. The profile-on and profile-off PNG hashes matched at 4096² (441 tiles, batch 25) and 640×1024 (batch 1 and batch 25, including a partial batch). The 4096² PNG also matched the archived baseline. All 26 native tests passed, including the real-weight and MLX probes.

## Integration with the v0.5.3 decoder

The original executable and the updated decoder with profiling on and off produced identical PNG bytes within each of three fixed-latent cases. These cover 1024² FP32, 1024² BF16 FFN, and 4096² FP32, all with batch 25. The stage retained the requested numeric path. The 4K diagnostic measured 1.46 ms packing, 66.13 ms assembly, 16.324 s decoder time and 0.900 s PNG time. Packing plus assembly was 0.39% of 17.345 s. Each mode was sampled once for parity. No speedup is claimed. See `integration_053` in the linked measurements.
