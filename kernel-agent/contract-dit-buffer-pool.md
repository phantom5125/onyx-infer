# Bounded reuse of streamed DiT buffers

Issues [#28](https://github.com/phantom5125/onyx-infer/issues/28) and [#10](https://github.com/phantom5125/onyx-infer/issues/10), 2026-12-12. On 0059ecb, the [earlier 1K attribution](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json) found 51.5 ms median accumulated allocation and 8.558 s accumulated pread in the M5 Max 36 GiB performance path. Both can overlap GPU work. Test whether recycling shared buffers also reduces page allocation inside pread.

Use teapot-1024, H3 W4, seed 42 and warm modulation. Hold the weight cache at zero, two reader threads, one-block lookahead, the first-scan FC1 schedule, 1,200 NAX plus eight MPSGraph projections and graph depth two. Compare A (one allocation per read) to B (up to 768 MiB of reusable shared storage). Reuse only four per-block projection weights by exact byte length. Exclude scales, norms and every other weight. Pool allocation is bounded across free, queued, active and in-flight buffers. Never lease a block again until the command buffer that consumed it has completed. Returning from the second deferred graph submission proves that the previous block has completed. Drain the last block at step end. A budget overflow must fail the experiment before allocating. The limit covers pooled storage only, not the whole process or all weight storage.

Use a private Release build and CTest including a real pack. Exercise insufficient budget, stress depth two, and check dispatch, exact 59,514,797,120 bytes and both original image and latent SHA-256 on every warm request. Warm both arms and rotate ABBA / BAAB / ABBA. Reject on positive swap, process overlap, spread above 5%, increased peak physical footprint beyond 5% or inconsistent wall/DiT improvement across blocks. Capture allocation and wait times separately from throughput. No M4 conclusion or default based on a 1K control. A 4K parity check is required before considering wider use.

## Episode 2, 2026-12-12

REJECTED. A private pool used 578,027,520 bytes in 12 allocations, with 1,188 reuses in every measured B request. A one-byte cap failed before the first projection allocation. The short-read retry experiment exposed a stale pending key in the underlying store, tracked in [#55](https://github.com/phantom5125/onyx-infer/issues/55).

On M5 Max 36 GiB the three 1K paired blocks gave 11.651 → 11.500 s wall and 7.625 → 7.566 s DiT, with matching PNG and latent hashes. Two of three DiT blocks regressed. Exposed prefetch wait increased from 1.803 to 1.849 s. The separate profiled pair reduced cumulative background allocation time from 51.49 to 17.36 ms. These include non-pooled reads and overlap execution. Keep the existing allocation policy.

[Samples and counters](../benchmarks/results/m5-max-36gb-dit-buffer-pool-v1.json)

## Validation protocol

Build Release, run `ctest --test-dir .build --output-on-failure` and `.venv/bin/python -m pytest`. Run the performance arm of `benchmarks/run_release_benchmarks.py` with the 1024² teapot request, H3 W4, dense attention, FP32 VAE and a shared modulation cache. Only the private binary could toggle the pool. Use `ONYX_DIT_WEIGHT_PROFILE=1` for separate diagnostic runs. After two interrupted attempts with concurrent native processes, repeat the whole series. Exclude both warmups, including one with a positive swap delta. All twelve timing samples have zero swap growth and no overlapping native process.

The additional 4096² request used the same 12 buffers for 1,200 projections and read 59,514,797,120 bytes. The latent and FP32 VAE PNG both matched the published hashes. Another generation overlapped this request and system swap grew by 5,933,236,224 bytes. Use this sample only to check output and counters. Its timings and footprint cannot establish 4K performance or memory safety on a constrained device.
