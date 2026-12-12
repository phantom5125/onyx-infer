# Foreground waits and read phases

Issues [#10](https://github.com/phantom5125/onyx-infer/issues/10) and [#28](https://github.com/phantom5125/onyx-infer/issues/28). Port the diagnostic part of PR #17 to the scheduling order in #45. Split synchronous and prefetched allocation and pread timings, distinguish direct reads from blocked foreground consumers, and record the individual tensor and sampling step. Measure the queue drain separately. Preserve the existing zero-cache streaming policy, six PDD steps, memory layout, buffer ownership and numerical path.

Run Release CTest with the real Q4 fixture and Python tests first. Then run the H3 W4 1024² teapot, seed 42, on M5 Max 36 GiB. Require exactly matching PNG and latent digests with profiling on and off. On warm modulation hits, verify the byte total against 59,514,797,120 and reconcile phase counters with the store. Record waits, observed dispatch, wall time, peak footprint and swap. Reader time can overlap GPU work. These attribution checks cannot establish speedup or justify buffer reuse. Stop on a parity mismatch. No policy promotion in this experiment.

## Result on 7bac97c

One warmup and four warm requests, including one control without diagnostics, all matched the reference latent and PNG. No request increased swap or overlapped another native job. The three profiled runs had median wall time 10.937 s, DiT 7.161 s and DiT peak physical footprint 4.95 GiB. Each reconciled 34 direct and 2,612 background reads totaling 59,514,797,120 bytes. Cumulative allocation and pread medians were 51.5 ms and 8.558 s. Reader time overlaps and cannot be interpreted as recoverable latency.

The median observed wait was 1.504 s. In the middle run, waits recorded against QKV, Q/K norms and FC2 totaled 565, 455 and 307 ms respectively. These are consumption sites. A small tensor can wait behind a large read. A separate ordering experiment must verify wall time before any change. The existing budget remains zero and no buffer pool was added. [Samples and per-tensor data](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json)

## Live payload extension, 2026-12-12

Issue [#60](https://github.com/phantom5125/onyx-infer/issues/60), base c3a2b0b. Measure current and peak transformer payload separately from cumulative read volume (59,514,797,120 bytes in the warm 1K control), cache occupancy and physical process memory. Count each successful shared buffer allocation in WeightStore::read once, including scales and background reads. Keep the charge until the last reference releases the Metal buffer, even after cache eviction or store destruction. Cover short reads and empty profile state. Leave the default path free of per-buffer accounting and preserve the boundaries of allocation and pread timers.

Build Release, run the full CTest and Python suites and compare unprofiled and profiled 1K teapot requests with the same warmed modulation cache. Require matching control latent/PNG hashes, Q4 dispatch, read bytes and no overlap. Validate live counts on a small real pack with overlapping, held and released tensors. Report instrumentation only, without any inference speed claim.

### Live payload result

The [warm H3 W4 measurement](../benchmarks/results/m5-max-36gb-dit-live-payload-v1.json) on M5 Max 36 GiB, 1024² teapot seed 42, read 59,514,797,120 bytes in both runs. The profile reported 1,885,547,584 bytes at peak and 1,307,464,768 bytes at the final snapshot. The PNG, latent and 1,200 NAX plus eight MPSGraph calls matched the control. The Q4 fixture retained 2,621,440 scale bytes after the 20,971,520-byte weight was released. The pipeline observed a 23,592,960-byte peak. Attribution runs are excluded from speed comparisons.
