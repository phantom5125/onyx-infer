# Foreground waits and read phases

Issues [#10](https://github.com/phantom5125/onyx-infer/issues/10) and [#28](https://github.com/phantom5125/onyx-infer/issues/28). Port the diagnostic part of PR #17 to the scheduling order in #45. Split synchronous and prefetched allocation and pread timings, distinguish direct reads from blocked foreground consumers, and record the individual tensor and sampling step. Measure the queue drain separately. Preserve the existing zero-cache streaming policy, six PDD steps, memory layout, buffer ownership and numerical path.

Run Release CTest with the real Q4 fixture and Python tests first. Then run the H3 W4 1024² teapot, seed 42, on M5 Max 36 GiB. Require exactly matching PNG and latent digests with profiling on and off. On warm modulation hits, verify the byte total against 59,514,797,120 and reconcile phase counters with the store. Record waits, observed dispatch, wall time, peak footprint and swap. Reader time can overlap GPU work. These attribution checks cannot establish speedup or justify buffer reuse. Stop on a parity mismatch. No policy promotion in this experiment.

## Result on 7bac97c

One warmup and four warm requests, including one control without diagnostics, all matched the reference latent and PNG. No request increased swap or overlapped another native job. The three profiled runs had median wall time 10.937 s, DiT 7.161 s and DiT peak physical footprint 4.95 GiB. Each reconciled 34 direct and 2,612 background reads totaling 59,514,797,120 bytes. Cumulative allocation and pread medians were 51.5 ms and 8.558 s. Reader time overlaps and cannot be interpreted as recoverable latency.

The median observed wait was 1.504 s. In the middle run, waits recorded against QKV, Q/K norms and FC2 totaled 565, 455 and 307 ms respectively. These are consumption sites. A small tensor can wait behind a large read. A separate ordering experiment must verify wall time before any change. The existing budget remains zero and no buffer pool was added. [Samples and per-tensor data](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json)
