# First-step Q/K normalization read order

Issue [#51](https://github.com/phantom5125/onyx-infer/issues/51). The middle profiled replay of 4db9f0b recorded 455 ms of foreground waiting at the Q and K normalization tensors. A consumer can block on earlier work in the FIFO. Test whether moving these small reads ahead of FC1 improves full-request latency on M5 Max 36 GiB.

Use Release, the H3 W4 teapot-1024 request, seed 42, six PDD evaluations, performance priority, default FP32 VAE and a warm modulation cache. After CTest and Python checks, warm both arms once, then run ABBA, BAAB and ABBA on one build without read profiling. A uses QKV, FC1, Q norm, K norm. B uses QKV, Q norm, K norm, FC1. Preserve the remaining queue, two readers, one-block lookahead, all later steps and all arithmetic.

Require release PNG and latent digests, 59,514,797,120 bytes, 1,200 NAX and eight MPSGraph Q4 projections on all warm samples. Replace a whole block on foreign generation or positive swap. Require spread under 5% per arm and lower wall and DiT medians in each paired block before promotion. Compare peak physical footprints. Stop this experiment after the paired comparison. Restore the incumbent if any acceptance gate fails.

## Result

Reject B. All three rotations passed the swap, overlap, hash, traffic and dispatch checks, but B lost two wall-time blocks. The median difference of 23 ms was smaller than the 3.78% and 1.64% across-block spreads. Paired block medians in seconds follow.

| Order | A wall | B wall | A DiT | B DiT |
| --- | ---: | ---: | ---: | ---: |
| ABBA | 11.6001 | 11.6790 | 7.6985 | 7.7113 |
| BAAB | 12.0490 | 11.8420 | 7.9558 | 7.8253 |
| ABBA | 11.8653 | 11.8736 | 7.8573 | 7.7683 |

The median of block medians was 11.8653 s versus 11.8420 s wall and 7.8573 s versus 7.7683 s DiT. Median DiT peak physical footprint was 4.73 versus 4.72 GiB. In a separate diagnostic pair, foreground waits on normalization tensors fell from 414 to 8 ms while waits on the attention output projection rose from 233 to 690 ms. The latter pair was profiled and excluded from timing decisions. Wait location alone does not establish a speedup. Compare only within this run, since host conditions differed from the earlier #45 measurement.

The experiment used a temporary selector on 4db9f0b. To reproduce B, move FC1 behind K norm in the first-scan vector only. The checked-in runtime retains A. [Raw timing and attribution samples](../benchmarks/results/m5-max-36gb-dit-norm-order-v1.json)
