# First-step DiT weight prefetch on M5 Max

Issue [#43](https://github.com/phantom5125/onyx-infer/issues/43). On e331f6e, test the first of six PDD evaluations at 1024² with the W4 pack, 69 text tokens and 1024 image patches. Use the existing device-checked performance path, zero resident weight budget and a warm modulation cache. The 0.5.3 diagnostic measured 1.528 s median prefetch wait. The separate step probe attributed 96.4% to step one. [Tensor data](../benchmarks/results/m5-max-36gb-first-step-attribution-v1.json)

Keep the W4S64 layouts, scales, BF16 activation path, graph depth two, two reader threads, 59,514,797,120 bytes read, 1200 NAX and eight MPSGraph Q4 projections. No operator or VAE arithmetic changes. A queues the next complete block. B allows one additional future block on the first evaluation. C moves FC1 up beside QKV in the first evaluation's FIFO without widening the queue. Both retain the normal step transition and later steps. Do not change the default based on exposed CPU wait.

Run a Release build, full CTest and Python checks, then warm each arm and use ABCCBA / CBAABC / ABCCBA with seed 42 and the teapot-1024 request. Each comparison projects to ABBA / BAAB / ABBA. Require exact release latent and PNG digests, matching dispatch and bytes, no foreign native activity or positive swap, and at most 5% spread of block medians per arm. Require strictly lower wall and DiT medians. Report peak physical memory. Stop if both schedules miss. Check another prompt and the 4K fallback before shipping a change.

## Episode 1. Two-block lookahead

Reject B. Whole-process time measured 11.020 s against A at 11.025 s, and the prefetch wait rose from 1.5505 to 1.5552 s. The extra queue slot lost to C in every paired rotation.

## Episode 2. Schedule FC1 immediately after QKV

The medians of the three paired block medians on the same test executable were as follows. Wall time includes Python startup and child-process completion. DiT peak is the physical footprint from the native child, measured with macOS time -l.

| Arm | Wall (s) | DiT (s) | First step wait (ms) | DiT peak (GiB) |
| --- | ---: | ---: | ---: | ---: |
| A | 11.0253 | 7.2524 | 1500.8 | 4.97 |
| B | 11.0203 | 7.2473 | 1507.1 | 4.88 |
| C | 10.9344 | 7.1706 | 1451.0 | 4.89 |

C won each complete rotation. Across-block wall spreads were 0.49%, 0.06% and 0.42%. The first CBAABC rotation had a 24,969,216-byte system swap increase during a C run. We excluded all six samples in that rotation, repeated the same order, and retained the excluded samples. Every accepted run matched both release hashes, the byte count and dispatch counts. None added swap or overlapped another native generation. A measured wait can overlap GPU work, so the wait reduction and the end-to-end reduction must be interpreted separately.

Reproduce with CMake Release, MLX enabled and the v0.5.3 release measurement procedure for the 1K performance request. Hold the build, device and modulation cache fixed. The recorded comparison used a temporary three-way selector for the schedules above. The selected build removes the selector and the extra timers. The application only changes the order in which the first pass queues weights. [Samples, excluded block and selected-build replays](../benchmarks/results/m5-max-36gb-first-step-queue-v1.json)
