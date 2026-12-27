# Prefetch wait on single-reference fills

2026-12-26 · [#141](https://github.com/phantom5125/onyx-infer/issues/141)
· baseline 699fa56 · Apple M5 Max 36 GiB · H3 W4S64

The [depth study](../benchmarks/results/m5-max-36gb-long-reference-fill-depth-v1.json)
measured 3.210 and 3.213 s of wait on fills at 1,186 and 1,280
tokens. DiT took 23.527 and 23.976 s. Reopening these tables
skips 26,142,079,488 logical bytes and uses indexed modulation.
Attribute the wait before choosing a queue change.

## Scope and gates

Extend the opt-in weight profile to distinguish time before
sampling, six steps and final drain. Account for each prefetched
tensor, including ready checks, blocked calls and consumed bytes.
Reconcile both sums with the store, without changing reader count,
cache policy, arithmetic, formats or buffer ownership. Cover ready
reads, a failed read and retry. Require Release CTest and pytest.

Profile three fills at each endpoint, alternating lengths, and
reopen each in a separate process. Check exact conditioning, noise,
embedding, latent, PNG and table hashes against the depth study.
Use one 32×32 reference grid, 1024² output, performance priority,
two readers, zero weight cache budget, MPSGraph linears, retained
scales, dense attention, six PDD evaluations and FP32 VAE. Verify
depth two, 1,200 FP32-scale NAX calls, eight MPSGraph Q4 calls and
85,658,962,496 logical weight bytes per fill. Check prefetch waits
for the timestep embedder, AdaLN and main projections separately.

If attribution indicates a scheduling opportunity, isolate one
bounded order change. Keep two readers and the same live payload
budget. Never use a drop in exposed wait alone to change defaults.
Run unprofiled A/B comparisons even if only diagnostics change.
Require matching outputs and dispatch across controls including
short prompts, hits, disabled and failed saves, two references,
low-memory, 4K and text-only. For a schedule change require lower
wall and DiT times in all blocks at both lengths, median gains
above the larger corresponding spread and at most 1% growth
in both median physical peaks. Keep the original order on uncertainty.

## Reproduction

Use separate Release builds and identical Metal libraries. Follow
the [fill procedure](contract-long-reference-fill-depth.md#reproduction)
with the gallery teapot, seed 777 and fresh child processes.
Set `ONYX_DIT_WEIGHT_PROFILE=1` only for attribution. Warm vision
and VAE caches per build and start each fill with an empty private
modulation directory. Warm each arm per length and rotate ABBA,
BAAB, ABBA. Compare medians of three block medians. Include launch,
tensor hashing and exit. Repeat wall or DiT spread above 5% in
either arm (max/min minus one). Exclude swap growth, native
overlap and local model server activity at 0.1 CPU seconds per
request (0.15 for 4096²). Retain exclusions.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label fill-wait
```

## Read-order candidate

All six initial profiles waited 137–139 ms at the first AdaLN
weight. The two readers start the first pair only after the
timestep embedding is complete. Compare A (original order) with
B (enqueue the first pair immediately after the four timestep
tensors, before computing the embedding). Preserve the lazy
path and the layer-plus-two lookahead. Keep the transformer live
payload peak at or below the observed 1,889,719,360 bytes for
these profiled fills. Both builds have the same diagnostics.

## Episode 1 · 2026-12-26 · Diagnostics

Measure the wait already charged by `take_prefetched`, including
ready checks. Credit buffer length only on successful consumption.
The existing blocked counters still require an unfinished read
when the consumer acquires the lock. A result left in the queue
can contribute to background read bytes without any consumption.
Snapshot the cumulative wait just before queuing the first block.
Keep the six step deltas and the final drain separate.

On every completed profile, the pre-step snapshot plus step
deltas and drain equaled the runtime total in nanoseconds. So did
the sum of per-tensor waits plus drain. Direct and consumed
prefetched bytes accounted for all logical reads in these runs.
The retry test drains a queue containing a failed request,
requeues the missing weight and checks two ready reads.

The A medians below pool three accepted runs per length. The 50
BF16 AdaLN block weights consumed 26,011,238,400 bytes on every
fill. They accounted for a median 98.17% of total wait. The first
weight alone took 137.796 ms. Reopens read 59,516,883,008 bytes
and had no pre-step wait. The reopens also used indexed modulation.
The gap between fills and reopens does not measure recoverable time.

| Order and status | Before (ms) | Six steps (ms) | Drain (ns) | Total (ms) | Timestep (ms) | Block AdaLN weights (ms) | Other block tensors (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A fill | 3,207.373 | 57.821 | 62.5 | 3,264.921 | 1.895 | 3,205.472 | 57.580 |
| A hit | 0 | 48.627 | 42 | 48.627 | 0 | 0 | 48.418 |
| B fill | 3,145.640 | 59.889 | 125 | 3,202.864 | 0.944 | 3,144.319 | 59.678 |
| B hit | 0 | 46.602 | 42 | 46.602 | 0 | 0 | 46.394 |

Each column uses its own median. Family columns omit AdaLN biases,
the final projection and tensors outside the listed groups. The
[raw profiles](../benchmarks/results/m5-max-36gb-reference-fill-wait-v1.json)
include every tensor. B waited 77.237 ms at the first weight.
Both orders peaked at 1,889,719,360 bytes of tracked weight payload.
The profiles ran separately by build with instrumentation enabled.
Only the interleaved comparison below tests the timing claim.

## Episode 2 · 2026-12-26 · REJECTED

Build A from the committed runtime. Apply the
[order patch](../benchmarks/patches/reference-fill-wait-699fa56.patch)
to build B. The parent in the filename identifies the baseline
before adding diagnostics. Disable profiling for both arms.

| Tokens | Metric | A original | B early | Change | Larger spread | B lower |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 28.763 | 28.711 | −0.182% | 0.308% | 2/3 |
| 1,186 | DiT (s) | 23.537 | 23.529 | −0.036% | 0.142% | 3/3 |
| 1,186 | Wait (ms) | 3,219.5 | 3,172.6 | −1.457% | 0.659% | 3/3 |
| 1,186 | Tree peak (GiB) | 6.841 | 6.836 | −0.070% | 0.211% | 2/3 |
| 1,186 | DiT peak (GiB) | 6.789 | 6.798 | +0.131% | 2.346% | 1/3 |
| 1,280 | Full edit (s) | 29.312 | 29.257 | −0.188% | 0.201% | 3/3 |
| 1,280 | DiT (s) | 24.000 | 23.967 | −0.136% | 0.144% | 3/3 |
| 1,280 | Wait (ms) | 3,223.7 | 3,146.8 | −2.388% | 1.117% | 3/3 |
| 1,280 | Tree peak (GiB) | 6.920 | 6.921 | +0.026% | 0.111% | 0/3 |
| 1,280 | DiT peak (GiB) | 6.873 | 6.875 | +0.030% | 0.087% | 1/3 |

Every median time difference was smaller than the larger arm
spread for that endpoint and metric, except for prefetch wait.
The 1,186-token wall time also lost one block. Peak changes
met the 1% limit. Process-tree sampling can miss short peaks.
Keep the original order. The waiting interval is already included
in DiT and can overlap GPU work.

All 24 accepted edits matched the pinned outputs and dispatch.
Table keys include a binary digest. Compare the payload across
builds and the complete file within each build. All paired
reopens preserved the checksum, size, inode and modification time.

Both arms passed 11 controls each. We tested 1,185, 1,229 and
1,281 tokens, seed 43, caching disabled, a blocked cache path,
two references, low-memory, 4096², and a text-only seed-42
teapot fill and reopen. Reference hashes matched the depth study.
Text-only latents and PNGs matched the release. The controls check
correctness and dispatch only. Some included diagnostics. The
streaming low-memory control reported zero wait and 91,680,082,496
direct bytes.

We repeated the first block at each length and the B warmup at
1,280 tokens after swap grew by 327,680 bytes per event. We also
repeated the initial A conditioning prime (+368,443,392 bytes),
two B diagnostic fills (+3,801,088 and +327,680 bytes), and four
controls (A write failure, B at 1,229 and both 4096² runs, each
+327,680 bytes). The raw report retains the interrupted blocks
and exclusions. No accepted sample had swap growth or detected
native overlap.
