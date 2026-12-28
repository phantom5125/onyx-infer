# Two blocks in flight on longer lazy NAX edits

2026-12-28 UTC · [#158](https://github.com/phantom5125/onyx-infer/issues/158)
· ed31aef · Apple M5 Max 36 GiB · H3 W4S64

The [MPSGraph Q4 trial](contract-lazy-reference-depth.md) exceeded
10 GiB at depth two. [One-block NAX](../benchmarks/results/m5-max-36gb-lazy-reference-nax-v1.json)
took 29.410 and 29.889 s with sampled tree peaks of 5.756 and
5.816 GiB at 1,186 and 1,280 tokens. [Short NAX edits](../benchmarks/results/m5-max-36gb-short-lazy-nax-v1.json)
took 27.042 s at 1,185 tokens with a 6.766 GiB peak at depth two.
Compare depths at the same lengths with NAX fixed.

## Scope and decision

Compare A (wait for each block) and B (two blocks in flight)
only for performance priority, explicit `--no-modulation-cache`,
one 32×32 reference grid, 1024² output, 1,186–1,280 combined
tokens, MPSGraph linears, prefetch and zero weight cache budget.
Keep lazy first-step tables, gathered BF16 modulation, retained
scales, 1,200 FP32-scale NAX and eight MPSGraph Q4 calls,
85,658,962,496 logical bytes, six dense PDD evaluations, RNG
and FP32 VAE. No new runtime buffers or options.

Require Release CTest and pytest. Check all eight BF16 outputs
from two dependent blocks at both depths against synchronous
execution, including the final drain. Isolated timings exclude
projections, attention and streaming and are diagnostic. Require
exact pinned conditioning, noise, embeddings, latent and PNG.
Include 1,229 and 1,281 tokens, seed 43, two references, 4096²,
hits, successful and failed saves, low-memory and text-only.
Check first-step prefetch wait on separate profiles.

Use the [lettering prompts](../benchmarks/results/m5-max-36gb-lazy-reference-nax-v1.json),
seed 777 and the gallery teapot. Warm private vision and VAE
caches per arm. Time fresh unprofiled children including launch,
hashing and exit at 1,185, 1,186 and 1,280 tokens. After matched
warmups rotate ABBA, BAAB, ABBA with 100 repetitions per probe
block and one per edit block. Compare medians of block medians.
Retain and repeat swap growth, native overlap, local model server
activity of at least 0.1 CPU seconds (0.15 at 4K) and operator,
wall or DiT spread above 5% within either arm (max/min minus one).

At both changed endpoints require lower wall and DiT time in
every block and median savings above both arm spreads. Cap each
median physical peak (sampled tree and DiT) at the minimum of
9.75 GiB, 105% of B at 1,185 tokens and 130% of A at the same
length. The 1,185-token control runs depth two in both arms.
Keep depth one for longer lazy edits on uncertainty.

## Reproduction

Build separate Release binaries with an identical Metal library.
Use the candidate probe to compare both depths.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-nax-depth
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-pipeline
done
```

## Episode 1 · 2026-12-28 UTC · PROMOTED

At 1,186 and 1,280 tokens, wall time fell 7.80% and 7.80%.
Sampled tree peaks rose by 0.992 and 1.035 GiB. All six
interleaved blocks improved wall and DiT time. Gains exceeded
the larger arm spread at both lengths. Both physical peaks
passed the same three limits that ruled out depth two with
MPSGraph Q4. Tree sampling can miss brief peaks.

| Tokens | Metric | A depth one | B depth two | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 29.505 | 27.203 | −7.80% | 0.02% / 0.08% |
| 1,186 | DiT (s) | 24.242 | 21.932 | −9.53% | 0.05% / 0.07% |
| 1,186 | Sampled tree peak (GiB) | 5.786 | 6.778 | +17.15% | 0.40% / 0.10% |
| 1,186 | DiT physical peak (GiB) | 5.753 | 6.728 | +16.94% | 0.18% / 0.18% |
| 1,186 | Prefetch wait (ms) | 1238.481 | 1252.587 | +1.14% | 1.48% / 1.12% |
| 1,280 | Full edit (s) | 30.001 | 27.660 | −7.80% | 0.25% / 0.10% |
| 1,280 | DiT (s) | 24.636 | 22.294 | −9.51% | 0.09% / 0.10% |
| 1,280 | Sampled tree peak (GiB) | 5.823 | 6.857 | +17.77% | 1.36% / 0.17% |
| 1,280 | DiT physical peak (GiB) | 5.808 | 6.809 | +17.24% | 0.32% / 0.33% |
| 1,280 | Prefetch wait (ms) | 1187.319 | 1154.296 | −2.78% | 0.73% / 0.57% |

Both builds used 1,200 FP32-scale NAX and eight MPSGraph Q4
calls, retained scales and 85,658,962,496 logical weight bytes
per timed edit. At 1,185 tokens both arms kept depth two. This
control supplies the short reference for memory.

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs short | DiT vs short |
| ---: | ---: | ---: | ---: | ---: |
| 1,185 | 6.781 | 6.760 | — | — |
| 1,186 | 6.778 | 6.728 | −0.04% | −0.48% |
| 1,280 | 6.857 | 6.809 | +1.13% | +0.72% |

Host waits are included in DiT and can overlap GPU work.
Separate 1,186-token profiles attributed 1,261.482 of 1,262.713 ms
on A and 1,192.931 of 1,263.022 ms on B to the first step.
Wait spread is diagnostic.
Across all steps the 50 AdaLN projection weights accounted for
1,261.201 ms on A and 1,192.683 ms on B.

The new `--gathered-pipeline` probe compares one blocking
submission per block with two blocks in flight. The second block
uses a different table and the residual from the first block.
After draining, all eight BF16 outputs matched the unbatched
reference at each shape. Times cover two blocks of modulation
operations and exclude projections, attention and streaming.
The first 3,234 and 3,277-row trials exceeded 5% spread in both
arms. Both repetitions passed.

| Rows | A depth one (ms) | B depth two (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 16.007 | 14.796 | −7.56% |
| 3,277 | 16.329 | 15.122 | −7.39% |
| 3,328 | 16.490 | 15.245 | −7.55% |

All 36 timed edits and 19 controls matched pinned outputs.
The 1,229-token and seed-43 edits used depth two on B. At
1,281 tokens, with two references, on a blocked write and
at 4096², depth stayed zero. Low-memory kept serial MPSGraph Q4
and indexed modulation. Successful saves and reopens kept NAX
at depth two and preserved table payloads. Reopens preserved the
complete file checksum, size, inode and modification time.
Text-only kept depth two. Policy tests cover unavailable caches.

Swap growth interrupted the A warmup and block three on B at
1,185 tokens (+458,752 and +327,680 bytes), block three on A
at 1,186 (+393,216 bytes), and block two on A at 1,280
(+16,646,144 bytes). We repeated each affected warmup or block.
We also repeated the B conditioning prime (+393,216), A
1,281-token control (+917,504) and A blocked write (+327,680).
No accepted edit showed swap growth or detected native overlap.

[Prompts, identities, samples and exclusions](../benchmarks/results/m5-max-36gb-lazy-nax-depth-v1.json)
