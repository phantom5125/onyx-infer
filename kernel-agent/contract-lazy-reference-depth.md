# Two-block submission with modulation caching disabled

2026-12-27 · [#145](https://github.com/phantom5125/onyx-infer/issues/145)
· 824e90c · Apple M5 Max 36 GiB · H3 W4S64

The [disabled-cache controls](../benchmarks/results/m5-max-36gb-reference-fill-wait-v1.json)
at 1,186 tokens took 31.083 and 31.655 s in DiT. One had diagnostics
enabled. Both used individual submissions and produced modulation
tables lazily during step one. The short path already permits two
blocks in flight through 1,185 tokens.

## Scope and decision

Compare A (individual submissions) with B (depth two) only at
1,186–1,280 combined tokens with explicit `--no-modulation-cache`,
one 32×32 grid, 1024² output, performance priority, MPSGraph
linears, zero weight cache and prefetch on M5 Max 36 GiB.
Keep gathered BF16 modulation, 1,208 MPSGraph Q4 calls, retained
scales, 85,658,962,496 logical weight bytes, dense attention, RNG,
six PDD evaluations and FP32 VAE. Preserve cache behavior, graph
and buffer lifetime, other shapes, priorities and devices.
No new allocations or options.

Require Release CTest and pytest. Check eight BF16 outputs from
two dependent blocks against synchronous execution at 3,234,
3,277 and 3,328 rows with an explicit drain. Use the isolated
timing for attribution only. Verify lazy table production before
the next norm, no modulation file access on disabled requests,
dispatch, logical reads, exact conditioning, embedding, noise,
latent and PNG hashes. Cover a midpoint, seed 43, 1,281 tokens,
two references, successful saves, hits, failed writes, low-memory,
4096² and text-only. Check 1,185 tokens at depth two in both
arms as a memory reference.

Cap B's median sampled process-tree and DiT lifetime physical
peaks separately at 9.75 GiB, 105% of B at 1,185 tokens and
130% of A at the same length. The prior disabled path reached
7.70 GiB. Allow up to about 2 GiB for a second block, while
bounding growth relative to the existing depth-two path for
a sequence increase of at most 2.94%.

Warm both arms at each length, then rotate ABBA, BAAB, ABBA.
Use 100 repetitions per probe block and one per edit block.
Compare medians of block medians. Retain and repeat exclusions
for swap growth, native overlap or local model service activity
of at least 0.1 CPU seconds per request (0.15 at 4096²). Repeat
operator, full wall or DiT spread above 5% in either arm (max/min
minus one). Require lower wall and DiT times in every block at
both long endpoints and median gains above the larger arm spread.
Keep individual submissions if correctness, time or memory fails.

## Reproduction

Build separate Release binaries with identical Metal libraries.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-depth
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows" --gathered-depth
done
```

Use the [lettering prompts](../benchmarks/results/m5-max-36gb-long-reference-fill-depth-v1.json)
with the gallery teapot, seed 777, warm private vision and VAE
caches per arm and `--no-modulation-cache`. Launch a fresh
unprofiled child per edit. Include launch, tensor hashing and exit.

## Follow-up gate for one-block submission

The 1,186-token comparison failed the physical peak limits
despite faster edits. [#148](https://github.com/phantom5125/onyx-infer/issues/148)
tests one submission per block with a blocking wait against a
fresh series on the original baseline. Keep the same input,
correctness, timing, absolute and relative memory gates. Remeasure
the 1,185-token control with the same protocol. Use
`--gathered-block` in place of `--gathered-depth` in the probe.
Retain both series, including exclusions.

## Episode 1 · 2026-12-27 · REJECTED

Build A at 824e90c. Apply the [depth-two patch](../benchmarks/patches/lazy-depth-two-824e90c.patch)
to that baseline for B. The following probe timings cover two
dependent blocks of modulation operations. All eight BF16
outputs matched at every shape. The probe uses distinct
deterministic tables and passes the first residual to the second
block. It excludes attention, projections and weight streaming.

| Rows | A individual (ms) | B batched (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 22.890 | 16.159 | −29.40% |
| 3,277 | 17.976 | 14.921 | −16.99% |
| 3,328 | 18.246 | 15.277 | −16.27% |

| Tokens | Metric | A individual | B batched | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 36.115 | 30.362 | −15.93% | 0.76% / 0.21% |
| 1,186 | DiT (s) | 31.015 | 25.204 | −18.74% | 0.62% / 0.33% |
| 1,186 | Sampled tree peak (GiB) | 7.613 | 10.335 | +35.76% | 0.78% / 2.17% |
| 1,186 | DiT physical peak (GiB) | 7.633 | 10.304 | +34.99% | 0.69% / 2.29% |
| 1,186 | Prefetch wait (ms) | 59.624 | 611.412 | +925.44% | 9.12% / 17.08% |
| 1,280 | Full edit (s) | 36.945 | 30.829 | −16.56% | 0.48% / 0.23% |
| 1,280 | DiT (s) | 31.716 | 25.593 | −19.31% | 0.42% / 0.14% |
| 1,280 | Sampled tree peak (GiB) | 7.667 | 10.389 | +35.50% | 0.86% / 0.66% |
| 1,280 | DiT physical peak (GiB) | 7.731 | 10.368 | +34.11% | 0.89% / 0.36% |
| 1,280 | Prefetch wait (ms) | 28.794 | 513.315 | +1682.74% | 43.12% / 5.21% |

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs short | DiT vs short |
| ---: | ---: | ---: | ---: | ---: |
| 1,185 | 10.344 | 10.321 | — | — |
| 1,186 | 10.335 | 10.304 | −0.09% | −0.16% |
| 1,280 | 10.389 | 10.368 | +0.44% | +0.46% |

The 1,185-token control used depth two in both builds. All six
long-prompt blocks reduced both wall and DiT time. Both long
endpoints met the short-relative cap but exceeded 9.75 GiB and
130% of A on both physical peaks. Reject depth two. The tree
sampler can miss brief peaks. Host prefetch wait includes drain
and is already part of DiT. Its spread is informational.

Both arms computed tables during step one with no modulation
directory. The launcher resolved the disabled flag to no path.
The native lazy branch bypassed the file lookup and save.
At 1,186 tokens separate profiles showed 2,191,269,440 and
2,711,687,744 peak live weight bytes. The difference equals
one 520,224,768-byte BF16 AdaLN weight. This accounts for only
part of the physical memory change.

The A conditioning prime and the second 1,186-token block were
repeated after swap grew by 377,487,360 and 7,340,032 bytes
respectively. All 36 accepted edits and 19 controls matched
their pinned outputs.

[Depth-two measurements and exclusions](../benchmarks/results/m5-max-36gb-lazy-reference-depth-v1.json)

## Episode 2 · 2026-12-27 · PROMOTED

Use the same A binary and a fresh set of conditioning caches for
both arms. B calls `finish_graph_batch(false)` once per transformer
block. It commits the command buffer and waits for completion
before the autorelease pool drains. During step one the next
table is built before opening the current block's batch, so it
is ready for the next norm at the end of this block. The vector
holds the compact tables across all steps. The original projection,
gather and prefetch order stays unchanged.

Both dependent probe blocks used gathered modulation. All eight
outputs matched the synchronous reference. Two 3,328-row trials
were repeated after A/B spreads of 28.60% / 14.47% and
28.82% / 14.86%. The next trial met the 5% limit.

| Rows | A individual (ms) | B batched (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 23.209 | 18.436 | −20.57% |
| 3,277 | 23.439 | 18.679 | −20.31% |
| 3,328 | 23.734 | 19.037 | −19.79% |

| Tokens | Metric | A individual | B batched | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 36.329 | 32.464 | −10.64% | 0.41% / 0.28% |
| 1,186 | DiT (s) | 31.146 | 27.245 | −12.52% | 0.52% / 0.28% |
| 1,186 | Sampled tree peak (GiB) | 7.625 | 8.620 | +13.05% | 1.07% / 1.73% |
| 1,186 | DiT physical peak (GiB) | 7.657 | 8.618 | +12.56% | 0.82% / 1.65% |
| 1,186 | Prefetch wait (ms) | 45.899 | 974.557 | +2023.26% | 31.51% / 3.29% |
| 1,280 | Full edit (s) | 37.270 | 32.967 | −11.55% | 0.33% / 0.16% |
| 1,280 | DiT (s) | 31.985 | 27.686 | −13.44% | 0.47% / 0.28% |
| 1,280 | Sampled tree peak (GiB) | 7.690 | 8.677 | +12.84% | 0.42% / 2.45% |
| 1,280 | DiT physical peak (GiB) | 7.725 | 8.650 | +11.98% | 0.77% / 2.51% |
| 1,280 | Prefetch wait (ms) | 51.182 | 861.360 | +1582.95% | 37.89% / 5.44% |

| Tokens | B tree (GiB) | B DiT (GiB) | Tree vs short | DiT vs short |
| ---: | ---: | ---: | ---: | ---: |
| 1,185 | 10.132 | 10.104 | — | — |
| 1,186 | 8.620 | 8.618 | −14.93% | −14.70% |
| 1,280 | 8.677 | 8.650 | −14.36% | −14.39% |

Both endpoint wall and DiT gains exceeded spread and held in
every block. Both median physical peaks met all three limits at
both endpoints. The 1,185-token runs establish the comparison
point for memory only. The absolute and same-length limits apply
to the two changed lengths. The additional host wait is included
in DiT and can overlap GPU work.

All 36 accepted edits and 19 controls matched the pinned outputs.
The third block at 1,186 tokens and the A blocked-write control
were repeated after swap grew by 327,680 bytes on B and 18,284,544
bytes on A respectively. Neither series accepted swap growth or
detected native overlap.

All timed edits in both series reported disabled caching, lazy
modulation, 1,208 MPSGraph Q4 dispatches and 85,658,962,496 logical
weight bytes. The 1,229-token and seed-43 controls used depth one
on the final build. At 1,281 tokens, on write failure, with two
references, in low-memory mode and at 4096², depth stayed zero.
Separate successful fills and reopens kept NAX at depth two and
preserved the table payload. Reopens also preserved the full
file hash, size, inode and modification time. Text-only controls
kept NAX at depth two. Policy tests cover unavailable caches.

At 1,186 tokens the separate weight profiles showed 2,167,184,960
and 2,210,537,024 peak live bytes in A and B. B spent 845.871 ms
of 847.861 ms prefetch wait in step one. Attribution samples
are separate from timing.

[One-block measurements and exclusions](../benchmarks/results/m5-max-36gb-lazy-reference-block-v1.json)
