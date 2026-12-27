# Indexed modulation on longer low-memory fills

2026-12-26 local · [#143](https://github.com/phantom5125/onyx-infer/issues/143)
· baseline 4935679 · Apple M5 Max 36 GiB · H3 W4S64

The [serial fill study](contract-long-serial-fill.md) measured
37.109 of 46.343 s in DiT at 1,186 tokens and 37.383 of 46.658 s
at 1,280. The corresponding [hit study](contract-low-memory-long-hit-indexed.md)
showed wall gains above 3% from indexing. Fills read another
26,142,079,488 logical bytes and save the table before sampling.

## Scope and decision

Compare A (gather six expanded BF16 tensors) and B (index the
compact table in both norms and gated residuals) on successful
low-memory saves for 1,186–1,280 combined tokens. Require a
single 32×32 grid, 1024² output, blocking MPSGraph linears,
no prefetch, zero weight cache budget and serial projection
buffer reuse. Preserve all other paths and cache formats. No
new buffers or flags. Keep dense attention, six PDD evaluations,
sampling, bypassed vision and VAE caches and FP32 VAE.

Require Release CTest and pytest on both builds. Require exact
BF16 agreement on all four operator outputs and lower isolated
medians for all three shapes. Match pinned conditioning, embedding,
noise, latent, PNG and table payload. Require 1,208 MPSGraph Q4
calls, depth zero and 91,680,082,496 logical bytes on each timed
fill. Check 1,200 main scale reads on separate profiles. Reopen
saved tables and verify checksum, inode, modification time, output
and indexed hit dispatch. Cover 1,185, 1,229 and 1,281 tokens,
seed 43, disabled caching, blocked saves, two references,
performance priority and 4096².

Rotate ABBA, BAAB, ABBA after matched warmups. Repeat each order
100 times for an operator block and once for an edit block.
Compare medians of three block medians. Retain exclusions and
repeat on swap growth, native overlap, local model server activity
of at least 0.1 CPU seconds per request (0.15 for 4096²) or more
than 5% spread in operator, wall or DiT block medians in either
arm (max/min minus one). Require wall and DiT gains in all blocks
at both endpoints, median gains above the larger corresponding
spread and at most 1% growth in either median physical peak.
Keep gathered fills on uncertainty.

## Reproduction

Build separate Release binaries with identical Metal libraries.
Probe five label tokens, 1,026 vision and delimiter tokens, 155,
198 or 249 prompt tokens and 1,024 patches each for the reference
and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label low-long-fill
for rows in 3234 3277 3328; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial fill procedure](contract-long-serial-fill.md#reproduction)
with the gallery teapot, seed 777 and a fresh empty private
modulation directory per fill. Time fresh children including
launch, tensor hashing and exit. Profile separate fills with
`ONYX_DIT_WEIGHT_PROFILE=1`.

## Episode 1 · 2026-12-26 · PROMOTED

### Blocking norms and gated residuals

| Rows | A gathered (ms) | B indexed (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,234 | 11.333 | 7.829 | −30.92% |
| 3,277 | 8.467 | 5.384 | −36.42% |
| 3,328 | 11.725 | 7.937 | −32.30% |

Across the three shapes all 211,577,856 BF16 words matched.
Indexing avoided 208,631,808, 211,405,824 and 214,695,936 bytes
of expanded modulation output per block. These counts exclude
attention, projections, the compact table and allocator overhead.
The first 3,234-row trial had 7.80% spread on B and was repeated.
Compare only within a row. Inputs use deterministic values with
the corresponding modality tags.

### Complete edits

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,186 | Full edit (s) | 46.170 | 44.621 | −3.35% | 0.38% / 0.17% |
| 1,186 | DiT (s) | 36.916 | 35.502 | −3.83% | 0.35% / 0.21% |
| 1,186 | Sampled tree peak (GiB) | 6.151 | 5.936 | −3.50% | 0.40% / 0.02% |
| 1,186 | DiT physical peak (GiB) | 6.265 | 5.882 | −6.11% | 0.71% / 0.09% |
| 1,280 | Full edit (s) | 46.923 | 45.307 | −3.44% | 0.04% / 1.08% |
| 1,280 | DiT (s) | 37.564 | 36.052 | −4.03% | 0.23% / 0.40% |
| 1,280 | Sampled tree peak (GiB) | 6.250 | 5.972 | −4.45% | 1.31% / 0.02% |
| 1,280 | DiT physical peak (GiB) | 6.292 | 5.918 | −5.95% | 1.05% / 0.59% |

All six accepted blocks reduced wall and DiT times and both
physical peaks. The time gains exceeded the larger arm spread
at each endpoint. Tree sampling can miss short peaks. All
24 measured fills matched the [serial fill hashes](../benchmarks/results/m5-max-36gb-long-serial-fill-v1.json).
Both arms used depth zero, 1,208 MPSGraph Q4 calls and
91,680,082,496 logical weight bytes per fill. The two 1,186-token
profiles confirmed 1,200 main weight and 1,200 main scale reads
each. Tracked weight payload peaked at 583,758,336 bytes in both.

Swap growth led to a repeat of the A diagnostic (+8,781,824 bytes)
and block two at 1,186 tokens (B +327,680 bytes).

Two B reopens also needed repeats after swap grew by 327,680
bytes at 1,186 tokens and 393,216 bytes at 1,280. No accepted
sample had swap growth or detected native overlap.

All 24 timed fills, both profiled fills, both midpoint edits
and both seed-43 edits reopened their own tables in fresh
processes. All 30 reported indexed hits at depth zero with
65,538,003,008 logical bytes. Their file checksums, inodes,
sizes and modification times stayed unchanged. The payload
matched across builds. File keys include a binary digest.
All latents and PNGs matched the pinned outputs.

B indexed the 1,229-token and seed-43 fills and kept indexing at
1,185 tokens. The 1,281-token, disabled-cache, blocked-write,
two-reference and 4096² controls kept gathered modulation and
retained scales. The performance fill used gathered modulation
and NAX at depth two. The policy tests also cover unavailable
caches. These controls check correctness and dispatch only.

[Raw timings, controls and exclusions](../benchmarks/results/m5-max-36gb-low-memory-long-fill-indexed-v1.json)
