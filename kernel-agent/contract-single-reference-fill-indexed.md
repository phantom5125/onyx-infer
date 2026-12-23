# Indexed modulation on a single-reference fill at depth two

2026-12-23 · [#120](https://github.com/phantom5125/onyx-infer/issues/120)
· baseline 4a51bae · Apple M5 Max 36 GiB · H3 W4S64

The [single-reference fill study](contract-single-reference-fill-nax.md)
measured 22.999 s of DiT in 28.040 s on NAX. The two-reference
[control](../benchmarks/results/m5-max-36gb-two-reference-fill-indexed-v1.json)
with just one image still spent 22.984 s in DiT out of 27.888 s.
Hold NAX and the two in-flight submissions fixed. A gathers six
expanded BF16 tensors per block. B reads the compact [18, 5376] table
in both RMSNorm and gated residual graphs using int32 modality IDs.

## Scope and decision

Change only successful single-reference modulation saves with
performance priority, M5 Max 36 GiB, MPSGraph linears, 1024² output,
one 32×32 grid, at most 1,185 conditioning tokens, prefetch and zero
weight cache budget. Keep depth two, retained scales, 1,200 FP32-scale
NAX and eight MPSGraph Q4 calls, 85,658,962,496 logical weight bytes,
dense attention, six PDD evaluations, sampling and FP32 VAE. No new
runtime buffers, cache formats, weight formats or options.

Require Release CTest and pytest on both builds. Compare all eight
BF16 outputs of two dependent blocks at 3,148 and 3,233 rows for
both deferred variants against synchronous gather. Require zero
unequal words and lower indexed medians at both lengths. Verify
the saved payload, conditioning, embedding, noise, latent and PNG
against [pinned results](../benchmarks/results/m5-max-36gb-single-reference-fill-nax-v1.json).
Check reopened entries, seed 43, lettering, 1,186 tokens, a second
image, low-memory, 4096², disabled caching and a failed write.

Use three rotating blocks (ABBA, BAAB, ABBA), 100 repetitions per
block for the probe and one for full edits. Compare medians of three
block medians. Exclude swap growth and overlap with native work.
Repeat on probe, DiT or wall spread above 5% (max/min minus one per
arm). Keep all attempts. Require lower wall and DiT time in all
blocks and gains above the larger corresponding spread. Allow at
most 1% growth in median sampled tree and DiT lifetime physical peaks.
Keep A on inconclusive results.

## Reproduction

Build both revisions separately in Release mode with the same compiled
Metal library. Run the two-block probe from B.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label single-fill-indexed
.build/onyx-dit-modulation-probe 3148 --pipeline
.build/onyx-dit-modulation-probe 3233 --pipeline
```

Follow the [depth-two probe procedure](contract-pipelined-reference.md#reproduction)
and [first-fill cache procedure](contract-single-reference-fill-nax.md#reproduction).
Use the seed-42 teapot prompt and gallery teapot reference. Give
each arm private vision and VAE directories, one preparation edit
and one excluded warmup with warm conditioning. Start each timed
edit in a fresh process with an empty private modulation directory.
Verify hits in both conditioning caches and the saved table digest.
Compare complete file checksums within each build and reopen the
last timed directory per arm. Include child launch, checksums and
exit in wall time.

## Episode 1 · 2026-12-23 · rejected

Keep gathered modulation on single-reference fills. The first block
had almost identical wall medians (28.060684 s for A and 28.060831 s
for B). Only two blocks favored B on wall time. DiT improved in all
three, but its 0.146% median reduction was within the 0.160% spread.
Both physical peaks fell in every block. That memory benefit alone
does not meet the performance priority's timing requirements.

| Metric | A gathered | B indexed | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Full edit (s) | 28.126 | 28.033 | −0.33% | 0.25% / 0.15% |
| DiT (s) | 22.983 | 22.949 | −0.15% | 0.09% / 0.16% |
| Sampled process-tree peak (GiB) | 6.762 | 6.282 | −7.10% | 0.15% / 0.40% |
| DiT physical peak (GiB) | 6.735 | 6.320 | −6.16% | 0.24% / 0.05% |
| Prefetch wait (ms) | 3190.631 | 3191.818 | +0.04% | 0.16% / 0.28% |

The tree sampler can miss brief allocations. DiT peak covers the
stage process lifetime. The prefetch counter includes queue drain.
These timings cover the 1,100-token seed-42 teapot request with
warm vision and VAE caches and a fresh modulation directory.

| Rows | A gathered (ms) | B indexed (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,148 | 12.541 | 6.781 | −45.93% |
| 3,233 | 13.033 | 7.019 | −46.15% |

The probe measures two dependent sets of norms and residuals through
queue completion. The table shows milliseconds per pair. Both
deferred variants matched all 274,434,048 BF16 words per variant
across both shapes against synchronous gather. The probe excludes
attention, projections, table creation and weight reads. Each raw
timing array follows its `probe_orders` entry repeated 100 times.
The full edit also schedules the next norm with the preceding block.

To reproduce B, apply the [experimental patch](../benchmarks/patches/single-reference-fill-indexed-4a51bae.patch)
to 4a51bae with `git apply` and rebuild. The patch includes the
matching selector tests. The shipped runtime is unchanged. The new
3,233-row CTest checks both dependent blocks at the 1,185-token
boundary with the single-reference tag layout.

All 12 timed fills matched the pinned hashes and table payload. A
reported `gathered` and B reported `indexed` for both norms and gates.
Every fill kept depth two, 1,200 NAX and eight MPSGraph Q4 calls and
85,658,962,496 logical weight bytes. Both builds reopened the last
timed entry with an unchanged checksum, indexed modulation and
59,516,883,008 logical weight bytes. The [raw measurements](../benchmarks/results/m5-max-36gb-single-reference-fill-indexed-v1.json)
link edits to pinned hashes by `identity`. The `cache_id` identifies
the private directory.

An A warmup had 340,393,984 bytes of swap growth and was repeated. A
B `4096` control had 327,680 bytes of swap growth and was repeated.
No timed fill had swap growth or detected native overlap. The
`service_cpu_s` field tracks CPU time consumed by an idle local
MLX service during each sample. A change of 0.1 s or more would
exclude that sample.

- B indexed the seed-43 fill and the 1,185-token lettering case.
  Both builds matched the lettering hashes. At 1,186 tokens B kept
  gathered modulation, individual submissions and MPSGraph Q4.
- The disabled and failed-write cases kept gathered modulation and
  MPSGraph Q4 at depth two. Disabling the cache used lazy modulation.
  The blocked save left the original file intact.
- With teapot then Moka pot, the pair kept indexed modulation, NAX
  and depth zero. Low-memory and 4096² kept gathered modulation and
  MPSGraph Q4 at depth zero. All controls matched the pinned hashes.
