# Indexed modulation on a successful two-reference fill

2026-12-23 · [#118](https://github.com/phantom5125/onyx-infer/issues/118)
· baseline 8c71691 · Apple M5 Max 36 GiB · H3 W4S64

The [NAX fill study](contract-two-reference-fill-nax.md) measured
50.142 s in DiT out of 56.537 s with two references. A gathers six
expanded BF16 tensors per block. B uses the existing indexed RMSNorm
and residual graphs with the freshly saved compact [18, 5376] table
and int32 modality tags. A cache hit reads fewer weights. Compare
successful fills in both arms to isolate the change.

## Scope and decision

Change only successful two-reference modulation saves in performance
priority. Require M5 Max 36 GiB, MPSGraph linears, two ordered 32×32
grids, at most 2,216 conditioning tokens, 1024² output, prefetch and
zero weight cache budget. Keep individual submissions, retained scales,
1,200 FP32-scale NAX and eight MPSGraph Q4 calls, 85,658,962,496 logical
weight bytes, dense attention, six PDD evaluations, RNG and FP32 VAE.
No new runtime buffers, formats or configuration.

Require Release CTest and pytest on both revisions. Compare all BF16
words of both norms and both residuals at 5,203 and 5,288 rows with
zero tolerance. Require lower operator medians at both lengths. Check
the saved table payload, conditioning tensors, embedding, noise, latent
and PNG against [pinned results](../benchmarks/results/m5-max-36gb-two-reference-fill-nax-v1.json).
Verify reopened entries, seed 43, lettering, reversed order, one image,
2,217 tokens, disabled caching, failed save, low-memory and 4096².

Use ABBA, BAAB, ABBA, repeating each order 100 times for the isolated
probe and once for full edits. Compare medians of three block medians.
Reject swap growth and native overlap. Repeat on timing spread above
5% (max/min minus one per arm on the probe, DiT or wall time). Keep
all attempts. Require lower DiT and wall times in all blocks with
median gains exceeding the larger spread for each metric and at most
1% growth in median sampled tree and DiT lifetime peaks. Keep A if
the evidence falls short.

## Reproduction

Build both revisions separately in Release mode with the same compiled
Metal library. On B run the synchronous probe.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pair-index
.build/onyx-dit-modulation-probe 5203
.build/onyx-dit-modulation-probe 5288
```

Use the [two-image tag layout](contract-two-reference.md#reproduction)
and the [fresh-fill procedure](contract-two-reference-fill-nax.md#reproduction).
Keep the seed-42 teapot prompt with the Moka pot first and teapot
second. Use separate vision and VAE caches per arm, one preparation
edit per build and one excluded warmup with both caches warm. Launch
each edit in a new process with a unique empty modulation directory.
Verify both conditioning hits per image and check the saved payload.
Compare complete file hashes within each build because the key depends
on the executable. Reopen the last timed directory in each arm as a
hit control. Wall time includes child launch, checksums and exit.

## Operator comparison

The probe uses deterministic BF16 activations, a compact modulation
table and the reference and prompt tag layouts from the full edits.
Each timed call includes two norms, two residuals and any standalone
gather. Each raw timing array follows the corresponding `probe_orders`
entry repeated 100 times. A is `baseline` and B is `indexed`.

| Rows | A gathered (ms) | B indexed (ms) | Change | Gather outputs avoided (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 5,203 | 16.657 | 10.903 | −34.55% | 335,655,936 |
| 5,288 | 16.628 | 10.693 | −35.70% | 341,139,456 |

All 225,598,464 output words across the two shapes matched. The
bytes count the six expanded BF16 outputs per call. Physical peak
savings depend on allocator reuse and other tensors. The first
5,288-row attempt reached 35.02% spread. The repeat stayed below
0.56% and the 5,203-row comparison stayed below 4.23%.

## Episode 1 · 2026-12-23

| Metric | A gathered | B indexed | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Full edit (s) | 56.397 | 54.588 | −3.21% | 1.37% / 0.40% |
| DiT (s) | 49.924 | 48.116 | −3.62% | 1.40% / 0.30% |
| Sampled process-tree peak (GiB) | 6.138 | 5.731 | −6.63% | 0.82% / 0.04% |
| DiT physical peak (GiB) | 6.157 | 5.723 | −7.05% | 0.71% / 1.33% |
| Prefetch wait (ms) | 3160.384 | 3151.562 | −0.28% | 0.62% / 0.66% |

All three blocks improved on both time and physical peaks. The
prefetch wait change was within spread. This counter includes queue
drain. The sampled process-tree peak can miss brief allocations. The
DiT peak covers the lifetime of the stage process.

All 12 timed fills used 2,131 conditioning tokens. A reported
`gathered` and B reported `indexed` for both norms and gates. Each
recorded depth zero, 1,200 FP32-scale NAX calls, eight MPSGraph Q4
calls and 85,658,962,496 logical weight bytes. All pinned hashes
and the modulation payload matched. Both builds reopened their
last timed file with unchanged checksums, indexed modulation and
59,516,883,008 logical weight bytes.

The [raw samples](../benchmarks/results/m5-max-36gb-two-reference-fill-indexed-v1.json)
use `identity` for pinned hashes and `cache_id` for the private
directory. No retained sample had swap growth or detected overlap.

The first 5,288-row probe exceeded 5% spread. Block two stopped
after BA when A saw 393,216 bytes of swap growth. Block three
stopped after ABB when B saw 41,287,680 bytes of growth. Both
partial blocks were excluded and repeated in full. Both lettering
controls and two 4096² controls also had swap growth and were
repeated cleanly. All exclusions are in the raw data.

- Both builds matched the 2,216-token lettering hashes. B used
  indexed modulation there, with seed 43 and in reverse order.
  Reversing the references changed patches and latent as expected.
- At 2,217 tokens, in low-memory mode and at 4096², pairs kept
  gathered modulation and MPSGraph Q4. Disabling the cache preserved
  lazy modulation. Blocking the directory with a regular file
  produced `write_failed` and left the file untouched. Both cases
  retained gathered modulation and MPSGraph Q4.
- A single-reference fill kept gathered modulation, NAX and depth
  two. CTest also covers hits and fills at both token limits, other
  grid shapes, a third grid and unavailable caching. Both revisions
  passed 37 Release CTests and 162 Python tests.

Promote B within the stated bounds. This comparison measures
the seed-42 teapot edit with warm vision and VAE caches. The
preparation edits provide no reliable timing for cold conditioning.
