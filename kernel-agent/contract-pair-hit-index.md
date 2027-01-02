# Indexed modulation on two-reference low-memory cache hits

2027-01-02 UTC · [#198](https://github.com/phantom5125/onyx-infer/issues/198)
· 733c2fa · Apple M5 Max 36 GiB · H3 W4S64

The [serial-buffer results in #196](../benchmarks/results/m5-max-36gb-pair-hit-serial-v1.json)
measured 50.382 s of DiT in 62.151 s at 2,131 combined tokens
and 51.068 s in 63.006 s at 2,216. Hits load a saved table
and skip its projections. Compare gathering six expanded BF16
tensors per block (A) with indexing that compact table inside
both norms and gated residuals (B).

## Scope and decision

Change only low-memory 1024² modulation cache hits on M5 Max
36 GiB with two 32×32 grids, up to 2,216 combined text and
vision tokens, individual blocking MPSGraph projections, no
prefetch and zero weight cache budget. Keep serial buffers, the
4,096 MiB MLX free-buffer limit during preparation, bypassed
conditioning caches, dense attention, six PDD evaluations,
RNG and FP32 VAE. Preserve saves, disabled caching, failed
writes, unavailable caches, performance and other shapes.
No kernel, packing, cache format, buffer size or flag changes.

Require Release CTest and pytest on both builds. Check all four
BF16 outputs bitwise at 5,203 and 5,288 rows and require lower
median operator time at each shape. Separate avoided intermediate
bytes from measured physical peaks.

Prime a private directory per build. Require real hits with
unchanged file checksum, inode, size and modification time. Pin
table payload, tokens, conditioning, embedding, noise, latent and
PNG hashes. Require 1,208 MPSGraph Q4 calls and 65,538,003,008
logical DiT weight bytes per timed edit. Verify 1,200 main scale
reads per build separately. Cover reversed order, seed 43, 2,217
tokens, successful saves, disabled caching, blocked writes, one
and three references, text-only, 4096² and performance priority.

After matched warmups rotate ABBA, BAAB, ABBA with 100 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²) or within-arm spread above 5% for
operator, full or DiT time (max/min minus one).

At each length require lower full and DiT times in all three
blocks with median reductions above both corresponding spreads.
Allow at most 1% growth in each median physical peak (sampled
process tree and DiT). Keep gathered rows on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.
The probe uses five label and 1,026 vision and delimiter tokens
per reference, 69 or 154 prompt tokens and 1,024 patches per
reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pairhitindex-local
for rows in 5203 5288; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Use the [#196 requests](../benchmarks/results/m5-max-36gb-pair-hit-serial-v1.json)
and [hit procedure](contract-pair-hit-serial.md#reproduction).
Prime each build with the teapot prompt, teapot then Moka pot,
seed 42. Reopen the same file for that request (2,131 tokens)
and the lettering prompt with Moka pot then teapot and seed
777 (2,216 tokens). Use a fresh unprofiled process per edit.
Include launch, tensor hashing and exit in wall time. Check cache
integrity outside timing. Set `ONYX_DIT_WEIGHT_PROFILE=1` only
on a separate 2,131-token hit per build.

## Episode 1 · 2027-01-02 UTC · PROMOTED

Full wall time fell 1.84–1.90 s (2.93–3.06%) and DiT time fell
3.60–3.72%. Both times improved in all six blocks with median
reductions above both corresponding spreads. DiT physical peaks
fell 346–351 MiB. The sampled process-tree peak fell 112 MiB at
2,131 tokens. At 2,216 tokens the 24 MiB (0.34%) difference was
smaller than the spread of either build. Tree sampling can miss
short peaks. These results cover two requests on one device.

All 24 timed hits matched pinned tokens, conditioning, embedding,
noise, latent, PNG and table payload hashes. Both builds issued
1,208 MPSGraph Q4 calls and read 65,538,003,008 logical DiT
weight bytes per hit. Separate 2,131-token profiles confirmed
1,200 main weight reads and 1,200 main scale reads on each build.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 62.099 | 60.200 | −3.06% | 0.10% / 0.52% |
| 2,131 | DiT (s) | 50.285 | 48.414 | −3.72% | 0.22% / 0.55% |
| 2,131 | Preparation (s) | 3.796 | 3.737 | −1.56% | 2.45% / 1.49% |
| 2,131 | Sampled tree peak (GiB) | 6.901 | 6.791 | −1.59% | 0.45% / 0.49% |
| 2,131 | DiT physical peak (GiB) | 6.860 | 6.523 | −4.92% | 1.59% / 1.00% |
| 2,216 | Full edit (s) | 62.846 | 61.007 | −2.93% | 0.13% / 0.19% |
| 2,216 | DiT (s) | 50.967 | 49.135 | −3.60% | 0.04% / 0.14% |
| 2,216 | Preparation (s) | 3.808 | 3.783 | −0.66% | 2.10% / 0.77% |
| 2,216 | Sampled tree peak (GiB) | 6.909 | 6.885 | −0.34% | 0.64% / 1.89% |
| 2,216 | DiT physical peak (GiB) | 6.877 | 6.534 | −4.99% | 0.51% / 0.41% |

Direct indexing avoids six expanded BF16 outputs per block.
The operator probe measures both norms and gated residuals,
excluding attention, projections and weight reads. All four
outputs matched bitwise at both shapes. Avoided output counts
six tensors of shape [rows, 5376] per block. Physical memory
depends on tensor lifetimes and allocator reuse.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided output (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 5,203 | 13.151 | 8.234 | −37.39% | 320.11 |
| 5,288 | 13.720 | 8.256 | −39.83% | 325.34 |

The 26 supplemental edits include private saves at both lengths,
reopening the second file, reversed order, seed 43, 2,217 tokens,
disabled caching at both lengths, blocked writes and separate
profiles on both builds. Candidate-only checks covered hits with
one and three references, text-only generation with caching off,
a 4096² hit and performance saves and hits. All matched the pinned
outputs. Reversing the images produced the expected distinct
hashes. Both performance references missed then hit their private
vision and VAE caches.

Cache keys include the binary digest. Each file retained its
checksum, inode, size and modification time across hits. The BF16
payload matched across builds. The 2,217-token hits kept
59,516,883,008 logical bytes. Successful saves and blocked writes
kept 85,658,962,496 bytes, and disabled caching kept indexed
modulation with 91,680,082,496 bytes. Unit tests cover unavailable
caches, equal-area grids with different dimensions and the token
boundary.

The first two 5,288-row probes exceeded the 5% timing spread
limit. Their A/B spreads were 6.73%/5.14% and 26.73%/35.17%.
The third attempt passed at 1.65%/3.01%. At 2,216 tokens,
swap growth after BA in the second block triggered a repeat
of the entire BAAB block. All warmups passed.
Swap growth caused the following control repeats.

- A `save` (1 excluded)

The raw data retains all exclusions. No accepted run had swap
growth or detected native overlap.

Both Release builds passed 52 CTest cases and 165 pytest tests.

[Raw measurements](../benchmarks/results/m5-max-36gb-pair-hit-index-v1.json)
