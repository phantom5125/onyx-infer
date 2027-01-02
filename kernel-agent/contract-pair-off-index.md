# Indexed modulation for two references with caching disabled

2027-01-02 UTC · [#194](https://github.com/phantom5125/onyx-infer/issues/194)
· bea0338 · Apple M5 Max 36 GiB · H3 W4S64

The [serial-buffer comparison](../benchmarks/results/m5-max-36gb-pair-off-serial-v1.json)
measured 54.979 s of DiT in 66.863 s at 2,131 combined tokens and
55.793 s of DiT in 67.789 s at 2,216. Compare gathering six BF16
tensors per block (A) with indexing the compact table in both
normalization and gated residuals (B).

## Scope and decision

Only change low-memory 1024² edits with two 32×32 grids, at most
2,216 combined text and vision tokens, explicit
`--no-modulation-cache`, individual blocking MPSGraph projections,
no prefetch and zero weight cache budget on M5 Max 36 GiB. Keep
serial weight and scale buffers, the 4,096 MiB MLX free-buffer
limit, bypassed conditioning caches, eager table computation,
dense attention, six PDD evaluations, RNG and FP32 VAE. Preserve
cache hits, saves, failures, performance and other shapes. No
changes to kernels, packing, cache format, buffer sizes or flags.

Require Release CTest and pytest on each build. Require bitwise
equality on all four BF16 outputs and lower median operator time
at both 5,203 and 5,288 rows. Report avoided intermediate bytes
separately from physical peaks.

Check disabled status with no modulation file access or creation,
no lazy production, 1,208 MPSGraph Q4 calls and 91,680,082,496
logical DiT weight bytes. Check 1,200 main scale reads per build
in separate profiles. Pin tokens, conditioning, embedding, noise,
latent and PNG. Cover reversed order, seed 43, 2,217 tokens,
saved and reopened tables, blocked writes, one and three images,
text-only, 4096² and performance priority.

After matched warmups rotate ABBA, BAAB, ABBA with 100 repetitions
per operator block and one per edit block. Compare medians of
three block medians. Retain and repeat swap growth, overlapping
native work, model service activity of at least 0.1 CPU seconds
per request (0.15 at 4096²), or within-arm spread above 5% for
operator, wall or DiT time (max/min minus one).

At each length require lower full and DiT times in all three
blocks with median gains above both corresponding spreads.
Allow at most 1% growth in each median physical peak (sampled
process tree and DiT). Keep gathered rows on uncertainty.

## Reproduction

Use separate Release binaries with the same Metal library.
The probe uses five label and 1,026 vision and delimiter tokens
per reference, 69 or 154 prompt tokens and 1,024 patches per
reference and target.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pairoffindex-local
for rows in 5203 5288; do
  .build/onyx-dit-modulation-probe "$rows"
done
```

Follow the [serial edit procedure](contract-pair-off-serial.md#reproduction)
and use the [same requests](../benchmarks/results/m5-max-36gb-pair-off-serial-v1.json).
Run the teapot prompt with teapot then Moka pot, seed 42, and the
lettering prompt with Moka pot then teapot, seed 777. Start a fresh
unprofiled process per edit. Include launch, tensor hashing and exit
in wall time. Set `ONYX_DIT_WEIGHT_PROFILE=1` only for a separate
2,131-token edit per build.

## Episode 1 · 2027-01-02 UTC · PROMOTED

Full wall time fell 1.70–1.98 s (2.54–2.98%) and DiT time fell
2.96–3.61%. Both improved in all six blocks, with median gains
above both corresponding spreads. The DiT physical peak fell
313–374 MiB and the sampled process-tree peak fell 165–190 MiB.
Tree sampling can miss short peaks. These measurements cover
two requests on one device.

All 24 timed edits matched the pinned tokens, conditioning,
embedding, noise, latent and PNG hashes. Both builds ran 1,208
MPSGraph Q4 calls and read 91,680,082,496 logical DiT weight
bytes per edit. Separate 2,131-token profiles confirmed 1,200
main weight reads and 1,200 main scale reads on each build.

| Tokens | Metric | A gathered | B indexed | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,131 | Full edit (s) | 66.322 | 64.346 | −2.98% | 0.16% / 0.10% |
| 2,131 | DiT (s) | 54.429 | 52.463 | −3.61% | 0.11% / 0.12% |
| 2,131 | Preparation (s) | 3.849 | 3.854 | +0.14% | 0.96% / 0.40% |
| 2,131 | Sampled tree peak (GiB) | 6.965 | 6.804 | −2.32% | 1.06% / 0.57% |
| 2,131 | DiT physical peak (GiB) | 6.913 | 6.608 | −4.42% | 0.29% / 0.64% |
| 2,216 | Full edit (s) | 67.126 | 65.424 | −2.54% | 0.15% / 0.31% |
| 2,216 | DiT (s) | 55.064 | 53.435 | −2.96% | 0.34% / 0.48% |
| 2,216 | Preparation (s) | 3.894 | 3.881 | −0.33% | 0.96% / 1.27% |
| 2,216 | Sampled tree peak (GiB) | 6.970 | 6.784 | −2.66% | 0.20% / 0.47% |
| 2,216 | DiT physical peak (GiB) | 6.965 | 6.600 | −5.25% | 1.72% / 0.00% |

Direct indexing avoids six expanded BF16 outputs per block.
The operator probe measures both norms and gated residuals,
excluding attention, projections and weight reads. All four
outputs matched bitwise at both shapes. Avoided output counts
six tensors of shape [rows, 5376] per block. Physical memory
depends on tensor lifetimes and allocator reuse.

| Rows | A gathered (ms) | B indexed (ms) | Change | Avoided output (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 5,203 | 17.989 | 11.146 | −38.04% | 320.11 |
| 5,288 | 18.000 | 11.141 | −38.11% | 325.34 |

Twenty supplemental edits covered both builds on reversed image
order, seed 43, 2,217 tokens, cache saves, reopens, blocked writes
and separate weight profiles. Candidate-only checks covered one
and three references, text-only, 4096² and performance saves and
hits. All matched pinned outputs. Reversing image order produced
the expected distinct hashes.

The 2,217-token case, low-memory pair saves, hits and failed
writes kept gathered rows. Reopens preserved table checksums,
inodes, sizes and modification times. Blocked paths stayed intact.
Both performance references missed then hit their private vision
and VAE caches. Tests cover unavailable caches and equal-area
grids with different dimensions.

Swap growth caused repeats of the A warmup at 2,131 tokens,
the B warmup at 2,216 tokens and the third block (ABBA) at
2,216 tokens. The following controls also required repeats for swap growth.

- A `save` (1 excluded)

The raw data retains all exclusions. No accepted run had swap
growth or detected native overlap.

Both Release builds passed 52 CTest cases and 165 pytest tests.

[Raw measurements](../benchmarks/results/m5-max-36gb-pair-off-index-v1.json)
