# Text encoder W4 QKV trial · #24

2026-12-16 · baseline 424f6fe · M5 Max, 36 GiB · one experiment

Test whether streaming unchanged W4 rows and F32 scales into joint buffers
and projecting 80 heads at once saves time across 50 layers. Compare the
three projections (A) to one projection with head-major views (B) in the
same release build. No repack on disk. Use the local H3 W4 pack, MPSGraph,
depth-one prefetch and both individual and batched graph submissions.

Require identical pre-normalization Q/K/V bytes at every layer and final
embedding files for the short teapot prompt, eight copies and ordered moka
pot / teapot references in each mode. Match streamed bytes and verify actual
dispatches. Time fresh processes without slice hashing. Use at least three
warm ABBA / BAAB / ABBA blocks, record wall, physical footprint, prefetch
wait, overlap and swap growth. Repeat contaminated blocks. Check a complete
1024 performance replay with text cache disabled, warm modulation, unchanged
DiT dispatches and exact latent / PNG. Reject mismatches. Keep defaults
unless a repeatable end-to-end gain exceeds noise and drift stays within 5%.
Run native and Python regression suites.

## Reproduction

Apply the [archived probe](../benchmarks/patches/text-qkv-424f6fe.patch) to
a separate checkout at 424f6fe. Build Release with MLX and the compiled
Metal library. The patch assumes the trusted H3 W4 pack identified in
[the samples](../benchmarks/results/m5-max-36gb-text-qkv-v1.json). Its
environment variables are private to that build. Unset them for A.
Set `ONYX_TRIAL_QKV=1` for B. The previous
[layout check](https://github.com/phantom5125/onyx-infer/issues/24#issuecomment-7660602147)
found disjoint Q, K and V ranges. B uses three source ranges per buffer,
reading directly into 10,240 × 5,120 packed W4 rows and 10,240 × 80 F32
scales. One transpose after projection places heads first. Views split
at heads 64 and 72, preserving the asymmetric head counts without copying.

- For standalone text use `onyx-native text` with `--profile max-quality
  --weights stream --prefetch-weights`, `ONYX_Q4_LINEAR=mpsgraph`,
  `ONYX_TEXT_PREFETCH_DEPTH=1` and `ONYX_TEXT_GRAPH_BATCH` set to 0 or 1.
  Tokenize [the teapot prompt](../benchmarks/requests/teapot-1024.json)
  without special tokens once or repeated eight times with spaces.
  For the third fixture run `onyx.reference.conditioning` with prompt IDs
  2345 and 3456, seed 42, no caches, and gallery files `moka-pot-w4.jpg`
  then `teapot-1024.jpg`. Pass the resulting tokens and vision tensors.
- For parity only, set `ONYX_TRIAL_HASHES=1`. Compare each SHA-256 after
  graph completion on the transposed BF16 Q/K/V bytes before Q/K norm.
  The report stores SHA-256 over the concatenated 150 binary digests
  in layer-major Q, K, V order. Hash the final embedding file separately.
  Exclude these runs from timing. Time the short prompt in fresh processes.
- For complete images use the release benchmark launch command with the
  same teapot, seed 42, 1024², six evaluations, `--priority performance`,
  `--measure-dit`, dense attention, FP32 VAE and a shared modulation cache.
  Leave text caching off. Test normal policy and, separately, force text
  batching with `ONYX_TRIAL_BATCH=1` inside the probe. Warm A and B first.
  Compare A to B within each series. The series run separately and cannot
  establish the effect of enabling batching itself.

Use the release process tree monitor and time through process exit.
Report the median of three within-block medians per arm, with spread
defined as max / min − 1 across the three wall medians. Exclude the
series on positive swap, overlapping native stages or spread above 5%.
Peak is sampled physical footprint. Prefetch wait includes queue drain.
Weight bytes count the encoder store's tensor and scale reads. They
exclude header, token embedding row and vision reads. These counters
do not measure physical SSD traffic or the number of system calls.

## Episode 1 · 2026-12-16 · REJECTED

Keep three projections. B reduced encoder `q4.mpsgraph.f32` calls from
350 to 250, with 13,714,457,600 counted bytes in both arms. B lost two
of three full-image blocks under each submission setting. Its small
standalone differences did not carry through to the text stage of
complete requests. The production runtime and pack are unchanged.

| Scope | Text submission | Arm | Wall s | Text wall s | Text wait s | Peak GiB | Wall spread |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standalone | Individual | A | 1.6304 | 1.6304 | <0.001 | 3.869 | 1.804% |
| Standalone | Individual | B | 1.6148 | 1.6148 | <0.001 | 3.845 | 0.715% |
| Standalone | Batched | A | 1.1922 | 1.1922 | 0.184 | 3.700 | 0.545% |
| Standalone | Batched | B | 1.1885 | 1.1885 | 0.186 | 3.748 | 0.577% |
| 1K | Individual | A | 10.9126 | 2.2232 | 0.482 | 4.789 | 0.159% |
| 1K | Individual | B | 10.9138 | 2.2338 | 0.497 | 4.847 | 0.246% |
| 1K | Batched | A | 10.8767 | 2.2006 | 1.454 | 4.802 | 0.020% |
| 1K | Batched | B | 10.8982 | 2.2119 | 1.452 | 4.883 | 0.201% |

Six A/B pairs covered 69 tokens, 552 tokens and 2,064 tokens including
2,048 vision rows. All 900 pairs of slice digests and all six pairs of
embedding hashes matched. The longer and reference cases tested parity
only. All 24 measured complete requests matched the release latent and
PNG, with 1,200 NAX FP32-scale and eight MPSGraph DiT Q4 calls. No measured
sample had positive swap growth or a detected competing native stage.
No 4K or other-device claim. The separate
[RoPE timing](https://github.com/phantom5125/onyx-infer/issues/24#issuecomment-7660602147)
put CPU table creation below 0.1% of text time on all six fixtures.
