# Pair adjacent DiT projection and scale reads

2026-12-18 · [#80](https://github.com/phantom5125/onyx-infer/issues/80)
· baseline ba0c7c8 · one candidate

The [first-fill controls](contract-dit-cold-scales.md) recorded
65,535,917,120 warm DiT bytes with scale eviction. The 50 main blocks
read four W4S64 matrices and their FP32 scales on each of six passes.
Their 1,200 adjacent pairs account for 65,028,096,000 bytes. Can two
separate shared Metal buffers be filled faster with one preadv?

Run CTest and pytest. Profile warm 1024² low-memory text-only H3
teapot requests on M5 Max 36 GiB, seed 42, serial MPSGraph, dense
attention and FP32 VAE. Check release PNG and latent hashes, 1,208
MPSGraph Q4 calls and the store counters per tensor. Separate store
allocation and read time. Do not infer throughput from a profile.

In an isolated Release probe use the same pack, offsets, traversal
and fresh shared buffers. Hold data and scale byte lengths fixed.
Compare A (two pread loops) and B (one preadv loop) over six scans.
Verify all 200 pairs byte for byte outside timing. Check advancement
after partial reads on either side of the boundary, early EOF,
invalid and disjoint ranges and cached scales. Count kernel calls
separately from logical ranges. Leave the file cache alone.

Warm both arms. Use ABBA, BAAB and ABBA with fresh processes, excluding
blocks with positive swap growth or competing native stages. Use the
median of three within-block medians and repeat the series for wall
spread above 5% (max / min − 1 per arm). Require lower scan time in
every block and a median improvement exceeding the larger arm spread
before runtime integration. Integration would require a separate
full-generation comparison with the same design, exact hashes,
dispatches and bytes, no peak increase and repeatable wall and DiT
wins beyond noise. Preserve the existing path otherwise.

## Reproduction

Use the [Release build](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)
and a local H3 W4S64 pack. Use a warm modulation directory with the
[teapot command](contract-dit-cold-scales.md#reproduction) and
`ONYX_DIT_WEIGHT_PROFILE=1`. The release runner clears ONYX variables,
so set the flag in the child environment after filtering when using
its `measure` helper. In the DiT stage stdout inspect
`foreground_weight_reads.synchronous` and the direct reads of the
four projection names per block and their `/scale` entries.

```bash
ctest --test-dir .build --output-on-failure
.venv/bin/python -m pytest
xcrun clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Werror \
  -framework Foundation -framework Metal \
  benchmarks/kernel-experiments/dit_paired_reads.mm -o .build/dit-paired-reads
for arm in verify A B A B B A B A A B A B B A; do
  .venv/bin/python benchmarks/wait_idle.py --timeout 240 -- \
    .build/dit-paired-reads artifacts/models/h3-w4/transformer.onxpack "$arm"
done
```

Exclude verification and the first A and B warmups. Record the probe's
`scan_s` separately from process wall (`seconds`). For the archived
samples a parent process used the release runner's footprint monitor
and checked swap before and after each child. Both arms allocate
both buffers before reading and release them after each pair. The
probe omits graph execution, other tensors and header parsing from
the timed loop. Its working set and buffer lifetimes differ from a
full generation. The four projections follow QKV, attention output,
FC1 and FC2 order within each block.

The probe checks partial reads on either side of the split and exactly
at the boundary, EOF partway through the second buffer, and the cached
scale exclusion predicate. It has no cache of its own. In verify mode
it compares all 200 real pairs with independent reads. The reported
calls and bytes exclude the verification reference and pack header.
A synthetic pack used 200 matrices of shape [1, 64], each with 32 data
bytes, an eight-byte gap and four scale bytes. The probe fell back to
400 individual reads. Overlapping the first scale by one byte or
truncating the last one by a byte failed range validation.

## Episode 1 · 2026-12-18 · reject paired reads

Three profiled warm baseline generations had a median 21.871 s DiT
stage. The transformer store recorded 3,646 synchronous tensor reads
per generation. Median time in pread was 6.489 s and allocation took
45.3 ms. Every main-block weight and scale was read six times. The
weights totaled 57,802,752,000 bytes and the scales 7,225,344,000.
All three runs matched release latent and PNG hashes and ran 1,208
MPSGraph FP32 Q4 calls. These are baseline observations only.

| Six-pass isolated probe | A · pread | B · preadv |
| --- | ---: | ---: |
| Data and scale ranges | 2,400 | 2,400 |
| Read calls | 2,400 | 1,200 |
| Block 1 scan s | 5.181 | 5.209 |
| Block 2 scan s | 5.212 | 5.200 |
| Block 3 scan s | 5.180 | 5.197 |
| Median scan s | 5.181 | 5.200 |
| Median read loop s | 4.802 | 4.818 |
| Median process wall s | 5.218 | 5.237 |

All 200 pairs were adjacent and matched byte for byte. Each timed
process read 65,028,096,000 bytes. No positive swap deltas, detected
competing native stages or excluded blocks. Scan spreads were 0.61%
and 0.24%, with process wall spreads of 0.61% and 0.25%. The paired
arm lost two blocks. Its median scan time rose 0.37%, within observed
variation. The call reduction alone does not justify changing the
store. No candidate generation was run. This finding covers serial
reads on this M5 Max and pack only.

[Probe source](../benchmarks/kernel-experiments/dit_paired_reads.mm) ·
[Measurements and validation](../benchmarks/results/m5-max-36gb-dit-paired-reads-v1.json)
