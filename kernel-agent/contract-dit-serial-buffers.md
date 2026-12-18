# Bounded read buffers for serial DiT

2026-12-18 · [#82](https://github.com/phantom5125/onyx-infer/issues/82)
· baseline 93a22c4 · one candidate

The [serial read study](contract-dit-paired-reads.md) measured 6.489 s
of synchronous pread and 45.3 ms of allocation per warm 1K teapot.
An isolated six-pass scan took 5.181 s. Test whether filling the same
shared Metal buffers reduces time spent in pread. Leave the pack,
two separate reads, order, shapes, graph arithmetic and defaults fixed.

Use M5 Max 36 GiB. Compare fresh storage (A) with one 77,070,336-byte
weight and one 9,633,792-byte FP32 scale destination (C). Include first
allocation in timing. Check all 1,200 pairs byte for byte against fresh
reads outside timing. Record read and scan time, allocation count, peak
buffer capacity, task faults and sampled footprint. Require 2,400 calls
and 65,028,096,000 bytes per timed scan. Run CTest and pytest.

For each workload warm both arms. Use ACCA, CAAC, ACCA in fresh
processes and the median of three block medians. Exclude blocks with
positive swap growth or competing native jobs. Repeat a series if
wall spread (max / min − 1 across block medians) exceeds 5% in
either arm. Also require scan spread ≤5% for the isolated test. Stop
if scan time does not improve in every block and beyond the larger
arm spread at the median.

If promising, test blocking MPSGraph on the existing scale-release
path only. Keep scratch private to one serial consumer. Check short
reads, bounds, cleanup and fallbacks. Require full warm 1024²
low-memory text-only seed-42 teapot with dense attention and FP32
VAE to reproduce release latent and PNG, 1,208 MPSGraph FP32 Q4 calls
and 65,535,917,120 DiT read bytes. Require wall and DiT improvements
in every block and beyond each larger arm spread at the median.
Keep tree and DiT peak within 3% of A and below the old retained-scale
peaks. Reject on incorrect output or inconclusive evidence.

## Isolated gate and integration scope

A took 5.170 s versus C at 3.160 s (−38.88%). All three blocks
improved. Scan spreads were 0.47% and 0.24%. Proceed to the complete
generation gate. The current eviction policy covers both warm hits and
successful first fills. Before enabling reuse for first fills, apply
the same timing, output and peak gates independently with a fresh
modulation directory per request and 91,677,996,608 DiT read bytes.
Check disabled caching and performance as separate controls.

## Reproduction

Use the [Release configuration](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)
with MLX and compiled Metal. The stock binary matches the final
candidate hash from [#79](../benchmarks/results/m5-max-36gb-dit-cold-scales-v1.json).
The subsequent merge and read-probe PR did not change the runtime.
Run these commands after installing the same H3 W4S64 package.

```bash
ctest --test-dir .build --output-on-failure
.venv/bin/python -m pytest
xcrun clang++ -std=c++20 -O3 -fobjc-arc -Wall -Wextra -Werror \
  -framework Foundation -framework Metal \
  benchmarks/kernel-experiments/dit_paired_reads.mm -o .build/dit-paired-reads
for arm in verify-reuse A C A C C A C A A C A C C A; do
  .venv/bin/python benchmarks/wait_idle.py --timeout 240 -- \
    .build/dit-paired-reads artifacts/models/h3-w4/transformer.onxpack "$arm"
done
```

In the probe, A and C each read the weight and scale separately.
B remains the earlier preadv experiment. Exclude verification and the
first warmup in each arm. Verification performs six scans and compares
every pair to fresh independent reads. Its read counters exclude the
reference, while its elapsed time and task faults include the reference.
Use the task event fault delta as an indicator of page activity. It
includes faults unrelated to buffer writes. Capacity counts requested
buffer bytes only, separate from sampled physical footprint.

| Six-pass probe median | Fresh A | Reused C |
| --- | ---: | ---: |
| Allocations | 2,400 | 2 |
| Maximum pair capacity in bytes | 86,704,128 | 86,704,128 |
| Task page faults | 3,969,002.5 | 5,293 |
| Read loop s | 4.787 | 3.159 |
| Scan s | 5.170 | 3.160 |
| Process wall s | 5.211 | 3.200 |

For complete requests use the [first-fill instructions](contract-dit-cold-scales.md#reproduction)
with each build's own directory for warm hits and a new private
directory per miss. Keep OS file caching intact. Check the cache key,
payload checksum and published latent and PNG on every cacheable
request. Collect separate diagnostics with `ONYX_DIT_WEIGHT_PROFILE=1`
as in the [read study](contract-dit-paired-reads.md#reproduction).

## Buffer lifetime

Only the four main-block projections use these private destinations.
The unbatched MPSGraph run with a results dictionary completes before
returning. Neither tensor enters the weight or scale cache. Deferred
graph submissions, other backends, prefetch, weight caching, retained
scales and unsupported shapes use the regular path. The store owns
the buffers for its lifetime and charges their capacity once. The
native test exercises a short scale read and retry, an undersized
declared range, output and public handle stability, payload accounting
and deferred submissions.

## Episode 1 · 2026-12-18 · accept for the serial scale-release path

| Full 1024² generation | Fresh A | Reused C | Change |
| --- | ---: | ---: | ---: |
| Warm wall s | 26.725 | 23.977 | −10.28% |
| Warm DiT s | 21.361 | 18.647 | −12.71% |
| Warm tree peak GiB | 5.301 | 5.165 | −2.57% |
| Warm DiT peak GiB | 5.300 | 5.136 | −3.11% |
| First fill wall s | 31.497 | 28.408 | −9.81% |
| First fill DiT s | 26.124 | 23.033 | −11.83% |
| First fill tree peak GiB | 5.351 | 5.259 | −1.72% |
| First fill DiT peak GiB | 5.324 | 5.196 | −2.39% |

Wall, DiT time and both peaks fell in every block of both series.
Warm wall spreads were 1.05% / 0.87% and first-fill spreads were
0.67% / 1.08%. All DiT spreads were below 1.5%. All 24 timed requests
matched the published latent and PNG with 1,208 MPSGraph FP32 Q4
calls. Logical DiT bytes remained 65,535,917,120 on hits and
91,677,996,608 on successful fills. The OS file cache was left intact.

Three additional profiled warm requests per arm recorded a median
6.548 → 4.625 s in synchronous pread and 44.39 → 8.14 ms in allocation.
Both recorded 3,646 synchronous calls. Peak tracked transformer payload
fell from 322,119,744 to 295,927,808 bytes. A separate candidate run
with caching disabled read 85,656,876,608 bytes. The performance
control kept 1,200 NAX and eight MPSGraph calls at 59,514,797,120 bytes.
Those controls establish parity only.

All 38 full requests, including warmups, controls and diagnostics,
matched release hashes and had no swap growth or competing native
stages detected. No blocks were excluded. Do not extrapolate to M4,
4K, reference edits or a different file cache state.

[Raw checks and interleaved samples](../benchmarks/results/m5-max-36gb-dit-serial-buffers-v1.json)
