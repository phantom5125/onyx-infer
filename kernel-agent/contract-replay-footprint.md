# Recover replay process tree footprint on macOS

2026-12-20 · [#91](https://github.com/phantom5125/onyx-infer/issues/91)
· baseline 0bd387d · one candidate

The locked psutil 7.2.2 on macOS 27.2.1 returns RSS, VMS, faults,
page-ins and USS from `memory_full_info()`. It does not return
`phys_footprint`. The original monitor recorded zero footprint for
300/300 live reads and fell back to RSS in all eight replay fixtures.
The release sampler already calls `proc_pid_rusage` independently.

## Decision criteria

Preserve the replay schema, image path, CLI, polling interval and RSS
fallback. Recover physical footprint using macOS rusage v0. Verify the
metric source. Do not report a partial tree as a complete footprint
when a live child is inaccessible. Retain RSS on denial or missing API,
tolerate rapid exits and keep the release sampler's behavior.

Run pytest, Release CTest and contract validation before timing.
Check a known touched allocation in a subprocess tree against the
independent release sampler. Check cleanup after termination. Compare
stock and candidate memory reads and actual replay suites with identical
inputs in ABBA, BAAB, ABBA order after warming both. Report medians of
three within-block medians. Repeat on spread above 5% within an arm
(max/min − 1). Require lower sampling time in all blocks beyond the
larger spread and no more than 5% median replay overhead. Require the
same fixture images, positive physical peaks for all candidate replays
and working RSS fallback. Check a real warm 1024² seed-42 H3 teapot
against the independent release sampler on the same process tree.
Require release latent and PNG, peaks within 5%, no positive swap growth
or detected overlapping native jobs. Do not claim an inference speedup.

## Revision after the first H3 check

The status-based check fell back to RSS on the warm H3 request.
In a tight poll over 240 short-lived Python children there were 16
false invalidations. A second trace showed that a PID can still
report idle after a task memory read raises NoSuchProcess. Recheck
task memory on a missing footprint, retain fail-closed handling
for a denied or still readable process, then repeat the controls.
Keep the original measurements. Use nine batches of 12,000 reads
per observation after the initial 1,000-read batches exceeded the
spread limit twice. Repeat the H3 warm request twice more.

## Method

M5 Max, 36 GiB, macOS 27.2.1, CPython 3.13.18, psutil 7.2.2.
See the [samples](../benchmarks/results/m5-max-36gb-replay-footprint-v1.json).
A uses 0bd387d. B uses the indicated revision of the monitor.
Hashes in `stock` and `candidate` identify the source of `replay.py`.
Each series warms A and B once. Rows retain order, with blocks
numbered from 1. Read values are the median of nine batch averages
in µs per call to `memory_bytes` on a sleeping Python child with
64 MiB touched. Its parent touched 32 MiB. The tree check samples
both together. `longer_read_batches` and `task_check` use 12,000 reads
per batch. The other two series use 1,000.

Suite values are seconds around a fresh `python -m pytest` invocation
of the six stock replay tests selected by `-k 'not process_monitor'`.
Both temporary package copies point to the same repository root.
Each invocation runs eight real replay subprocesses using synthetic
generators. Read back each protobuf, check seed 42, verify the PNG
digest against the file and check peak selection and source.
These timings exclude the contract watchdog. H3 measurements run
two independent readers simultaneously on one tree, with distinct
poll schedules. The release reader retains its best-effort policy.

## Episode 1 · 2026-12-20 · rejected

The short batches showed 5.21% and 5.49% B spread. The longer
repeat measured 12.612 vs 1.872 µs. The suite took 1.0563 vs
1.0672 s (+1.02%). All 48 B fixtures captured physical memory.
The warm H3 check still lost the peak (0 vs 5,139,762,608 bytes
from the release reader). Checking PID status after a failed
memory read could invalidate the whole run during child teardown.

## Episode 2 · 2026-12-20 · promoted

Rechecking task memory on a missing footprint preserved the peak on
exit. The 240-child stress test showed no false invalidations in 392
polls. The 32 + 64 MiB tree measured 117,261,416 physical bytes in
both readers, with 136,724,480 RSS bytes. Both sampling threads
joined and the tree exited. Another 50 fast exits completed.

| Median | Stock | Candidate | Change |
| --- | ---: | ---: | ---: |
| Single-process read | 12.450 µs | 1.838 µs | −85.24% |
| Six-test suite | 1.0593 s | 1.0642 s | +0.46% |
| Physical peaks in timed records | 0/48 | 48/48 | +48 |

Read time fell in every block with maximum spread 0.76%. Suite
spread stayed below 0.51%. All 96 fixture PNGs had the same digest.
No swap growth was observed. Release CTest passed 31/31, pytest
158/158 and the local contract passed.

| H3 W4 performance, seed 42, 1024² | RSS (bytes) | Physical (bytes) | Release reader (bytes) | Difference |
| --- | ---: | ---: | ---: | ---: |
| Modulation cache fill | 1,888,206,848 | 5,232,709,184 | 5,212,278,312 | +0.39% |
| Hit 1 | 2,137,505,792 | 5,135,306,136 | 5,142,318,464 | −0.14% |
| Hit 2 | 2,158,329,856 | 5,214,801,376 | 5,187,931,616 | +0.52% |
| Hit 3 | 2,132,901,888 | 5,135,928,800 | 5,176,921,496 | −0.79% |

All four runs matched the published latent and PNG with zero swap
growth and no overlapping native jobs detected. This checks metric
agreement on one host, model, priority and request. It provides no
evidence of inference acceleration or of the cause of old CI stalls.
