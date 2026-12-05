# Task Contract: DiT weight I/O on the fused block

- Task name: `dit-weight-io-v1`
- Objective: remove the weight-streaming cost that the fused DiT block
  campaign left untouched. The fused-block contract closed with the DiT stage
  at 24.55 s while the isolated block profile extrapolated to ~14.6 s; the
  unmeasured gap was weight I/O, not GPU work. Quantify how much of the DiT
  stage is weight reads, and stack the existing prefetch and modulation-cache
  options on the fused path.
- Scope: configuration-level composition of `ONYX_DIT_FUSED=1`,
  `--dit-prefetch` and `--modulation-cache` on the 1024x1024 teapot
  request. No kernel, packing, dtype or graph changes; no new buffers.
- Inputs: W4S64 DiT pack, streaming weights (`cache_bytes=0`), BF16
  activations, seed 42, `max-quality` profile.
- Correctness requirements: prefetch and the modulation cache are pure data
  movement, so the fused-path PNG SHA-256 must stay
  `5a7b0537e9a9a7f13d574783eb8c17e962c32ea9d2a5922a0fc5f2301934431e`. The
  per-op path must stay `4160adb7ac0aa777d6cfe8bafaa9284dd0202198a3ea289c377edf8e93b577d1`.
  ctest and pytest must stay green.
- Constraints: no default flips in this contract; every option keeps its
  existing gate. Weight read bytes and read calls are recorded per run so a
  faster wall time can never come from reading less data than the baseline
  configuration claims.
- Validation command: `cmake --build .build && ctest --test-dir .build --output-on-failure`,
  `uv run pytest`.
- Evaluation command: rotated runs of
  `uv run python benchmarks/run_native.py --case benchmarks/requests/teapot-1024.json --label <name> [--dit-prefetch] [--modulation-cache <dir>]`
  with `ONYX_DIT_FUSED` set or unset, a 25 s settle pause between runs, and
  swap sampled per run. Paired ratios per rotation are the drift-canceling
  statistic; a batch with configuration drift above 5% is void.
- Promotion criteria: strict median improvement on the DiT stage, identical
  PNG within a path, read bytes equal to the expected configuration value, and
  no regression in ctest or pytest.

# Baseline evidence (this machine, 2026-12-04, settled)

Per request the DiT stage reads 85,656,876,608 bytes in 2,752 calls. The
profile of a fused run attributed 10.22 s to `fused-dit-block` (300 calls)
and 15.34 s to weight reads, with `prefetch_wait_seconds` at 0.026-0.071 s
once prefetch was on. Reads were therefore the largest remaining non-GPU term,
and the per-op top-read list showed 50 `adaln_proj.linear.weight` reads of
520,224,768 bytes each (26.1 GB) that no prefetch covers.

# Episode 1 (2026-12-04): 2x2 attribution of fusion and prefetch — Promoted

The fused-block campaign measured fusion with prefetch off and reported
1.30x. This episode measured the full matrix under the same conditions so the
two effects stop being confounded.

| Configuration | DiT median | Whole image | vs per-op baseline | PNG |
| --- | ---: | ---: | ---: | --- |
| per-op, no prefetch | 32.26 s | 42.46 s | 1.000x | `4160adb7` |
| per-op, prefetch | 23.70 s | 34.71 s | 1.361x | `4160adb7` |
| fused, no prefetch | 25.34 s | 37.21 s | 1.274x | `5a7b0537` |
| fused, prefetch | 18.40 s | 28.65 s | 1.753x | `5a7b0537` |

Fusion and prefetch are independent and both worth having: prefetch alone is
1.36x, fusion alone is 1.27x, together 1.75x. The fused-no-prefetch median
reproduces the 2026-11-24 fused claim (1.30x), so the earlier number was not
inflated. Read bytes stayed at 85,656,876,608 in every configuration.

# Episode 2 (2026-12-04): modulation cache on the fused+prefetch path — Promoted

The 26.1 GB of synchronous `adaln_proj` reads disappear when the modulation
table is cached. ABBA with four rotations, drift 2.4% / 1.1%:

- fused + prefetch: DiT 18.04 s median, 85,656,876,608 bytes read
- fused + prefetch + modulation cache hit: DiT 13.59 s median, 59,514,797,120 bytes read
- paired ratios 1.318 / 1.333 / 1.328 / 1.348, geomean 1.332x; PNG identical

Stacked against the per-op baseline the DiT stage is 2.374x faster
(32.26 s -> 13.59 s) and the whole image 1.80x (42.46 s -> 23.59 s). The gain is
larger than the 1.17x the cache showed on the per-op path, because the cached
reads were competing with a much shorter GPU phase.

# Episode 3 (2026-12-04): deeper prefetch and no-copy weight mapping — Rejected

Not pursued, on evidence rather than taste. With prefetch on, residual
`prefetch_wait_seconds` is 0.0002-0.005 s per request while 13.03 s of reads
run on the background thread, so a second prefetch depth or an mmap-backed
`newBufferWithBytesNoCopy` path has no measurable headroom. Whole-step
single-graph fusion stays deferred for the reason already recorded in
`contract-dit-fused-block.md`.

# Measurement hygiene note (reusable)

Two batches in this session were void. System swap sat at 12.15 GB of 13.3 GB
and the 85.66 GB per-request read pattern kept evicting the page cache, so one
configuration ranged 17.3-39.1 s within a single batch and pair ratios
inverted. Sample `vm.swapusage` before every run, add a settle pause, and
void any batch whose per-configuration spread exceeds 5%. Only settled numbers
are recorded in `benchmarks/results/m5-max-36gb-dit-weight-io-v1.json`.

# Where the DiT stage stands now

Profiling the winning configuration: DiT 13.85 s, of which `fused-dit-block`
is 10.84 s over 300 calls (36.1 ms per block) and every other op totals 0.27 s.
The remaining GPU time is the MPSGraph dequantize+matmul ceiling already
documented as a dead end (E9). Weight I/O is no longer a term in the DiT
stage. Campaign closes here; whether to flip `ONYX_DIT_FUSED`, prefetch or the
modulation cache to default is left to the user.

# Default flip (2026-12-05, user decision)

The user chose to make prefetch and the modulation cache the default and to keep
`ONYX_DIT_FUSED` opt-in, on the grounds that only fusion changes the numeric
path.

- `onyx native-generate` now prefetches whenever the DiT weight-cache budget is
  zero and reuses the modulation tables from `artifacts/cache/modulation`
  (`ONYX_MODULATION_CACHE` or `--modulation-cache` override it).
  `--no-dit-prefetch` and `--no-modulation-cache` restore the previous
  behaviour, and an explicit `--dit-prefetch` with a nonzero budget still
  errors.
- `benchmarks/run_native.py` passes both switches explicitly so historical plan
  ids stay reproducible: `--no-dit-prefetch` keeps
  `native.mpsgraph.q4.stream.v1`, `--dit-prefetch` keeps
  `native.mpsgraph.q4.prefetch.v1`, and an unlabeled run records
  `native.mpsgraph.q4.default.v1`.
- Verification (teapot-1024, seed 42, `ONYX_DIT_FUSED` unset): the default run
  echoed prefetch true and modulation cache hit with 59,514,797,120 bytes read;
  the explicit legacy run echoed prefetch false and cache disabled with
  85,656,876,608 bytes read; both produced the per-op PNG
  `4160adb7ac0aa777d6cfe8bafaa9284dd0202198a3ea289c377edf8e93b577d1`. pytest
  71 passed. The wall times of that verification batch are deliberately not
  recorded as evidence: the machine was under external load (swap 9.76 GB of
  10.24 GB, a Chrome renderer at 95% CPU), which is exactly the condition the
  hygiene note above says to void.
