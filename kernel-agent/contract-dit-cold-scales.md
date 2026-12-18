# DiT scale lifetime on first cache fill

2026-12-18 · [#78](https://github.com/phantom5125/onyx-infer/issues/78)
· 4ad3ad2 · one candidate

The [warm study](contract-dit-scale-residency.md) reduced tree peak to
5.291 GiB. Its final cold control used 6.451 GiB, took 31.066 s and
read 85,656,876,608 logical DiT bytes. That single miss establishes
a baseline for investigation only.

Compare A (4ad3ad2) and B (also release all four main-block scale
entries on a successful modulation cache miss). Keep the refiner,
W4S64 format, six evaluations, serial MPSGraph dispatch, FP32 VAE,
dense attention and warm policy fixed. Target M5 Max 36 GiB, 1024²
low-memory text-only teapot, seed 42. Use fresh private cache paths
for each cold request without clearing the OS file cache.

Run CTest and pytest. Separately trace task footprint before and after
modulation setup, before sampling and after each pass. For uninstrumented
Release builds use ABBA, BAAB and ABBA. Compare the median of three
block medians. Exclude and repeat any block with positive swap growth
or a competing native stage. Repeat the series for wall spread above
5% on either arm (max / min − 1 across block medians).

Require exact release latent and PNG, 1,208 MPSGraph FP32 Q4 calls,
the expected miss status and 85,656,876,608 / 91,677,996,608 logical
DiT bytes for A / B. Validate the key and digest on every saved table
and identical table payloads across builds. Check a subsequent hit in
each build with unchanged file, output and 65,535,917,120 read bytes.
Keep disabled caching and write failures separate. Require lower tree
and DiT peaks in all three blocks. Reject if either wall or DiT time
regresses beyond the larger arm spread for that metric. Report time
per GiB saved. Do not generalize to other devices or resolutions.

## Reproduction

Use the [Release build instructions](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release)
with MLX and compiled Metal. For A use 4ad3ad2, which has the same
tree as 1df9590. The A binary matches the final C hash from the
[previous study](../benchmarks/results/m5-max-36gb-dit-scale-residency-v1.json).
Use separate builds of A and B. Run the following from the project root
with the corresponding binary and a fresh directory for each miss.

```bash
ctest --test-dir .build --output-on-failure
.venv/bin/python -m pytest
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
job="$(mktemp -d)"
.venv/bin/python -m onyx.native --priority low-memory --models artifacts/models/h3-w4 \
  --native-bin .build/onyx-native --output "$job/result.png" --width 1024 --height 1024 \
  --prompt "$prompt" --seed 42 --measure-dit --modulation-cache "$job/entry.cache"
```

Use the [release runner](../benchmarks/run_release_benchmarks.py)
`measure` helper with its output set to `$job/entry.json` for the timed
runs. It samples the process tree. The child lifetime peak from
`time -l` can exceed that sampled peak briefly. Use the same private
directory twice for a separate miss / hit check per arm before timing.
Verify the first 32 bytes of the .adaln file match its filename stem
in hex. The next 32 bytes must equal SHA-256 of the remaining 58,189,824
bytes. Keys include the executable digest, so compare payloads across
builds and the entire file within each build.

For the diagnostic pair only, apply the [trace patch](../benchmarks/patches/dit-cold-4ad3ad2.patch)
to 4ad3ad2. Run the launcher directly with `ONYX_TRIAL_COLD` unset for
A or set to 1 for B. For fallback checks use the uninstrumented B build,
replacing the modulation option with `--no-modulation-cache` for disabled
caching or pointing the option at an existing regular file for a write
failure.

## Peak location

The probe logs task footprint, lifetime peak, cumulative logical reads
and Metal allocation. Phases −2 and −1 bracket modulation setup, phase
zero precedes sampling, and phases 1–6 follow the per-step autorelease
pools. Each column below is the lifetime physical peak in GiB so far.

| Probe | Before tables | After save | Before sampling | Pass 1 | Pass 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.005 | 0.739 | 2.686 | 6.368 | 6.465 |
| B | 0.005 | 0.740 | 2.686 | 5.285 | 5.372 |

Both arms read 26,142,079,488 bytes through table setup and
37,471,929,408 through pass one. The footprint difference appears
during sampling. The extra reads start on pass two. These two probes
are excluded from timing.

## Episode 1 · 2026-12-18 · accept on successful first fill

| Cold misses | A | B | Change |
| --- | ---: | ---: | ---: |
| Tree peak GiB | 6.460 | 5.355 | −17.11% |
| DiT peak GiB | 6.433 | 5.338 | −17.02% |
| Wall s | 31.158 | 31.196 | +0.12% |
| DiT s | 25.790 | 25.818 | +0.11% |
| Logical DiT read bytes | 85,656,876,608 | 91,677,996,608 | +6,021,120,000 |

B lowered both peaks in every block. Wall rose in two blocks, with
a median cost of 0.035 s per GiB of tree peak saved. DiT cost 0.026 s
per GiB of child peak saved. Wall spreads were 0.36% / 0.57% and DiT
spreads 0.37% / 0.78%. The small latency changes fit within these
spreads. The extra logical reads may cost more on slower storage.

All 12 measured requests missed the cache. All 16 generated cache
entries including probes and warmups had valid keys, checksums and
identical BF16 payloads. Each build's warm replay reused its original
file unchanged and read 65,535,917,120 bytes. B retained scales on
both disabled caching and a forced write failure, reading 85,656,876,608
bytes in each. All 20 generations reproduced the release latent and
PNG with the expected 1,208 MPSGraph calls. No positive swap deltas,
detected competing native stages or exclusions. The fallback checks
are single observations. No change to other hardware, resolutions,
reference requests or performance priority.

[Traces, cache digests and raw samples](../benchmarks/results/m5-max-36gb-dit-cold-scales-v1.json)
