# Serial DiT reads for one warm reference

2026-12-20 · [#94](https://github.com/phantom5125/onyx-infer/issues/94)
· baseline 506f8ed · one candidate

H3 W4S64 on Apple M5 Max 36 GiB. Use the 1024² seed-42 teapot
request and site/assets/gallery/teapot-1024.jpg as one reference.
Use low-memory priority with no reference caches and a private warm
modulation cache. Keep six PDD evaluations, FP32 VAE, individual
blocking MPSGraph submissions, gathered conditioning and the existing
read order. Reuse the text-only pair for the four main projections
only for a modulation hit, one 32×32 reference grid and at most
1,185 conditioning tokens. Keep all existing text-only selections.
No new buffers, packs, precision changes or generalization to other
devices. Never reuse mutable storage with prefetch or deferred work.

## Decision

Gate both builds on Release CTest and pytest. Profile one warm request
per arm outside timing. Expect 1,200 scale reads instead of 200 with
6,021,120,000 extra logical bytes. Check identical conditioning,
1,208 MPSGraph Q4 dispatches, latent, PNG and cache integrity. Test
a different seed. Check failed selection at the boundaries, first
fill and performance priority. Reject incorrect output immediately.

After warmups run full edits in ABBA, BAAB, ABBA order. A is stock
and B selects the existing serial pair on the bounded warm edit.
Use the median of each arm within each block and then the median of
the three blocks. Reject contaminated blocks (swap growth or other
native work) and repeat on wall or DiT spread above 5% (max/min − 1).
Require faster wall and DiT in every block with overall gains above
the larger corresponding spread, lower median DiT physical peak and
no process-tree peak increase beyond 1%. Report all attempts and
keep stock if the evidence is inconclusive.

## Reproduction

Build each revision separately in Release mode with compiled Metal and
MLX following the [campaign guide](../docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release).
The baseline executable matched the local 506f8ed build by SHA-256.
The two executables use identical Metal libraries. Run CTest and
`.venv/bin/python -m pytest` before timing. Give each binary a separate
empty directory. Keep OS file caches intact.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory \
  --models artifacts/models/h3-w4 --native-bin "$binary" \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --reference site/assets/gallery/teapot-1024.jpg \
  --modulation-cache "$cache" --measure-dit --output "$png"
```

Use the [release measurement loop](../benchmarks/run_release_benchmarks.py)
with the extra reference argument. Each invocation launches a fresh
Python child and runs `onyx.native.generate`. Include hashing individual
tensor payloads from vision, references, embedding and noise in both
arms before temporary output cleanup. Record wall through exit, poll
process-tree footprint and collect the DiT lifetime peak separately.
Clear inherited Onyx overrides. Fill each cache once, then run one hit
with `ONYX_DIT_WEIGHT_PROFILE=1` for direct reads. Profile the four
projections in each of 50 main blocks. Exclude both calls from timing.
Warm A and B once without instrumentation before the three paired blocks.

A preliminary stock fill produced the expected PNG but the NumPy
reader could not decode a BF16 tensor. Exclude that launch. Hash the
raw safetensors byte ranges by tensor name. The initial whole-cache
comparison also flagged different headers. The key incorporates the
executable digest. Check filename against header and payload against
its embedded SHA-256. Require matching payloads across arms and
unchanged complete files on hits within each arm. The saved B fill
was rechecked this way.

For scope checks, repeat with seed 43 and with the lettering prompt in
`attention-lettering-4096.json` plus ` Include an index number.` at
1024² with seed 777 and the same teapot reference. The latter reaches
1,185 conditioning tokens. Also run a warm performance edit with a
private vision directory. The 4096² text-only seed-42 release case
checks the existing fallback using low-memory priority and a fresh
modulation directory. These are output checks only.

## Episode 1 · 2026-12-20 · warm edit

| Median | A | B | Change |
| --- | ---: | ---: | ---: |
| Wall (s) | 41.352 | 39.447 | −4.61% |
| DiT (s) | 32.990 | 31.134 | −5.62% |
| DiT physical peak (GiB) | 7.219 | 5.974 | −17.25% |
| Sampled process tree (GiB) | 12.156 | 12.156 | +0.003% |

The wall and DiT improvements exceeded the largest observed spread
(0.73% wall and 0.74% DiT, rounded up). All three blocks improved on
both times and the DiT peak. The tree peak rose by 401,348 bytes,
within observed spread. No timed blocks were excluded. All 12 timed
runs matched the seed-42 reference latent and PNG from
[#48](https://github.com/phantom5125/onyx-infer/pull/48).
The [raw results](../benchmarks/results/m5-max-36gb-dit-warm-reference-v1.json)
store the shared digests in `identities`, referenced by seed.

Each arm made 1,208 FP32-scale MPSGraph Q4 calls per edit. Separate
instrumented hits showed the same 1,200 weight reads. Scale reads
rose from 200 to 1,200 and total DiT reads from 59,516,883,008 to
65,538,003,008 bytes. Peak tracked weight payload fell from
1,504,345,152 to 295,927,808 bytes. These counters describe
foreground reads and weight buffers. Disk traffic depends on the
OS cache. Physical footprint is measured separately. The 86,704,128-byte pair remains private to the store.

The first fill still read 85,658,962,496 bytes in both builds.
The performance control kept prefetch, two-deep submission and
59,516,883,008 read bytes. Seed 43 matched across builds. Boundary
tests also cover two images, a different grid of equal area, 1,186
tokens, disabled caching and cache failures. Unit tests cover these fallback branches. Full-generation checks
cover the first fill and performance control.

A separate replay of `onyx.reference.conditioning` alone with the
same seed-42 request and no reference caches reached a median
12,973,755,056 bytes via macOS time -l. Each of three launches matched
all nine vision and reference tensor digests. This stage alone nearly
reproduced the full peak before DiT. [#95](https://github.com/phantom5125/onyx-infer/issues/95)
tracks attribution within that process.

**Decision.** Promote only the bounded warm path. The 1,185-token
lettering edit matched across builds including conditioning, latent
and image bytes. The text-only 4096² fallback matched the current
release PNG and latent and read 85,656,876,608 bytes on the first
fill. No timing claim applies to these two controls. All 23 retained
reference runs and the 4K control completed with no positive swap
deltas or detected concurrent native jobs. Release CTest passed 31/31
and pytest 158/158 on both builds.
