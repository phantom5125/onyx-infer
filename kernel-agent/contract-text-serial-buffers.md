# Bounded serial text projection buffers

2026-12-18 · [#84](https://github.com/phantom5125/onyx-infer/issues/84)
· baseline 2c7ae89 · one candidate

The [text scale study](contract-low-memory-text-scales.md) measured
standalone walls of 2.578 s for 69 tokens and 5.473 s with two prepared
references. Its low-memory runs read 13,714,457,600 bytes in 900 calls.
After [DiT buffer reuse](contract-dit-serial-buffers.md), the warm 1K
teapot took 23.977 s with 5.165 GiB tree peak. Recheck stock against
a private pair of 65,536,000 W4 and 8,192,000 FP32 scale bytes for
350 serial text projections. Preserve the DiT limits and arithmetic.

Scope to explicit low-memory single inputs on M5 Max 36 GiB without
prefetch or batching, using MPSGraph and H3 W4S64. Run CTest and pytest.
Check projection shapes and ranges, short reads, retries, retained
handles and deferred submissions. Profile 69, 552 and 2,064 tokens.
Require archived embeddings, reads and call counts. Check performance
single and paired text separately.

Time 69-token and 2,064-token standalone requests and full warm 1024²
seed-42 teapot generations with dense attention, six passes and FP32
VAE. Require identical published latent and PNG, 65,535,917,120 DiT
bytes and 1,208 MPSGraph FP32 Q4 calls. Warm both builds, rotate ABBA,
BAAB and ABBA in fresh processes. Exclude whole blocks with positive
swap growth or detected native contention. Repeat the series if wall
spread exceeds 5% on either arm (max / min − 1 across block medians).
Compare medians of block medians. Require lower wall and text time in
every block and median improvements beyond each larger arm spread.
Keep text and tree peak within 3% of A and below the pre-eviction
baselines. Preserve defaults for workloads with inconclusive results.

## Repeat rule for unstable short encodes

The first three 69-token series exceeded 5% spread on at least one
arm. All 36 samples remain excluded. Before collecting any more short
encodes, increase each block to three repetitions of its assigned
four-run order. Take one final series, using six samples per arm for
each block median. Keep all other gates fixed and report the discarded
series. The reference and full-image series use the original blocks.

## Setup and reproduction

Use the [text scale study](contract-low-memory-text-scales.md#reproduction)
commands and inputs. The stock Release executable matches C from
[the DiT study](../benchmarks/results/m5-max-36gb-dit-serial-buffers-v1.json).
Use a separate Release build with identical MLX and Metal settings
for the candidate. Run `ctest --test-dir .build --output-on-failure`
and `.venv/bin/python -m pytest`. Clear inherited ONYX variables and
set `ONYX_PROFILE=1` only for direct read diagnostics. Measure fresh
text processes through exit with the release footprint monitor.
Use the same prepared vision and token hashes as in the QKV study.
For complete images, use the release runner's `measure` function with
the seed-42 teapot and distinct warmed modulation directories for
each executable. Leave file caching intact.

In the local text pack the 50 active layers contain five W4S64 matrix
shapes. All 700 weight and FP32 scale ranges are disjoint, in bounds
and exactly the expected sizes. These account for 13,713,408,000
bytes out of 13,714,457,600 profiled store bytes. The latter includes
other layer tensors and excludes token rows, pack headers and vision.

| Matrix rows × columns | Projections |
| --- | ---: |
| 8,192 × 5,120 | 50 |
| 1,024 × 5,120 | 100 |
| 5,120 × 8,192 | 50 |
| 25,600 × 5,120 | 100 |
| 5,120 × 25,600 | 50 |

The candidate limits either dimension to 25,600 and the product to
25,600 × 5,120. The existing DiT limits stay at 28,672 rows, 14,336
columns and 28,672 × 5,376 elements. The CTest fixture exercises both
layouts and checks that a 25,600-column input still takes the DiT
fallback. It also checks the two capacities, a short scale read and
retry, invalid declared size, retained output and public handles,
and deferred submissions.

## Confirmatory design after the initial full-image series

The first 12 full generations favored B in all three blocks on wall
and text. Wall improved only 0.35% against 0.95% baseline spread. This
does not clear the original gate. Before collecting more data, allow
one independent confirmation using the larger blocks of the short
text repeat. Use three separate four-run orders per block (36 new
requests), with no retries for a small or negative gain. Keep both
series and all original gates. For promotion require both the new
series and all 48 requests pooled by corresponding block to pass the
every-block and larger-spread tests. Additionally require a positive
lower bound on wall savings in a two-sided 95% percentile bootstrap
of median paired savings across all 12 four-request groups. Resample
whole groups, 100,000 draws, seed 42. The first series motivated this
extra test, so report it separately even if the confirmation passes.

## Standalone results

A is stock 2c7ae89. B reuses the 73,728,000-byte destination pair for
the seven blocking projections in each text layer. Both use the same
compiled Metal library. The initial A profiles and the subsequent A/B
profiles reproduced the archived embeddings for 69, 552 and 2,064 tokens.
Each made 900 calls and read 13,714,457,600 bytes. The 552-token case
checks parity only.

| Input | Timed requests | Wall s A → B | Text stage s A → B | Text peak GiB A → B |
| --- | ---: | ---: | ---: | ---: |
| 69 tokens | 36 | 2.5395 → 2.0457 | 2.5122 → 2.0215 | 2.3723 → 2.1868 |
| 2,064 tokens with prepared vision | 12 | 6.5648 → 6.4273 | 6.5345 → 6.3955 | 2.9781 → 2.7947 |

Wall fell 19.45% and 2.09% respectively. All three blocks improved on
both inputs. The three excluded short series had worst-arm spreads of
9.31% (B), 10.81% (A) and 6.84% (A). They also had substantially longer
walls, with A block medians between 3.85 and 4.29 s. The final short
series followed the complete image series and another warmup per arm.
Treat the large short-input gain as specific to consecutive text runs.
Full requests read the DiT and VAE weights between text stages.
The 2,064-token measurement excludes preparation and image generation.

In separate performance-mode checks B matched the archived teapot
embedding both alone and in a pair with the moka pot. The second
embedding also matched. The pair used 350 MPSGraph FP32 Q4 calls per
prompt and one 13,714,457,600-byte encoder read. Both builds passed
31 CTests and 146 Python tests.

## Episode 1 · 2026-12-18 · retain fresh text buffers

| Warm 1K series | Wall s A → B | Change | Wall spread A / B | Text s A → B | Tree GiB A → B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial 12 | 23.9875 → 23.9040 | −0.35% | 0.95% / 0.54% | 3.7754 → 3.6688 | 5.1673 → 5.1682 |
| Independent 36 | 23.9681 → 23.8661 | −0.43% | 0.79% / 0.68% | 3.7939 → 3.6712 | 5.1701 → 5.1695 |
| Pooled 48 | 23.9681 → 23.8459 | −0.51% | 0.75% / 0.61% | 3.7815 → 3.6712 | 5.1693 → 5.1683 |

All six blocks favored B on wall and text stage. Pooling combines
samples at each block index before taking the medians. The text stage
improved 2.92% in the pooled data, beyond its larger spread of 1.24%.
Neither the independent nor the pooled wall change exceeded the larger
arm spread. The tree peak barely moved. The pooled DiT peak was
5.109 → 5.136 GiB.

For each group of four consecutive requests, subtract mean B wall from
mean A wall. Ten of 12 differences favored reuse. Median savings were
95 ms with a 95% bootstrap interval of 11 to 188 ms. Reproduce using
the initial groups followed by the confirmation groups in run order.

```python
import numpy as np

draws = np.random.default_rng(42).choice(group_savings_s, (100_000, 12))
print(np.percentile(np.median(draws, axis=1), [2.5, 97.5]))
```

This supports a small saving under the measured conditions. It clears
only one of the additional wall tests. Keep the existing text path.
Revisit if a workload runs many consecutive encodes without DiT, or
if a change also reduces the time spent streaming weights.

All 48 timed images and four warmups matched the published latent and
PNG. Each ran 1,208 MPSGraph FP32 Q4 DiT calls. Timed requests and
confirmation warmups hit the modulation cache and read 65,535,917,120
DiT bytes. The two initial warmups filled the cache and read
91,677,996,608 bytes. No timed request showed positive swap growth or
detected overlapping native stages. There is no timed first-fill, 4K,
end-to-end reference or performance-mode result here.

The [experiment patch](../benchmarks/patches/text-serial-2c7ae89.patch)
includes the extended CTest. Apply it to a separate checkout of 2c7ae89
to build B. Applying the archived patch reproduced the tested sources
byte for byte. The runtime and tests in the main tree remain unchanged.

[Raw profiles, controls, excluded series, samples and summary](../benchmarks/results/m5-max-36gb-text-serial-buffers-v1.json)
