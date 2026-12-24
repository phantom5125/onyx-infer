# Serial DiT buffers on a successful single-reference fill

2026-12-24 · [#123](https://github.com/phantom5125/onyx-infer/issues/123)
· baseline 44ebaed · M5 Max 36 GiB · H3 W4S64

The [single-reference low-memory control](../benchmarks/results/m5-max-36gb-single-reference-fill-indexed-v1.json)
spent 38.767 s in DiT out of 47.821 s and reached a 7.426 GiB DiT
physical peak. A streams fresh weights and retains main projection
scales. B reuses the existing bounded weight and scale buffers for
the four main projections only after a successful modulation save.
Keep gathered modulation in both arms. Hits retain indexed modulation.

## Scope and decision

Require low-memory priority, M5 Max 36 GiB, blocking MPSGraph
linears, 1024² output, one 32×32 grid, at most 1,185 conditioning
tokens, zero weight cache budget, no prefetch and depth zero.
Preserve W4S64 format, FP32 scales, BF16 results, dense attention,
RNG, six PDD evaluations, vision and VAE cache bypass and FP32 VAE.
No new inference buffers, weight formats or user options.

Build A and B in Release mode. Require CTest and pytest before timing.
At 3,148 and 3,233 rows compare all BF16 words of real block-zero
QKV, attention output, FC1 and FC2 on deterministic inputs. Require
zero differences, verified weight and scale read counts and 96 finite
sampled FP64 dot products per shape within
`0.05 + 0.005 * abs(expected)` using BF16-rounded weights. Include
both reads and synchronous projection in isolated timings.

Check [pinned hashes](../benchmarks/results/m5-max-36gb-single-reference-fill-indexed-v1.json)
for conditioning, embedding, noise, latent and PNG. Check table
payload, file integrity and reopening. Expect 1,208 MPSGraph Q4 calls,
200 versus 1,200 main scale reads and 6,021,120,000 extra logical
bytes per fill. Check seed 43, lettering, a longer prompt, disabled
and blocked caching, two images, performance priority and 4096².

Use rotating ABBA, BAAB, ABBA with 12 repetitions per probe block
and one per full-edit block. Compare medians of three block medians.
Exclude native overlap, swap growth and activity by the local model
server (0.1 CPU seconds per run, 0.15 for the longer 4096² control). Repeat if either arm's
timing spread exceeds 5% (max/min minus one for probes, wall or DiT).
Retain all attempts. Require lower DiT lifetime peak in all blocks
with median reduction above the larger spread. Allow at most 1%
growth in median sampled process-tree peak, wall time or DiT time.
Keep A on insufficient evidence.

## Reproduction

Use separate Release builds with identical compiled Metal libraries.
From B compare streamed MPSGraph projections with and without reuse.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label serial-fill
for rows in 3148 3233; do
  for layer in attn.qkv_proj attn.out_proj mlp.fc1 mlp.fc2; do
    .build/onyx-q4-path-compare artifacts/models/h3-w4/transformer.onxpack \
      "blocks.0.$layer" "$rows" --paired-serial
  done
done
```

Use the [low-memory edit procedure](contract-dit-warm-reference.md#reproduction)
with a unique empty modulation directory per fill and a fresh child
process each time. Use the 1024² teapot prompt with seed 42 and
the gallery teapot. Confirm conditioning caches are bypassed. Run
one excluded fill per build with `ONYX_DIT_WEIGHT_PROFILE=1` and
one excluded warmup without profiling. Include launch, tensor
hashes and child exit in full wall time. Reopen the last timed
directory in each arm as a separate hit control.

### Probe warmup adjustment

The initial eight warmup calls left systematic drift in the short
attention output projection. Archive the entire preliminary set.
Before timing any full edits, warm both streaming variants equally
for 256 alternating calls in total on every shape. Use the same
three rotating timing blocks and unchanged 5% threshold. The
resident NAX comparison keeps its eight warmup calls.

## Episode 1 · 2026-12-24 · PROMOTED

In `get_modulations` the BF16 table projections run synchronously
without serial borrowing, with an autorelease pool per layer.
Only the computed tables survive that loop. A successful save with
unchanged weight identity sets `miss` before sampling starts.
`GraphSession::linear` checks for blocking MPSGraph execution with
no NAX, active batch or submitted batch. `read_serial_projection`
checks the Q4S64 layout, FP32 scales, bounds and cache state. The
borrowed inputs stay out of the tensor and scale caches. Each
blocking projection completes before the next write.

### Streamed projections

| Rows | Projection | A (ms) | B (ms) | Change |
| ---: | --- | ---: | ---: | ---: |
| 3,148 | attn.qkv_proj | 24.550 | 22.483 | −8.42% |
| 3,148 | attn.out_proj | 9.376 | 8.655 | −7.70% |
| 3,148 | mlp.fc1 | 33.449 | 30.276 | −9.48% |
| 3,148 | mlp.fc2 | 17.414 | 15.553 | −10.69% |
| 3,233 | attn.qkv_proj | 25.261 | 23.109 | −8.52% |
| 3,233 | attn.out_proj | 9.114 | 8.349 | −8.40% |
| 3,233 | mlp.fc1 | 33.490 | 30.612 | −8.59% |
| 3,233 | mlp.fc2 | 17.550 | 15.659 | −10.77% |

Across the eight accepted comparisons all 388,781,568 BF16 output
words agreed. All 768 sampled CPU checks passed (largest absolute
error 0.114665). The preliminary set had ten runs over 5% spread.
After extending warmup, the first 3,148-row attention output trial
still exceeded 5% and was repeated. The timing includes streamed
payloads and blocking execution. The existing resident NAX check
at 3,148 rows on attention output passed with 77 NAX calls.

### Complete edits

| Metric | A retained scales | B serial buffers | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 48.352 | 45.553 | −5.79% |
| DiT (s) | 39.336 | 36.492 | −7.23% |
| Sampled tree peak (GiB) | 7.331 | 6.112 | −16.63% |
| DiT physical peak (GiB) | 7.351 | 6.130 | −16.61% |

All four metrics fell in every block. DiT peak reduction exceeded
the larger 1.381% spread. Wall and DiT spreads stayed below 0.58%.
No timed edit had swap growth or detected native overlap. All 12
matched the pinned hashes and saved a valid table. Process-tree
sampling can miss a short-lived peak captured by DiT lifetime
accounting. Timing applies to this workload and file cache state.

Each profiled fill read 1,200 main weights. Main scale reads rose
from 200 to 1,200 and total logical weight bytes from 85,658,962,496
to 91,680,082,496 (+7.03%). Tracked peak payload bytes fell from
1,504,345,152 to 583,758,336. These two profiled runs are excluded
from the timing comparison. Logical reads can hit the OS file cache.

Both variants reopened the last entry with unchanged checksum and
indexed modulation. Seed 43 and 1,185-token lettering used reuse
on B. At 1,186 tokens, with two images, 4096², disabled caching or
a blocked save, B retained scales. Performance priority kept NAX
at depth two for the short single-reference fill. All controls
matched the pinned outputs. Only the seed-42 1024² fill was timed
in rotating blocks. The first 4096² control grew swap by 393,216
bytes. Its repeat passed without swap growth.

[Raw measurements, hashes and exclusions](../benchmarks/results/m5-max-36gb-serial-reference-fill-v1.json)
