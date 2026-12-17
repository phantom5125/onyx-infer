# Opt-in paired generation · #71

2026-12-17 · one launcher experiment on M5 Max 36 GiB. Prior native-stage
[trial](contract-text-pair.md) reduced a two-image median from 21.846 to
19.118 s with a 187 ms first-image delay. Check whether this survives
public CLI startup, tokenization, noise preparation, output publication and
monitoring. Keep the normal launcher and its optional text cache independent.

Implement a dedicated two-prompt, 1024² performance path. Stream each W4
layer once with FP32 scales, use separate batched text graphs and BF16
embeddings, drop the layer after both complete and run sequential dense
DiT and FP32 VAE. Preserve all model files and seed semantics. Use two
ready jobs only. No references, cross-request state or text cache.
Keep output publication independent and report partial completion.

Run Release CTest, Python tests and the real commands. Compare A (serial
native-generate twice) with B (native-pair once) on the teapot and moka pot
requests at seeds 42 and 43. Reverse job order for block two. Warm modulation
and both arms before ABBA, BAAB, ABBA. Require exact latent and PNG hashes,
700 text MPSGraph Q4 projections in one scan for B, stable DiT dispatches
and no observed native contention or positive swap. Repeat contaminated
blocks or a series with over 5% wall spread per arm. Require lower median
pair time in all blocks, gain beyond drift and median physical footprint
within 10% of serial. Report first image separately. Check a long prompt,
equal lengths, duplicates, invalid inputs and interruption. Keep 4K out of
the command pending separate validation.

## Protocol

The release build uses the native sources in this change and the same
H3 W4S64 package as [the pair study](contract-text-pair.md). The two
native binaries in that earlier study were private probes. This run uses
the new `text-pair` stage in one Release executable for all arms.
Build with CMake, run `ctest --test-dir .build --output-on-failure`
and `python -m pytest`. Use an idle M5 Max and clear inherited `ONYX_*`
overrides before each CLI launch.

Read the exact prompt strings from [teapot](../benchmarks/requests/teapot-1024.json)
and [moka pot](../benchmarks/requests/text-baseline-moka-pot.json). Set
`common` to an array of `--native-bin`, `--models`, `--modulation-cache`
and their respective paths. Use an empty modulation directory for the
first warmup. Both generation paths use that directory.

```bash
# A
python -m onyx native-generate "${common[@]}" --priority performance --measure-dit \
  --prompt "$tea" --seed 42 --output tea.png
python -m onyx native-generate "${common[@]}" --priority performance --measure-dit \
  --prompt "$moka" --seed 43 --output moka.png

# B
python -m onyx native-pair "${common[@]}" \
  --prompt "$tea" --seed 42 --output tea.png \
  --prompt "$moka" --seed 43 --output moka.png
```

Remove previous output files before starting each pair. Measure wall time
across both serial processes or one paired process using a monotonic clock.
Poll for the first PNG at 10 ms intervals. Include process exit, input
preparation, latent hashing and output publication. Serial generation uses
the existing macOS time wrapper for latent measurements. The paired
command includes latent hashes directly. Hash PNGs after stopping the
timer. Use the release process tree monitor and report the larger sampled
physical peak for the two serial processes. Compute three block medians
per arm, then their median. Define spread as maximum block median divided
by minimum minus one. Warmups and parity-only runs do not enter timing
statistics.

For additional parity checks, pair the teapot with a red version
(replace yellow with red, seed 45), then the unchanged prompt with seed
46. Finally pair eight copies of the teapot prompt separated by spaces
(seed 44) with the original prompt. Verify that the equal-length distinct
inputs have different embeddings and duplicate inputs have the same
embedding. Verify individual PNG and latent digests against serial outputs.

## Episode 1 · 2026-12-17 · opt-in path

The final launcher won all three blocks. Time to both images fell by
12.75% and sampled process tree peak rose by 1.89%. The first image
arrived later in every block. The difference between first-image medians
was 87 ms, smaller than their across-block variation. Order matters when
comparing first-image latency.

| Median | Two serial calls | One paired call |
| --- | ---: | ---: |
| First PNG, s | 11.077 | 11.164 |
| Both PNGs, s | 22.368 | 19.517 |
| Peak GiB | 4.848 | 4.940 |
| Pair wall spread | 0.568% | 0.330% |

| Block | A pair s | B pair s |
| --- | ---: | ---: |
| ABBA | 22.401 | 19.558 |
| BAAB | 22.275 | 19.493 |
| ABBA | 22.368 | 19.517 |

Each B pass reported 13,714,457,600 streamed encoder bytes and 350
MPSGraph Q4 projections per input. Each measured image retained 1,200
NAX FP32-scale and eight MPSGraph DiT projections. All 24 timed images
matched the serial and archived PNG and latent hashes. One excluded
initial serial warmup showed 66,519,040 bytes of swap growth. The long
serial parity check also grew swap by 16,580,608 bytes. All 12
included pairs had zero detected foreign stages and no swap growth.

A preliminary series before additional output path and pack range checks
measured 22.229 → 19.522 s, with the first PNG at 10.916 → 11.150 s.
Do not pool the series. The final report includes both preflight checks
and the three extra input pairs. The old binary rejected the new stage,
and SIGTERM during encoding left no child encoder or output images.
The command explicitly excludes 4K and references. Test those separately
before considering a wider interface.

[Final samples](../benchmarks/results/m5-max-36gb-paired-launch-v2.json) ·
[Preliminary samples](../benchmarks/results/m5-max-36gb-paired-launch-v1.json)
