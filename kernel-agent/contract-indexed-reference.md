# Indexed AdaLN for a warm single-reference edit

2026-12-21 · [#100](https://github.com/phantom5125/onyx-infer/issues/100)
· baseline b2b7fa4 · M5 Max 36 GiB · H3 W4S64

The [prior teapot edit](contract-reference-vae-batches.md) spent
31.832 s in DiT out of 40.774 s. At 3,148 rows, six expanded BF16
modulation outputs occupy 203,083,776 logical bytes per main block.
Test the existing indexed MPSGraph norms and residuals on this
workload. Keep the BF16 [18, 5376] modulation table and [rows, 5376]
activations, int32 modality IDs, Q4 projections, FP32 scales, streaming
order, dense attention, six steps, reference sampling and FP32 VAE
fixed. No new weights or buffers. A uses gathered modulation. B selects
indexed consumers only for references already eligible for serial
projection reuse. Require a low-memory 1024² edit with one 32×32 grid,
at most 1,185 conditioning tokens and a warm modulation cache.

## Decision

Run Release CTest and pytest before timing. Use the modulation probe
at 3,148 and 3,233 rows with the teapot and lettering tag layouts.
Require zero unequal BF16 words in both norms and both residuals.
Compare three blocks of ten ABBA repetitions each, reversing the middle
block. Time through completion. Require lower median operator time
at both sizes. For each full edit verify the effective norm and gate
modes, serial execution, 1,208 MPSGraph Q4 calls and 65,538,003,008
logical weight bytes on the warm teapot. Require exact conditioning,
embedding, noise, latent and PNG hashes. Check a changed seed,
lettering, cold fill, performance priority and two references.

Use the [single-reference procedure](contract-dit-warm-reference.md#reproduction)
without weight profiling. Fill private caches, warm each arm once,
then run complete edits in ABBA, BAAB, ABBA order. Take the median of
the three block medians per arm. Exclude blocks with swap growth or
another native job. Repeat timing if either arm's block spread
(max/min minus one) exceeds 5% for an operator, DiT or wall time.
Record exclusions. Require DiT and wall time to fall in every block
with both median gains exceeding the larger corresponding spread.
Allow at most 1% growth in sampled tree and DiT lifetime physical
peaks. Retain A if correctness or speed evidence falls short.

### Timing amendment before full edits

All five short 3,148-row batches exceeded the 5% spread limit despite
zero BF16 differences. Exclude those timings. Increase repetitions per
block from 10 to 100 for both reference lengths only. Keep the same
warmup, rotation, statistics and acceptance thresholds.

## Reproduction

Use separate Release executables from b2b7fa4 and this change, each
with its own copy of the same compiled Metal library. Keep the MLX
environment, model and OS file caches fixed. From the candidate build
run the following while the GPU is idle.

```bash
.venv/bin/python -m pytest
ctest --test-dir .build --output-on-failure
.build/onyx-dit-modulation-probe 3148
.build/onyx-dit-modulation-probe 3233
```

The probe now uses five label tokens, 1,026 vision and delimiter
tokens, 69 or 154 prompt tokens, 1,024 reference patches and 1,024
target patches at these two sizes. Hash the int32 label, vision and
prompt tags against the captured reference text tags. The new
3,148-row CTest uses verification only. The timing loop warms each
arm 12 times, then three more times before each block. Each sample
includes the two norms, both gated residuals and any separate gather.
The raw probe arrays use the arm order in `probe_orders` repeated
`repetitions_per_block` times within each block.

Use the [release measurement loop](../benchmarks/run_release_benchmarks.py)
with the reference, isolated modulation cache and output arguments
below. Run each arm in a new child process. Hash the individual
safetensors payloads before child exit as in the prior procedure.
The measured wall time includes those checks. Use the same
`--reference-vae-cache` directory to verify bypass on low-memory
edits. Keep the performance control caches separate from user data.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory \
  --models artifacts/models/h3-w4 --native-bin "$binary" \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference-vae-cache "$posterior" --modulation-cache "$cache" \
  --measure-dit --output "$png"
```

Use the same command with seed 43, then the stored lettering prompt
and seed 777 for correctness. For the multi-image control append
`--reference site/assets/gallery/moka-pot-w4.jpg` to the seed-42
request. Use performance priority separately. Check the fallback at
4096² with the teapot-4096 request and the same single reference.
These controls do not enter the speed comparison.

## Episode 1 · 2026-12-21

| Median | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| 3,148 rows, ms | 12.2402 | 7.8924 | −35.52% |
| 3,233 rows, ms | 12.4995 | 8.1038 | −35.17% |
| DiT, s | 31.9849 | 30.7178 | −3.96% |
| Full edit, s | 40.9077 | 39.6881 | −2.98% |
| DiT physical peak, GiB | 5.972 | 5.773 | −3.33% |
| Sampled process-tree peak, GiB | 6.024 | 5.832 | −3.19% |

| Order | A wall, s | B wall, s | A DiT, s | B DiT, s |
| --- | ---: | ---: | ---: | ---: |
| ABBA | 40.9772 | 39.6881 | 32.0454 | 30.7178 |
| BAAB | 40.8513 | 39.8040 | 31.9483 | 30.8011 |
| ABBA | 40.9077 | 39.6495 | 31.9849 | 30.7038 |

Both long probes had zero unequal BF16 words and at most 1.79%
spread. All 12 timed edits matched the previous conditioning,
embedding, target noise, latent and PNG hashes. Both arms read
65,538,003,008 logical weight bytes and issued 1,208 MPSGraph Q4
calls. No timed blocks were excluded. No swap growth or overlapping
native work was detected. Maximum spread was 0.390% for wall time
and 0.317% for DiT. The six expanded outputs disappear from the
graph boundary. Internal MPSGraph traffic was not measured.

[Raw samples](../benchmarks/results/m5-max-36gb-indexed-reference-v1.json)
use `identity` to reference shared hashes in `identities`.

Promote B for the measured serial reference policy. Seed 43 and the
1,185-token lettering control matched all hashes. The first cache
fills used gathered modulation. Two references and performance
priority retained gathered modulation and matched across builds.
Performance A populated private vision and posterior caches and B
reused them. Exclude those controls from timing claims. The candidate
4096² fallback retained gathered modulation and matched conditioning,
latent and PNG from the [archived 4K check](contract-reference-preparation.md)
with the same baseline runtime. Only B was rerun at 4096².

Local checks passed 162 Python tests on each build, 31 Release
CTests on A and 32 on B. Serial policy tests cover the cold, missing
and disabled cache cases, wrong grids, two references and 1,186
conditioning tokens. Both executables used the same Metal library.
