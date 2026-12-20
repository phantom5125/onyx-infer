# Reference encoder tile batches

2026-12-20 · [#98](https://github.com/phantom5125/onyx-infer/issues/98)
· baseline 93dcf91 · M5 Max 36 GiB · H3 W4S64

The [preparation study](contract-reference-preparation.md) traded
0.56 s of full-edit wall time for a 50.43% lower process-tree peak.
Check whether grouping the same 25 reference tiles into seven batches
can recover wall time under the 1,536 MiB MLX free-buffer cache limit.
Measure the current encoder before changing it.

## Contract

A starts a new batch series on every tile row. B packs across rows
in row-major order with a maximum of four tiles per batch. Restore
rows before applying the existing vertical and horizontal overlap
blend. Preserve tile positions, weights, precision, ordering, seed
and noise draws. Use temporary Python packages and keep the native
executable fixed. Leave performance priority and existing cache
identities untouched. Run Release CTest and pytest before timing.

Measure the standalone encoder, uncached preparation and complete
low-memory 1024² teapot edits with one gallery teapot JPEG, seed 42,
warm modulation and FP32 VAE. Compare cold worker processes with one
excluded warmup per arm. Use ABBA, BAAB, ABBA. Compare the median of
the three block medians per arm. Exclude blocks with swap growth or
another native job. Repeat on primary time spread over 5% (max/min
minus one). Require bit-identical FP32 moments and sampled patches,
the same tokens and all nine conditioning tensors, embedding, target
noise, latent and PNG. Include changed seeds, rectangular images and
partial batches. Stop on a numerical difference.

Require a lower isolated and full wall median beyond the larger arm
spread in each comparison, consistent direction across all full
blocks and no material physical peak regression (at most 1% on the
full tree). If the full-path evidence is inconclusive, retain A.

## Episode 1 · 2026-12-20 · rejected at parity

B produced six batches of four and a tail of one. Both builds passed
162 Python tests and 31 Release CTests. The first real-weight teapot
check changed the raw tile digest, blended FP32 moments and both
seed-42 and seed-43 sampled latent digests. Reject B immediately.
Its single instrumented call cannot establish a speedup. Do not
generate user-facing outputs from a numerically changed path.

## Episode 2 amendment · preserve the original batches

C changes only the visitation order of the existing batches. Work
through the first four columns of each row before processing the
one-tile tail of each row. This preserves tile membership, shape
and position inside the batch. Each output is placed in the original
row before the unchanged blend. The question is whether clustering
equal allocation sizes reduces MLX cache churn under the same bound.
Keep all previous parity and timing gates. In the two-arm harness
the second slot now denotes C. Validate against unmodified A.

## Episode 2 · 2026-12-20 · rejected for runtime use

The full-batches-first order preserved every output tested. A and
C produced identical raw FP32 tile grids, blended moments and sampled
latents with seeds 42 and 43 on the teapot, Moka pot, 1248×1024 and
1024×1248 fixtures. The landscape case used three-tile tails.
Additional conditioning checks for seed 43 and a changed image
matched. Both arms made ten calls on the teapot.

| Median | A | C | Change |
| --- | ---: | ---: | ---: |
| Encoder, seconds | 1.5149 | 1.4148 | −6.61% |
| Standalone preparation, seconds | 2.0837 | 1.9862 | −4.68% |
| Preparation lifetime physical peak, GiB | 5.744 | 5.831 | +1.51% |
| Full edit, seconds | 40.7739 | 40.6202 | −0.377% |
| Full edit sampled tree peak, GiB | 6.022 | 6.025 | +0.042% |

| Block | A wall seconds | C wall seconds |
| --- | ---: | ---: |
| ACCA | 40.7396 | 40.5638 |
| CAAC | 40.8134 | 40.7405 |
| ACCA | 40.7739 | 40.6202 |

C improved wall time in all three blocks but the 0.377% change
did not clear the larger observed wall spread (A 0.181%, C 0.436%).
The timed full edits matched all conditioning, embedding, noise,
latent and PNG digests in the [previous study](contract-dit-warm-reference.md).
DiT took 31.832 and 31.825 s. All timed blocks were retained, with
no positive swap growth or detected native overlap. Keep the
original row-local order. The two rejected candidates stop this
campaign. Neither patch is loaded by the runtime.

## Reproduction

Start from 93dcf91. Keep an unmodified checkout A and use separate
copies for the [cross-row patch](../benchmarks/patches/vae-cross-row-93dcf91.patch)
and the [full-batches-first patch](../benchmarks/patches/vae-full-first-93dcf91.patch).
Apply one patch per copy with `git apply`. Use the same Release
executable and the same MLX 0.32.4 environment. Set `PYTHONPATH`
to the chosen copy's `src` directory. Run Release CTest and pytest
in a Git checkout to preserve source identity. An initial test of
a package copy outside Git failed seven repository-dependent tests.
Each checkout run passed 162 Python tests and 31 CTests.

Use the [diagnostic](../benchmarks/kernel-experiments/vae_encoder_batches.py)
from this change, with the GPU idle. Save only the probe's stdout
to the result files. In particular, keep any idle-wait log separate.

```bash
probe=benchmarks/kernel-experiments/vae_encoder_batches.py
image=site/assets/gallery/teapot-1024.jpg
PYTHONPATH="$stock/src" .venv/bin/python "$probe" --models artifacts/models/h3-w4 \
  --image "$image" --profile > "$out/stock.json"
PYTHONPATH="$candidate/src" .venv/bin/python "$probe" --models artifacts/models/h3-w4 \
  --image "$image" --profile --compare "$out/stock.json" > "$out/candidate.json"
```

Profile mode observes the input to the encoder's inner CNN and
hashes the raw tile grid at function return. Batch order can differ.
The comparison checks raw and blended values, shapes and sampled
latents. For B expect a nonzero exit on the teapot. For C also
compare `moka-pot-w4.jpg`, `--fixture landscape` and
`--fixture portrait` in separate pairs. The two synthetic RGB
inputs use NumPy seed 115. Omit `--profile` during timing. Measure
the call to `reference_moments` through CPU materialization and
blending with resident VAE weights loaded on demand. Exclude
sampling and hash checks from that interval.

Follow the [preparation protocol](contract-reference-preparation.md#reproduction)
with the same low-memory worker on both arms for standalone and
complete edits. Include checksumming in both full edits. Time from
child launch through exit. Use macOS time -l for the worker lifetime
physical peak and the release rusage sampler for the full tree.
Keep the same private warm modulation file, six steps, dense attention
and FP32 VAE. Check 1,208 MPSGraph Q4 calls, 65,538,003,008 DiT read
bytes and reference-cache bypass.

[Raw observations](../benchmarks/results/m5-max-36gb-reference-vae-batches-v1.json)
use `identity` to refer to shared hashes in `identities`. Traced
parity and control runs are excluded from the three timing series.
