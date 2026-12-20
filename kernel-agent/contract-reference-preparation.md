# Low-memory H3 reference preparation

2026-12-20 · [#95](https://github.com/phantom5125/onyx-infer/issues/95)
· baseline e970426 · M5 Max 36 GiB

The preceding [DiT study](contract-dit-warm-reference.md) observed
12.08 GiB during standalone uncached preparation and 12.16 GiB
for the whole edit. Attribute MLX active and cached memory and
physical footprint around vision, VAE and serialization. Compare
lifetime and allocator choices independently. Preserve the resident
performance path, ordered references, cache contents, sampler,
precision and every output tensor. Limit the change to the child
process launched for explicit low-memory edits.

## Gates

Run Release CTest and pytest before timing. Use the gallery
teapot-1024.jpg and 1024² seed-42 teapot prompt with H3 W4S64 on
AC power. Check all nine saved vision and reference tensor digests,
tokens and ordering. Check changed seeds, two images in both orders,
and performance cache bypass and reuse. Profile outside timing.
Use fresh subprocesses. Rotate ABBA, BAAB, ABBA after warming each
arm. Compare medians within blocks and then the median of those
three. Repeat if wall spread (max/min − 1) exceeds 5%. Reject blocks
with positive swap growth or detected overlapping native work.

Require lower isolated physical peak beyond the larger observed
peak spread, then check full edits with private warm modulation,
no reference caches, six PDD evaluations and FP32 VAE. Require a
lower process-tree peak in all blocks, a reduction above spread and
no more than 2% median wall regression. Record standalone time and
any tradeoffs. Require matching visual conditioning, embedding, noise,
latent and PNG hashes. Stop on any correctness regression. Outside
the measured scope preserve existing defaults.

## Untimed diagnostics and candidate selection

Sample the stock worker at stage boundaries with `sys.settrace`.
Compare a last-use vision weight release, an allocator flush after
vision and separate fresh processes with explicit MLX cache limits.
Use these single-run observations only for selecting a candidate.
At the end of VAE encoding the stock process held 1.375 GiB active
and 10.224 GiB cached in MLX. Releasing vision weights alone moved
memory to the free cache and left the physical peak at 12.06 GiB.
Clearing the cache once before the VAE left it at 11.91 GiB.

Choose the largest probed limit below the previous 5.974 GiB median
DiT peak to preserve reuse while reducing the overall peak. The
1,536 MiB probe peaked at 5.83 and 5.81 GiB, versus 6.34 GiB at
2,048 MiB. This is a limit on cached free bytes, not a hard cap on
active allocations. Restrict the change to M5 Max 36 GiB. Expect
higher isolated time and check the full wall gate independently.

## Scope refinement before full generation

The unconstrained limit saved physical memory but increased isolated
two-image preparation from about 2.66 to 3.93 s in three parity
checks. The ordered references, tensors and tokens matched. With
no two-image full-wall evidence, restrict dispatch to a single image
and retain the stock worker for every multi-image request. The
measured single-image worker itself is unchanged. The control data
records both the forced two-image experiment and final dispatch.

## Reproduction

Use MLX 0.32.4 and the same Release executable, H3 W4S64 package,
gallery image and [modulation table](contract-dit-warm-reference.md#reproduction)
as the preceding study. A and B use separate copies of the Python
package on `PYTHONPATH` and the same profile registry. No changes to
compiled code. The stock and candidate native executable hashes match
the candidate from #96. Run the following with each package, clearing
inherited Onyx overrides. Supply the same private, already-filled
modulation directory in both arms. The VAE cache argument exercises
bypass. Check for no reference cache files and an unchanged modulation
file after every timed edit.

```bash
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory \
  --models artifacts/models/h3-w4 --native-bin .build/onyx-native \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference-vae-cache "$private_dir/posterior" \
  --modulation-cache "$private_dir/modulation" \
  --measure-dit --output "$png"
```

Use the [release sampler](../benchmarks/run_release_benchmarks.py)
around the launcher, adding the reference arguments. As in #96, run
`onyx.native.generate` in a fresh child and hash each tensor's raw
safetensors range before temporary directory cleanup. Include that
work in both wall times. Require the same nine vision and reference
tensors, embedding, target noise, latent, PNG, 1,208 MPSGraph Q4
calls and 65,538,003,008 logical DiT bytes. Use the same teapot,
lettering and 4K requests for supplemental controls. Lettering uses
the prompt from `attention-lettering-4096.json` followed by
` Include an index number.` at 1024² with seed 777. Repeat the
seed-42 teapot with performance priority and private caches.

For isolated timing, write the launcher's `reference-request.json`
into a fresh work directory. Use the absolute model and image paths,
69 prompt IDs without special tokens, seed 42 and null vision and
posterior caches. Launch `/usr/bin/time -l .venv/bin/python -m "$worker" "$work"`
using `onyx.reference.conditioning` in A and
`onyx.reference.low_memory_conditioning` in B. Collect lifetime
physical peak and RSS separately. Polling the process tree can miss
a short allocation. The worker peak from time -l is the isolated
gate. For stage attribution only, log MLX active, peak and cached
bytes plus rusage physical footprint in the stock worker before and
after vision evaluation, VAE encoding and output serialization.
Modes named with a number set the free cache limit in MiB on entry.
The release and clear probes call `vision.release()` or
`mx.clear_cache()` immediately after evaluating the vision outputs.

## Episode 1 · 2026-12-20

Each timed series warmed A and B once before ABBA, BAAB and ABBA.
The worker's physical peak fell from 12.083 to 5.879 GiB (−51.35%).
Its wall rose from 1.589 to 2.168 s (+36.46%). During complete edits
the median sampled process-tree peak fell from 12.156 to 6.026 GiB
(−50.43%). Peak spread was 0.03% in A and 1.86% in B. The peak was
lower in all three blocks. Full wall rose from 39.228 to 39.784 s
(+1.42%, within the 2% low-memory budget). Wall spread was 0.34%
in A and 0.15% in B. The allocation tradeoff costs real time.

A and B shared a single warmed modulation table. Full edits retained
the reference cache bypass. All 12 timed edits matched #96. No
block was excluded. No timed run had positive swap growth or
detected competing native work. The single-image policy changes
only the allocator in the short-lived worker. MLX may reclaim cached
bytes on a later allocation. A high active working set or later DiT
stage can still set a higher peak.

## Resolution gate

The supplemental 4096² test showed a DiT peak above 12.9 GiB on
both arms. Its full sampled peak was 12.931 GiB in A and 12.962 GiB
with the experimental cache limit. There is no 4K savings claim.
Keep the original worker for all output sizes except 1024². The
timed B path and its worker are unchanged at 1024². Check final
dispatch for both sizes against the original outputs and guard
rectangular inputs with unit tests.

**Decision.** Promote only the bounded single-image path. The final
1024² and 4096² replays matched the baseline conditioning, latent
and PNG. Their sampled process-tree peaks were 6.022 and 12.835 GiB
respectively, one control each. The lettering pair matched at 1,185
tokens. The performance worker reused the entries written by A
for both vision and posterior parameters. Both orders of the
two-image seed-43 request matched on the original dispatch path.
All 162 pytest cases and 31 Release CTests passed locally.

[Raw observations and controls](../benchmarks/results/m5-max-36gb-reference-preparation-v1.json)
use `identity` to refer to a shared group of tensor and output hashes.
The first two-image controls forced the candidate worker. The
`additional.two_images` records use the unchanged worker selected
by the launcher. The `additional.large` comparison uses the forced
4K limit and `final_dispatch` checks the final resolution policy.
