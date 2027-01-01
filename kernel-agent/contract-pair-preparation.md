# Low-memory preparation for two references

2027-01-01 UTC · [#190](https://github.com/phantom5125/onyx-infer/issues/190)
· cc7194a · Apple M5 Max 36 GiB · H3 W4S64

The [two-reference control in #188](../benchmarks/results/m5-max-36gb-long-off-index-v1.json)
took 67.625 s with a sampled process-tree peak of 12.350 GiB.
DiT took 56.442 s and peaked at 8.190 GiB. The
[preceding control](../benchmarks/results/m5-max-36gb-long-off-serial-v1.json)
also peaked at 12.346 GiB for the tree and 8.121 GiB for DiT.
In [#95](contract-reference-preparation.md#scope-refinement-before-full-generation)
a forced 1,536 MiB MLX cache limit increased isolated two-image
preparation time from about 2.66 to 3.93 s. Measure the complete
request before deciding on a two-image policy.

## Scope and decision

Use the seed-42 [teapot request](../benchmarks/requests/teapot-1024.json)
at 1024² with the gallery teapot followed by the Moka pot. Use
low-memory priority and explicitly disable modulation caching.
Compare the standard conditioning child (A) with a process-local
MLX free-buffer cache limit (B). Only change retention in the
worker for two ordered images on M5 Max 36 GiB. Preserve other
counts, sizes, devices and priorities, reference cache bypass,
tokens, order, seeded sampling, precision, file formats, parent
allocator settings and all native stages.

First attribute the full tree peak by child in an untimed stock
edit. If preparation is the peak, trace MLX active, cached and
peak bytes plus physical footprint around both images' vision
and VAE work and serialization. Screen 1,536, 2,048, 3,072 and
4,096 MiB in fresh workers in ascending then descending order.
Select the largest limit with both clean worker lifetime peaks
at or below the prior 8.190 GiB DiT peak to preserve reuse.
Use these diagnostics only for selection. Stop on failure to
attribute the peak or if no limit qualifies.

Run Release CTest and pytest on both revisions before paired
timing. Require byte-identical native binaries and Metal libraries.
Require exact tokens, ordering and hashes of all saved conditioning
tensors, embeddings, noise, latent and PNG. Keep six dense PDD
evaluations, FP32 VAE, individual submissions, 1,208 MPSGraph
Q4 calls and 85,658,962,496 logical DiT bytes on the primary edit.
Check reversed order, changed seed, lettering, modulation saves
and hits, reference cache bypass and performance reuse, one and
three images, text-only, 4096² and other-device dispatch.

Warm each arm once and rotate ABBA, BAAB, ABBA separately for
fresh isolated workers and full edits. Compare medians of the
three block medians. Keep and repeat swap growth, overlapping
native jobs, model service CPU usage of at least 0.1 seconds
per request (0.15 at 4096²), or within-arm wall spread above 5%
(max/min minus one). Require lower isolated lifetime and sampled
full-tree physical peaks in all three blocks and median savings
above both corresponding peak spreads. Report preparation time
separately. Require at most 2% median full-wall growth as in
#95. Retain A on uncertainty.

## Reproduction

Follow the [#95 procedure](contract-reference-preparation.md#reproduction)
with separate Python package copies and identical profile registries.
Use the [#188 multi-image hashes](../benchmarks/results/m5-max-36gb-long-off-index-v1.json)
and [two-reference controls](../benchmarks/results/m5-max-36gb-two-reference-fill-indexed-v1.json).
Supply the ordered image paths, 69 prompt IDs without special
tokens, seed 42 and null vision and VAE caches in each worker's
temporary request. Set `worker=onyx.reference.conditioning` on A
and `worker=onyx.reference.low_memory_conditioning` on B. Set
`PYTHONPATH` to the respective source directory. Time a fresh
worker with macOS `time -l` and record peak memory footprint
and maximum RSS separately.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label pair-prep
/usr/bin/time -l .venv/bin/python -m "$worker" "$work"
prompt="$(.venv/bin/python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')"
.venv/bin/python -m onyx.native --priority low-memory --no-modulation-cache \
  --models artifacts/models/h3-w4 --native-bin .build/onyx-native \
  --width 1024 --height 1024 --prompt "$prompt" --seed 42 \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference site/assets/gallery/moka-pot-w4.jpg \
  --reference-vae-cache "$private_dir/posterior" --measure-dit --output "$png"
```

For full edits use the [release sampler](../benchmarks/run_release_benchmarks.py).
Include process launch, tensor hashing before cleanup and exit in wall
time. Check the supplied reference VAE directory stays absent.

## Attribution and selection

In the diagnostic full edit the sampled peak was 12.272 GiB,
including 12.199 GiB in the reference worker. The largest DiT
child sample was 8.156 GiB. At the end of the second VAE encode
the isolated stock worker had 1.414 GiB active and 10.295 GiB
cached in MLX. After serialization the free cache held 11.787 GiB.
The stock worker lifetime peak was 12.279 GiB. The first stock
trace saw 589,824 bytes of swap growth and was repeated.

| MLX free cache limit (MiB) | Ascending worker peak (GiB) | Descending worker peak (GiB) |
| ---: | ---: | ---: |
| 1,536 | 5.942 | 5.931 |
| 2,048 | 6.447 | 6.363 |
| 3,072 | 6.756 | 6.760 |
| 4,096 | 6.786 | 6.821 |

Select 4,096 MiB for the paired trial. The limit applies to
cached free buffers. Active allocations and physical footprint
can exceed it. Trace the stock child and each limit at the
vision and VAE boundaries of each image and around serialization.
Use untraced workers for the paired measurements.

## Episode 1 · 2027-01-01 UTC · PROMOTED

We compared the standard worker (A) with the limited worker (B)
on the seed-42 teapot prompt, gallery teapot first and Moka pot
second. Both used uncached references, disabled modulation caching,
six dense PDD evaluations, FP32 VAE and identical native binaries.
Isolated and full runs each used fresh processes, a warmup per
arm and ABBA, BAAB, ABBA. Values are medians of three block
medians. Spread is max/min minus one within each arm.

| Metric | A standard | B limited | Change | Spread A / B |
| --- | ---: | ---: | ---: | ---: |
| Isolated physical peak (GiB) | 12.276 | 6.925 | −43.59% | 0.001% / 2.025% |
| Isolated wall (s) | 2.684 | 3.412 | +27.12% | 0.559% / 1.587% |
| Full sampled tree peak (GiB) | 12.349 | 8.144 | −34.05% | 0.327% / 0.325% |
| Full wall (s) | 66.656 | 67.584 | +1.39% | 0.353% / 0.199% |
| Preparation in full edit (s) | 3.000 | 3.756 | +25.22% | 1.684% / 1.701% |
| DiT physical peak (GiB) | 8.104 | 8.130 | +0.32% | 1.717% / 0.424% |
| DiT wall (s) | 55.682 | 55.849 | +0.30% | 0.287% / 0.179% |

The full edit used 4.21 GiB less at the sampled peak and took
0.93 s longer. Both peak reductions exceeded the corresponding
spreads, with lower peaks in every block. The 1.39% wall increase
was within the 2% low-memory budget. The isolated worker was
0.73 s slower. The full edit includes launch, tensor hashing and
exit. Tree sampling can miss short peaks. These timings cover one
request on one device.

All 12 timed edits matched the pinned nine conditioning tensors,
tokens, embedding, noise, latent and PNG. Each kept individual
submissions, 1,208 MPSGraph Q4 calls and 85,658,962,496 logical
DiT weight bytes. The DiT peak now sits close to the overall peak.

The 17 supplemental edits checked reversed image order, seed 43,
the 2,216-token lettering prompt, modulation saves and reopens,
one and three images, text-only, 4096² and performance mode.
Both orders produced the expected distinct hashes. All paired
controls matched exactly across builds. The three-image case
used A as its baseline. Low-memory edits bypassed reference
caches. Both performance references missed and then hit their
private vision and VAE caches. Modulation hits preserved file
checksums, inodes, sizes and modification times. Unit tests cover
other chips, memory sizes, image counts, dimensions and priorities.

Swap growth caused repeats of the first stock diagnostic trace,
two A warmups and two attempts at block two of the full series.
These attempts stopped after B and BAAB respectively. We also
repeated the lettering control on A and single-image control on B
for swap growth. The raw data includes all exclusions. No accepted
sample had swap growth or detected native overlap.

[Measurements, stage diagnostics and hashes](../benchmarks/results/m5-max-36gb-pair-preparation-v1.json)
