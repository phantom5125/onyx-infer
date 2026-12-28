# Optimization workflow

A fixed workload and its acceptance criteria anchor every optimization. Candidates can change a kernel, plan, or runtime implementation within the case's scope. Changes to model semantics, goldens, stable protocols, and releases have their own review process. [Chinese design notes](zh-CN/LOOP.md)

## One edit, three experiments

A user making several edits to the same image pays for three kinds of work. The encoder prepares the reference, the transformer runs six sampling steps, and the VAE decodes the result. We can reuse [vision features and the VAE distribution](PROFILES.md#reference-vae-conditioning) across edits, but we still draw new samples for each seed. Once those caches are warm, the transformer dominates. In the [first comparison](OPTIMIZATION_CAMPAIGN.md#longer-single-reference-hits), it took 30.98 of 36.04 seconds.

We tested one 1024×1024 edit on a 36 GiB M5 Max with H3 W4, the gallery teapot, seed 777 and 1,280 combined text and vision tokens. All three tests used `performance`, warm vision, reference VAE and modulation caches, and FP32 decoding.

![Three paired experiments. Eligible NAX projections and indexed modulation reduce time and peak memory together. Two blocks in flight then reduce time at a higher peak.](../site/assets/edit-progress-en.svg)

| Change tested | Median full edit | Median sampled tree peak | Why try it? |
| --- | ---: | ---: | --- |
| [FP32-scale NAX](../benchmarks/results/m5-max-36gb-long-reference-hit-nax-v1.json) | 36.04 → 33.89 s | 7.40 → 5.21 GiB | Run eligible W4 projections on the M5 neural accelerators, retaining FP32 scales and MPSGraph fallback. |
| [Indexed modulation](../benchmarks/results/m5-max-36gb-long-reference-hit-indexed-v1.json) | 34.14 → 32.67 s | 5.28 → 5.00 GiB | Norms and residual gates can read the compact table directly. Expanding it into per-token tensors costs memory and bandwidth. |
| [Two blocks in flight](../benchmarks/results/m5-max-36gb-long-reference-depth-v1.json) | 32.69 → 25.27 s | 5.01 → 6.36 GiB | Queue the next block while the GPU works. Keeping more buffers live costs memory, so limit the queue to two blocks. |

**How to read the curve.** The automation alternates baseline A and candidate B in ABBA, BAAB and ABBA order. Each point is the median of three block medians. Each experiment measures its own baseline again. Compare the two ends of a solid segment. The gap across a dotted line includes run-to-run variation. The three tests share the same pinned inputs, latent and PNG. Rebuild both charts with `python3 tools/build_edit_chart.py`.

**When a faster candidate loses.** Disabling modulation caching changes how long tensors stay live. With the same 1,280-token prompt, [two blocks](../benchmarks/results/m5-max-36gb-lazy-reference-depth-v1.json) finished in 30.83 s but peaked at 10.39 GiB, above the [9.75 GiB limit](../kernel-agent/contract-lazy-reference-depth.md). With MPSGraph Q4 we kept [one block per submission](../benchmarks/results/m5-max-36gb-lazy-reference-block-v1.json). It reduced its own baseline from 37.27 to 32.97 s and peaked at 8.68 GiB. After switching projections to NAX, [two blocks](../benchmarks/results/m5-max-36gb-lazy-nax-depth-v1.json) met all three memory limits. The same edit took 27.66 s and peaked at 6.86 GiB. The runtime uses these measured limits to select a path. Optimization experiments run during development, separately from user requests.

**What to test next.** When memory is tight, inspect how long scales stay live before changing the math. When a queue stalls, [separate pre-sampling waits from waits during execution](OPTIMIZATION_CAMPAIGN.md#prefetch-wait-on-single-reference-fills). A shorter wait for one weight can move the stall to the next projection. Replay the complete edit and check both physical peaks before accepting a change.

## 1. Workflow

Freeze an OptimizationCase, build a candidate from a clean checkout, run progressively more expensive correctness checks, collect replayable measurements, and ask an independent evaluator to compare the results. Accepted candidates enter a local registry with an explicit rollback identity. Publishing is a separate decision.

Typical changes include layout, fusion, tiling, residency, and kernel selection. Each candidate includes an exact patch, a comparison baseline, and the evidence needed for the next experiment.

Use the Q4 cases as examples when writing a kernel experiment contract. [Kernel experiments](../benchmarks/kernel-experiments/README.md)

## 2. Persistent records

- **OptimizationCase** pins the case ID, model semantic identity and source revision, inputs, shapes, recipe, seeds and RNG, device, baseline, tolerances, benchmark method, metric, budget, and stop criteria. Distinguish operator probes, 4 MP functional work, and 16 MP stress tests.
- **Candidate** records the case, base commit, patch or artifact SHA-256, scope, build and toolchain, and plan or kernel identities. Keep the change attributable to one main variable and pin its dependencies. Source, inputs, commands, and logs are the reproduction material.
- **Experiment** relates the case and candidate to the original RunRecords and environment. Use the normal submission path. Track cold model and plan startup, warm execution, stage times, memory, transfers, compilation, device conditions, and competing work.
- **Evaluation** records correctness at every level, complete run references, latency distributions, memory and available energy or thermal readings, quality when numerics change, comparison method, and variability. Its decision is `accepted`, `rejected`, or `inconclusive`. Excessive noise and unusable references are reasons to mark a result inconclusive.

## 3. Correctness gates

Run the least expensive checks first. A failed gate ends evaluation before expensive image runs.

| Level | Compare | Examples |
| --- | --- | --- |
| L0 Operator | CPU or reference values, edge shapes, finite values, accumulation, and layout | GEMM, attention, normalization, RoPE, and quantization |
| L1 Stage | Fixed intermediate inputs and stage outputs | Text conditioning, a DiT step, PDD heads, and VAE tiles |
| L2 Replay | Same model, noise, plan, and build | Async scheduling, arena reuse, and atomic operations |
| L3 End-to-end | Final images from fixed requests and resource budgets | Release candidates and numeric changes |

A bitwise result is scoped to its build, device, and plan. Numerical equivalence uses predefined operation- and dtype-specific tolerances. Quantization and larger numerical changes require an image set and quality review. Every candidate that could affect numerical accuracy or visual output must attach viewable baseline and candidate generation PNGs to its pull request, even when replay hashes match. The fixed-request controls and review record follow the [generated-image evidence rules](../CONTRIBUTING.md#generated-image-evidence).

For H3 candidate search, use `tools/native_validate.py --suite candidate` to run an operator screen followed by fixed-request 1024 replay. Add `--acceptance-case teapot-4096` only when the case requires 16 MP time, memory, or output evidence. Each failed gate stops the remaining checks. See [validation commands](VALIDATION.md#examples).

## 4. Measurement

- Record OS, toolchain, metallib, power and thermal state, and other workloads. Keep downloads, builds, and other GPU work outside the run.
- Predeclare warmups, measured runs, time limits, and stopping criteria. Interleave the baseline and candidate to reduce thermal drift and position bias.
- Retain every RunRecord and report medians, tails, and dispersion. Measure cold startup, warm latency, sustained load, and first-time compilation separately.
- Use wall time and stage times for fixed-size H3 images. Enforce peak memory and swap constraints. Mark noisy results inconclusive or use additional measurements allowed by the case.

For a DiT weight-policy comparison, use the current prefetch default as the baseline on the same device and pin the modulation cache state. Check the observed DiT execution in each record before comparing samples. Measure foreground wait separately from background reads, and keep both timings and working-set evidence. Require bitwise output, a bounded budget, and a reproducible end-to-end or footprint benefit for promotion. Candidate records without an explicit decision are inconclusive. [Contract and M5 Max comparison](../kernel-agent/contract-dit-execution-evidence.md)

## 5. Registration and rollback

An accepted candidate passes applicable L0–L3 gates, respects regression and memory bounds, and shows a reproducible improvement above observed noise. A refactor may have a declared performance-neutral gate. Rebuild from pinned artifacts and a clean checkout, attach complete RunRecords, and retain the previous plan or kernel identity for rollback. External and internal candidates use the same process.

## 6. Isolation

Run candidates in a separate worktree and process with bounded caches and no default network, credentials, or write access to production artifacts. Validate data artifacts and establish explicit trust for third-party native code. The controller operates within a fixed experiment budget and lacks authority to alter gates, release secrets, or stable contracts. Replay cases include actual private inputs only after explicit export.

## 7. Initial H3 queue

1. Derive W4 packages from a pinned BF16 source. Record calibration identity, independent acceptance data, exceptions, and actual packed size.
2. Compare fixed-noise tensors and final images to establish a numerical and image-quality baseline.
3. Prove stage residency, conditioning reuse, and memory feasibility on the 36 GB machine.
4. Measure text, individual DiT steps, all six steps, VAE, and image encoding separately.
5. Compare MPP and MSL Q4 operators across shapes and group sizes. Benchmark any format conversion separately.
6. Validate tiled attention and bounded temporary memory at high resolution.
7. Explore dequantization, QKV, RoPE, normalization, and PDD fusion inside the declared numeric contract.
8. Validate tiled FP32 VAE output and overlap behavior.
9. Evaluate W3 or mixed formats as separate model identities if the W4 path misses a quality or memory requirement.
