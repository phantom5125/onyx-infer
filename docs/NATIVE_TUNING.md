# Tune native H3 generation

Use `--priority performance` or `--priority low-memory` for generation. The lower-level settings below reproduce historical profile experiments. [Execution priorities](PROFILES.md#user-priorities) The two cache options apply to different parts of the DiT stage.

| Option | Scope | Cost on the tested model |
| --- | --- | --- |
| `--modulation-cache <directory>` | Sets the on-disk cache directory for the six-step BF16 AdaLN tables | About 55.5 MiB per compatible entry |
| `--no-modulation-cache` | Recomputes the AdaLN tables for each request | Reads about 26 GB of additional projection weights on the H3 W4 pack, before sampling on the serial path or during the first step with prefetch |
| `--dit-cache-mib <MiB>` | Sets the in-memory budget for reusing packed DiT weights across the six sampling steps | Zero streams the weights |

The default `max-quality` profile prefetches text and DiT weights. Use `--no-prefetch-weights` to measure serial reads in both stages or `--no-dit-prefetch` to isolate DiT. A nonzero DiT weight-cache budget disables DiT prefetch by default. [Execution profiles](PROFILES.md)

The default cache directory is `~/Library/Caches/onyx-infer/modulation`. After writing a new entry, the launcher attempts to retain the two newest files by modification time. Manage directories specified with `--modulation-cache` yourself. Cache cleanup takes place after the output image is saved.

The modulation cache keys entries by the model file identity, PDD schedule, native build, GPU, and macOS version. Missing entries and checksum failures trigger recomputation. The launcher reports `miss` after computing and saving a table, `hit` after loading one, `write_failed` if saving fails, `unavailable` when a cache key cannot be established or the weights are unsupported, and `disabled` when caching is off. [Cold and warm cache measurements](../benchmarks/results/campaign-20261123/round5-default-modulation-cache.json)

## Pick a budget

Start with the default streaming budget. On the 36 GB M5 Max, a 10 GiB DiT weight cache increased 1024×1024 median wall time from 18.70 to 21.88 s and peak RSS from 1.80 to 6.35 GiB compared with the default prefetch path. An earlier 4096×4096 run with the same budget added about 853 MiB of swap. When tuning another workload, compare end-to-end latency, peak memory, and swap. [Prefetch comparison](../benchmarks/results/campaign-20261123/final-comparison.json) · [4K stress run](OPTIMIZATION_CAMPAIGN.md#cache-the-repeated-dit-weights)

## Check the two caches locally

Run this from the repository root after [staging the model pack](VALIDATION.md#model-preparation). The first run creates a new table, the second reuses it, and the third also enables the 10 GiB weight budget. All three use the same prompt and seed.

```bash
trial=$(mktemp -d)
prompt=$(uv run python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')

generate() {
  name=$1
  shift
  uv run onyx native-generate \
    --models artifacts/models/h3-w4 \
    --profile max-quality --width 1024 --height 1024 --seed 42 \
    --modulation-cache "$trial/modulation" --prompt "$prompt" \
    --output "$trial/$name.png" "$@" > "$trial/$name.json"
}

generate first --dit-cache-mib 0
generate warm --dit-cache-mib 0
generate resident --dit-cache-mib 10240
shasum -a 256 "$trial"/{first,warm,resident}.png
```

Compare the three PNG hashes. In each JSON record, inspect `total_seconds`, `dit_weight_cache_bytes`, and the first line of `stage_logs.dit.stdout`. That line is a JSON object with `modulation_cache` and the `weight_cache.hits` and `weight_cache.read_bytes` counters. The expected cache sequence is `miss`, `hit`, `hit`. The `resident` run should show weight hits and fewer bytes read. For timing claims, warm up first and repeat each arm in alternating orders. [Validation workflow](VALIDATION.md)

## Inspect the actual DiT path

`native-generate` reports `native_binary_sha256` and `dit_execution`, and `onyx.replay` writes the same observations to the DiT stage in `run.json` and `run.pb`. Use the norm and gate modes and the Q4 dispatch counts to compare execution paths. Graph instances count graph objects cached in the DiT session. Weight read bytes include background reads, and the prefetch-wait counter includes queue drain. Use an independently measured foreground wait and the full request latency to evaluate a cache policy. [Evaluation contract](../kernel-agent/contract-dit-execution-evidence.md)

## Low-memory sampling with caching disabled

On M5 Max 36 GiB, text-only 1024² requests with `--priority low-memory`
and `--no-modulation-cache` compute the tables before sampling. Serial
MPSGraph projections reuse a bounded pair of buffers and reread the
main-block scales on later passes. This adds 6,021,120,000 logical read
bytes over retaining scales in this mode. A failed save or unavailable
cache retains the scales. The default on-disk cache policy is unchanged.
[Timing and footprint](OPTIMIZATION_CAMPAIGN.md#serial-dit-without-a-modulation-cache)

## Reference preparation memory

On M5 Max 36 GiB, `--priority low-memory` at 1024² limits MLX
free-buffer caching in the dedicated reference worker. The
[one-image limit](OPTIMIZATION_CAMPAIGN.md#single-reference-preparation)
is 1,536 MiB and the [two-image limit](OPTIMIZATION_CAMPAIGN.md#two-reference-preparation)
is 4,096 MiB. These settings only affect the child process.
For two images the sampled tree peak fell from 12.35 to 8.14 GiB
and full wall time increased 1.39%. The measured DiT peak stayed
near 8.1 GiB. Compare the whole process tree when evaluating
changes to this stage.

## DiT modulation for reference edits

With `--priority low-memory`, a warm modulation table permits reuse of
the serial DiT projection buffers for a 1024² edit on M5 Max 36 GiB
with one 32×32 reference grid and at most 1,185 text and vision tokens.
The [measured edit](OPTIMIZATION_CAMPAIGN.md#low-memory-edits-with-one-warm-reference)
read 6,021,120,000 additional logical bytes and finished 4.61% faster.
The process-tree peak stayed near 12.16 GiB in that DiT study.
[Limiting MLX buffer retention](PROFILES.md#low-memory-reference-preparation)
in a subsequent experiment reduced the single-reference preparation
peak.

A [successful first write](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-single-reference-fills)
under the same limits also permits buffer reuse.
Rereading scales adds 6,021,120,000 logical bytes per edit.
The effect on latency depends on storage
and the OS file cache. An unavailable cache or failed save
keeps the scales for reference edits. Vision and VAE conditioning
still run on each low-memory request.

On hits and successful saves within these limits, DiT looks up
the compact table inside both normalization and residual graphs. The reported `norm_mode`
and `gate_mode` are `indexed`. The [hit comparison](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-low-memory-reference-edits)
measured 40.908 → 39.688 s per edit. The independent
[successful write comparison](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-low-memory-fills)
measured 45.472 → 44.070 s with serial buffers on both sides.

With the same device, output and reference grid at
[1,186–1,280 combined tokens](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-fills),
successful writes and [cache hits](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-hits)
reuse the serial buffers. [Hits](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-hits)
and [successful saves](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-fills)
index the compact table in both norms and residuals. Both reread
the same extra 6,021,120,000 logical scale bytes.

At [1,281–1,536 tokens](OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-long-low-memory-cache-fills)
a successful save (`miss`) also reuses the two buffers. The
measured fills read 91,680,082,496 logical weight bytes and
reduced the DiT peak by 1.19–1.29 GiB. [Cache hits](OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-long-low-memory-cache-hits)
also reuse the two buffers. The measured hits read 65,538,003,008
logical weight bytes, including 6,021,120,000 extra scale bytes.
DiT peaks fell 1.20–1.28 GiB relative to retaining scales.
Both builds in that comparison gathered modulation rows.

At these lengths, both [hits](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-hits)
and [successful saves](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-fills)
now index the compact table. Both `norm_mode` and `gate_mode`
report `indexed`. With serial buffers in both builds, indexing
reduced measured wall time by 2.97–3.02% on hits and 2.33–2.80%
on saves. DiT peaks fell 255–334 MiB on hits and 318–357 MiB
on saves. Above 1,536 tokens
both retain scales and gather modulation. These low-memory
paths use blocking MPSGraph projections and bypass conditioning
caches.

With `--no-modulation-cache` and the same low-memory settings,
one 32×32 grid reuses both projection buffers and indexes the
in-memory table through 1,536 combined tokens. The runtime computes
tables before sampling and reports `disabled` for the cache.
Both `norm_mode` and `gate_mode` report `indexed`. Rereading main
scales adds 6,021,120,000 logical bytes per edit.

We measured [buffer reuse](OPTIMIZATION_CAMPAIGN.md#serial-buffers-with-modulation-caching-disabled)
and [direct indexing](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-with-caching-disabled-in-low-memory-mode)
separately through 1,280 tokens. At 1,281–1,536 tokens,
[buffer reuse](OPTIMIZATION_CAMPAIGN.md#serial-buffers-for-long-edits-with-modulation-caching-disabled)
reduced measured DiT peaks by 1.17–1.26 GiB and wall time by
4.17–4.44%. With reuse enabled on both builds,
[direct indexing](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-long-edits-with-caching-disabled)
reduced measured wall time by 2.99–3.25% and DiT peaks by
310–332 MiB without changing logical weight reads.

With two 32×32 grids and `--no-modulation-cache`, the same
low-memory 1024² path on M5 Max 36 GiB [reuses both buffers](OPTIMIZATION_CAMPAIGN.md#serial-buffers-for-two-references-with-modulation-caching-disabled)
through 2,216 combined tokens. Buffer reuse reduced measured
DiT peaks by 1.20–1.25 GiB with gathered modulation. Each edit
read 91,680,082,496 logical weight bytes, including 6,021,120,000
additional scale bytes.

Within those limits, `norm_mode` and `gate_mode` now report
`indexed`. A [separate comparison](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-two-references-with-caching-disabled)
kept serial buffers on both builds. Direct indexing reduced wall
time by 2.54–2.98% and DiT peaks by 313–374 MiB with unchanged
logical weight reads.

[Two-reference cache hits](OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-two-reference-modulation-cache-hits)
also reuse both buffers through 2,216 tokens under the same
low-memory settings. Both builds in the buffer comparison gathered
modulation rows. Rereading scales on five later passes adds
6,021,120,000 logical bytes for a total of 65,538,003,008 per
hit. Measured DiT peaks fell 1.18–1.36 GiB and full wall time
fell 3.90–4.04%. File cache state can affect latency.

Within these limits, two-reference hits now [index the saved table](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-low-memory-cache-hits).
Both `norm_mode` and `gate_mode` report `indexed`. With serial buffers
in both builds, indexing reduced measured wall time by 2.93–3.06%
and DiT physical peaks by 346–351 MiB. Logical reads were unchanged.

Two-reference saves retain scales. Requests above the
respective token limits, other grids, three or more references
and larger outputs also retain scales.

For one 32×32 grid, up to 1,185 tokens and 1024² output, `--priority performance`
on M5 Max 36 GiB uses indexed modulation and FP32-scale NAX on a
modulation table hit with prefetch, a zero weight cache budget and
the MPSGraph linear backend. Submission depth stays at two. The
[warm single-reference edit](OPTIMIZATION_CAMPAIGN.md#fp32-scale-nax-for-one-reference)
recorded 1,200 `q4.nax.fp32-scale` calls and eight `q4.mpsgraph.f32`
calls. Both modulation modes report `indexed` even when vision and VAE
conditioning run again.

With the same settings, a [successful cache fill](OPTIMIZATION_CAMPAIGN.md#single-reference-modulation-cache-fills)
uses the same projection split at depth two. The DiT stage reports
`miss` only after it saves the modulation tables. Both `norm_mode`
and `gate_mode` stay `gathered` on that request. An unavailable
cache or a failed write keeps MPSGraph Q4.

For [1,186 through 1,280 conditioning tokens](OPTIMIZATION_CAMPAIGN.md#longer-single-reference-fills)
with one 32×32 grid and the same device, resolution and weight
settings, both successful saves and [cache hits](OPTIMIZATION_CAMPAIGN.md#longer-single-reference-hits)
enable the same NAX projections. Both use depth two with
[gathered modulation on saves](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-fills)
and [indexed modulation on hits](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits).
The extra block in flight increases peak memory and reduces latency.

At [1,281–1,536 tokens](OPTIMIZATION_CAMPAIGN.md#nax-on-long-single-reference-cache-hits)
a hit uses FP32-scale NAX for eligible projections and
[indexes the modulation table](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-single-reference-cache-hits).
The DiT stage reports `indexed` for both `norm_mode` and
`gate_mode`. The measured hits used 1,200 `q4.nax.fp32-scale`
calls and eight `q4.mpsgraph.f32` calls. Hits now
[keep two blocks in flight](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-indexed-cache-hits).
Compared with individual submissions, the sampled process-tree
peak rose 1.36–1.44 GiB and wall time fell 22.62–22.81%.
A [successful save](OPTIMIZATION_CAMPAIGN.md#nax-on-long-single-reference-cache-fills)
uses the same NAX projections with gathered modulation and
[keeps two blocks in flight](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-single-reference-cache-fills).
Compared with individual submissions, measured wall time fell
23.46–23.89% and the median sampled process-tree peak rose
1.63–1.72 GiB. One 1,536-token save reached 7.255 GiB.
The measured fills read 85,658,962,496 logical weight bytes and
reported `miss`. Each reopen reported `hit` and switched to indexed
modulation at the same depth.

When `--no-modulation-cache` is explicit under the same settings,
a single reference uses gathered modulation. The first sampling
step computes tables on demand. Through 1,185 tokens, the runtime
uses [FP32-scale NAX at depth two](OPTIMIZATION_CAMPAIGN.md#two-block-nax-with-modulation-caching-disabled).
At 1,186–1,280 tokens, the runtime keeps
[FP32-scale NAX for eligible projections](OPTIMIZATION_CAMPAIGN.md#nax-with-modulation-caching-disabled)
and [pipelines two blocks](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-lazy-nax-edits) to reduce latency at a higher
peak. At [1,281–1,536 tokens](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-lazy-nax-edits),
the runtime also keeps NAX and reports depth two. The two-block
path reduced wall time by 7.61–7.76% with an additional
1.047–1.078 GiB of sampled process-tree peak memory compared
with waiting after each block.
Above 1,536 tokens the single-reference path uses MPSGraph Q4.
Failed writes and unavailable caches keep individual MPSGraph Q4
submissions above 1,185 tokens.

For exactly two 32×32 grids and up to 2,216 combined text and vision
tokens, `--priority performance` on M5 Max 36 GiB uses indexed
modulation and FP32-scale NAX for eligible Q4 block projections.
This requires 1024² output, prefetch, a zero weight cache budget,
the MPSGraph linear backend and either a modulation cache hit or a
[successful fill](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-fills).
Vision and VAE cache hits are optional. Both `norm_mode` and
`gate_mode` report `indexed` at submission depth zero. The
[warm two-reference edit](OPTIMIZATION_CAMPAIGN.md#fp32-scale-nax-for-two-references)
and the successful fill each recorded 1,200 `q4.nax.fp32-scale`
and eight `q4.mpsgraph.f32` calls.
Larger prompts, failed saves, disabled caching and other out-of-scope
pairs retain gathered modulation and MPSGraph projections.

To try indexed reference modulation outside the managed priorities,
omit `--priority` and prefix `onyx native-generate` with
`ONYX_DIT_INDEXED_MODULATION=1`. It reads each token's modulation values from a compact table inside the normalization and residual graphs. A 16-reference, 1024×1024 output on the M5 Max measured a DiT child-process peak of 18.35 GiB with the option enabled and 20.22 GiB with the default path. Both outputs had the same PNG SHA-256. At 33,942 tokens the operator ABBA measured 79.25 ms on the default path and 45.39 ms with the option enabled. Another GPU job overlapped the candidate's complete generation, so the report excludes those end-to-end timings from speed comparisons. [Usage](QUICKSTART.md#edit-with-reference-images) · [Measurements](../benchmarks/results/m5-max-36gb-h3-ref16-adaln-v1.json)

## M5 Max batched graph and W4 projection path

The opt-in M5 Max configuration below uses the W4 `max-quality` profile with MPSGraph linears. It combines text graph batching, a bounded two-block DiT pipeline, indexed normalization, the Metal residual gate, and staged Q4 projections on the GPU neural accelerators. The staged kernel uses the original FP32 weight scales and the existing W4S64 package. Small, biased, or unaligned projections and unsupported GPUs use MPSGraph.

```bash
prompt=$(uv run python -c 'import json; print(json.load(open("benchmarks/requests/teapot-1024.json"))["request"]["prompt"])')

ONYX_TEXT_GRAPH_BATCH=1 ONYX_DIT_GRAPH_BATCH=2 ONYX_DIT_METAL_GATE=1 \
  ONYX_DIT_INDEXED_NORM=1 ONYX_DIT_Q4_NAX_FP32=1 uv run onyx native-generate \
  --models artifacts/models/h3-w4 --profile max-quality \
  --width 1024 --height 1024 --seed 42 --prompt "$prompt" \
  --measure-dit --output candidate.png
```

On the final binary, six clean warm 1024² teapot samples per arm measured 16.88 → 10.86 s end to end (1.554×) and 13.22 → 7.25 s in DiT. Median DiT peak physical footprint fell from 6.46 to 5.00 GiB. Latent and PNG hashes matched, no sample increased swap, and both arms stayed within the 5% drift gate. Two final-binary moka-pot pairs measured 17.26 → 11.29 s (1.528×), also with exact outputs. Look for `graph_batch_mode` and `q4_nax_fp32_calls` in the DiT log to verify the effective execution mode. [Final 1K report](../benchmarks/results/m5-max-36gb-dit-graph-final-1k-v2.json) · [Second prompt](../benchmarks/results/m5-max-36gb-dit-graph-final-prompt-v1.json) · [Experiment history](../benchmarks/kernel-experiments/m5-max-graph-critical-path-20261128.md)

At 4096², three clean depth-1 samples and four clean depth-2 samples on the final binary measured 172.39 → 167.35 s end to end and 153.68 → 148.91 s in DiT. Depth 2 increased median peak DiT physical footprint from 10.06 to 13.21 GiB. Every included latent and PNG matched the stock hashes, no sample increased swap, and both arms stayed within the 5% drift gate. Use depth 2 for latency and depth 1 for lower memory; both remain opt-in pending M4 validation. [4K summary and raw reports](../benchmarks/results/m5-max-36gb-dit-graph-depth-4k-v2-summary.json)

On macOS, `--measure-dit` adds the latent SHA-256, lifetime peak DiT physical footprint, and lifetime peak DiT RSS to the launcher JSON. The A/B runner also records swap deltas and build identity. Warm the modulation cache before timing. With graph batching active, per-operation profile timings measure host-side encoding. Use the stage or whole-request timings for execution comparisons. [A/B reproduction](../benchmarks/kernel-experiments/m5-max-graph-critical-path-20261128.md#reproduction)

## VAE stage timing

Set `ONYX_PROFILE=1` on a development build to include `tile_loop_seconds` in the VAE profile log. The A/B runner preserves it in `stages.vae.tile_loop_seconds`. The fields `packing`, `decoder`, `assembly` and `png` are elapsed seconds. Assembly includes final row conversion. Initialization and per-batch cleanup fall outside these intervals, so their sum can be lower than the full VAE time. Check the stage's `numeric_path` and `decode_batch` when comparing runs. Unset the variable for unprofiled measurements.

[Fixed-latent checks and measurements](../benchmarks/results/m5-max-36gb-h3-vae-strip-v1.json)

## First-step read order

For text-only 1024² generation with `--priority performance` on the supported M5 Max path, the first weight scan queues FC1 just after QKV. All six scans use one-block lookahead. The five later scans follow consumer order. The launcher reports aggregate `dit_execution.prefetch_wait_ns` for the host, which may overlap GPU execution. [Measurement and scope](OPTIMIZATION_CAMPAIGN.md#first-step-1k-weight-order)

## DiT weight read diagnostics

Set `ONYX_DIT_WEIGHT_PROFILE=1` before native generation to add a `foreground_weight_reads` JSON line in the DiT stage log. The A/B runner retains this line. The default leaves extra timers and per-tensor attribution disabled.

- `groups` uses the tensor name and a `/scale` suffix for scales. Group by the `blocks.N.` prefix to compare layers. Direct calls include foreground reads. Blocked calls count only requests whose prefetch had yet to finish when the consumer acquired the queue lock.
- `live_payload_bytes` counts the lengths of transformer weight buffers still held at the end of the stage. `peak_payload_bytes` is the largest simultaneous total observed since profiling began. Each successful Metal allocation in `WeightStore::read` is charged once, including background reads and scales. The charge lasts until the buffer is destroyed, even if it was evicted from the LRU or a GPU command still holds it. Tensor views do not add charges. Allocation and pread timers exclude the tracking hook.
- These counters exclude allocator overhead, activations, the separate PDD store and modulation cache files. Use process footprint for system memory decisions. A cold modulation pass reads additional transformer weights and can change the peak.
- `synchronous` and `prefetch` separate counts, bytes, allocation time and pread time. Reader threads overlap with each other and GPU execution. Adding these times cannot predict wall time.
- `pre_step_prefetch_wait_ns` covers the time waiting for prefetched weights before sampling. Add the six entries of `step_prefetch_wait_ns` and the final `prefetch_drain_ns` to recover `dit_execution.prefetch_wait_ns` for a complete generation.
- For each tensor, `first_step_prefetch_wait_ns` covers only checks during the first sampling step. Summing it over `groups` gives `step_prefetch_wait_ns[0]`. It excludes setup, later steps and the final drain.
- Each tensor's `prefetch_wait_ns` includes checks for already available results. Summing these counters and adding the drain gives the same total. The blocked counters cover a subset of these checks. Each tensor's `consumed_prefetch_bytes` counts successful transfers to the consumer. Unused prefetched buffers can make the total smaller than `prefetch.bytes`.

On [single-reference fills](OPTIMIZATION_CAMPAIGN.md#prefetch-wait-on-single-reference-fills), the 50 AdaLN block weights accounted for a median of 98.17% of each run’s wait with the default order. A warm modulation table skips these reads.

After the FC1 reorder, the [three profiled 1K replays](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json) measured 51.5 ms of median cumulative allocation and 8.558 s of cumulative pread. The first step still accounted for 96.7% of observed prefetch wait. The [measurement contract](../kernel-agent/contract-dit-read-diagnostics.md) describes parity and accounting checks.

In a [warm 1K teapot diagnostic](../benchmarks/results/m5-max-36gb-dit-live-payload-v1.json) on M5 Max 36 GiB the transformer read 59,514,797,120 bytes over six steps. Simultaneously held payload peaked at 1,885,547,584 bytes and the final snapshot contained 1,307,464,768 bytes. Enabling the profile preserved both the latent and PNG hashes.
