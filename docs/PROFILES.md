# Execution profiles

The profiles share the same W4 model, six-evaluation PDD recipe, and model identity. The profile registry controls execution choices. A new weight format, RNG, or sampling recipe requires a separate identity and validation. [Registry](../config/profiles/profiles.v1.json) · [Measured results](OPTIMIZATION_CAMPAIGN.md)

## User priorities

Use `onyx native-generate --priority performance` or `--priority low-memory` with the usual model, prompt and output arguments. The benchmarks/run_native.py replay driver accepts the same option.

| Priority | H3 single-image behavior |
| --- | --- |
| `performance` | Uses exact FP32-scale Q4 NAX projections, an in-place Metal gate and two-block DiT submission for text-only 1024² or 4096² generation on M5 Max with at least 36 GiB. Reference edits can reuse up to 512 MiB of local vision features with this priority. The reference submission and projection rules are below. |
| `low-memory` | Uses the memory-min plan, with streamed VAE weights, serial weight reads and individual graph submissions. In 0.6.0, the encoder [releases scales after each layer](OPTIMIZATION_CAMPAIGN.md#low-memory-text-scale-lifetime). On M5 Max with 36 GiB, text-only 1024² generation [reuses a bounded pair of DiT weight and scale buffers](OPTIMIZATION_CAMPAIGN.md#serial-dit-read-buffers) on the serial MPSGraph path after loading or successfully saving modulation tables, or when [caching is explicitly disabled](OPTIMIZATION_CAMPAIGN.md#serial-dit-without-a-modulation-cache). On that device, 1024² edits with one 32×32 reference grid reuse the projection buffers and index the compact modulation table through 1,536 combined text and vision tokens on [cache hits](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-hits), [successful saves](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-low-memory-cache-fills) and [edits with `--no-modulation-cache`](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-long-edits-with-caching-disabled). With two 32×32 grids at 1024² on M5 Max 36 GiB, edits through 2,216 combined tokens reuse the buffers on [modulation cache hits](OPTIMIZATION_CAMPAIGN.md#serial-projection-buffers-on-two-reference-modulation-cache-hits) and [with caching disabled](OPTIMIZATION_CAMPAIGN.md#serial-buffers-for-two-references-with-modulation-caching-disabled). Both [hits](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-low-memory-cache-hits) and [edits with caching disabled](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-for-two-references-with-caching-disabled) index the compact table in both norms and gated residuals. Successful saves retain scales. An unavailable cache or failed write keeps the original scale retention policy. |
| `batch` | Requires a backend that schedules multiple requests together. H3 native-generate accepts one image per request and rejects this priority up front. |
| `ttft` | Targets time to first output token. H3 returns an image and rejects this priority up front. |

On M5 Max with at least 36 GiB, performance priority uses two-block submission for a 1024² edit with one 32×32 reference grid and up to 1,185 combined text and vision tokens. On the 36 GiB model, eligible [successful saves](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-single-reference-cache-fills), [cache hits](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-indexed-cache-hits) and edits with [explicitly disabled caching](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-lazy-nax-edits) extend it to 1,536 tokens. Two blocks in flight reduce latency at a higher memory peak.

For `performance` on M5 Max with exactly 36 GiB, the following rules apply to 1024² edits with 32×32 grids, MPSGraph linears, prefetch and zero weight cache budget. Tokens count text and vision together. A fill means the DiT stage successfully saved the modulation table. NAX uses FP32 scales and falls back to MPSGraph for unsupported projections.

| References | Conditioning tokens | Successful fill | Cache hit | Fill depth | Hit depth |
| --- | ---: | --- | --- | ---: | ---: |
| One | ≤ 1,185 | [NAX, gathered](OPTIMIZATION_CAMPAIGN.md#single-reference-modulation-cache-fills) | [NAX, indexed](OPTIMIZATION_CAMPAIGN.md#fp32-scale-nax-for-one-reference) | 2 | 2 |
| One | 1,186–1,280 | [NAX, gathered](OPTIMIZATION_CAMPAIGN.md#longer-single-reference-fills) | [NAX, indexed](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-single-reference-hits) | 2 | 2 |
| One | 1,281–1,536 | [NAX, gathered](OPTIMIZATION_CAMPAIGN.md#nax-on-long-single-reference-cache-fills) | [NAX, indexed](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-long-single-reference-cache-hits) | 2 | 2 |
| Two | ≤ 2,216 | [NAX, indexed](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-fills) | [NAX, indexed](OPTIMIZATION_CAMPAIGN.md#fp32-scale-nax-for-two-references) | 0 | 0 |

Above 1,536 tokens, single-reference fills and hits use individual MPSGraph Q4 submissions with gathered modulation.

With `--no-modulation-cache`, reference edits use gathered modulation. Under the same conditions, one grid uses [NAX at depth two through 1,185 tokens](OPTIMIZATION_CAMPAIGN.md#two-block-nax-with-modulation-caching-disabled) and [the same path at 1,186–1,280 tokens](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-lazy-nax-edits). The [1,281–1,536 token comparison](OPTIMIZATION_CAMPAIGN.md#two-blocks-in-flight-on-long-lazy-nax-edits) also supports depth two with NAX. Other reference edits with caching disabled keep MPSGraph Q4. Unavailable caches and failed writes keep depth two through 1,185 tokens for one grid. All other reference requests outside these rules use depth zero (individual submissions).

The native DiT RunRecord includes the requested priority, effective dispatch counts, gate mode and submission depth. Omitting the priority retains the max-quality default. Historical replay commands can still select the profile IDs below.

## Paired generation

The command [`onyx native-pair`](QUICKSTART.md#generate-two-images-together)
accepts two ready text-only jobs at 1024². It uses one H3 W4S64 model
directory and the performance settings. It neither waits for another
request nor enables the reserved `batch` priority on `native-generate`.

Each prompt uses its first 4,096 token IDs, independent BF16 state and
batched MPSGraph submissions. The encoder prefetches one layer ahead
and drops the current layer's weights and FP32 scales after both jobs
finish that layer. The top-level `text_pair` record reports that work once.
Its two Q4 counts and token counts follow input order. Weight bytes exclude
token embedding rows and headers. The two jobs then run sequential DiT
and VAE stages with separate seeded noise. `jobs[].published_seconds`
is elapsed time from the start of the pair driver to publication of each
PNG. Outputs are replaced individually. A failed job leaves later jobs
skipped. Validation errors before encoding can skip both jobs.

Embeddings stay in a private temporary directory for this invocation.
The pair command keeps text caching disabled. It accepts `--native-bin`
and `--modulation-cache` and uses the single-image modulation cache policy.
[Measurements](OPTIMIZATION_CAMPAIGN.md#paired-generation-from-the-cli)

## Text conditioning

Onyx 0.6.0 accepts `--text-cache DIR` in native generation and `benchmarks/run_native.py`. Both priorities use MPSGraph for text. Reuse is opt-in and limited to text-only MPSGraph encoding. Keys include effective token IDs, tokenizer digest, local text pack identity (device, inode, size and modification and change timestamps), native binary digest, host, system, profile and execution settings. Seed, dimensions and replay output paths do not enter the key. Only use the cache on a trusted local filesystem. Completed entries under `DIR/onyx-conditioning-v1` share a 256 MiB budget. Writes are atomic and evict older files first.

The launcher reports `text_cache` as `disabled`, `bypassed`, `miss`, `hit` or `write_failed`. A missing or invalid entry runs the encoder. A failed cache write leaves the current embedding usable. Hits report a `text_cache` timing in place of the `text` stage. Replay records a count named `text_cache_<status>` when the option is supplied. Complete wall time includes key generation and storage.

## Reference VAE conditioning

In 0.6.0, `--reference-vae-cache DIR` opts into reuse during `--priority performance` reference edits. The key covers image content, the local VAE weight file identity, config, preprocessing, encoder and tiling code, dimensions and MLX execution environment. Each image contributes one FP32 array with 48 channels. On a hit the encoder skips the convolution and tiling work. Sampling, FP16 rounding, normalization and the separate perturbation draw run in input order. Duplicates each consume their own random draws.

The native launcher reports `reference_vae_cache` in reference order with `hit`, `miss`, `write_failed` or `bypassed`. An empty list means no references or no option. Replay counts each status. Profiles without performance priority bypass reuse. If both conditioning flags use the same directory, their completed entries share the 256 MiB budget. The automatic 512 MiB vision cache is independent.

### Low-memory reference preparation

For 1024² output on M5 Max 36 GiB, `--priority low-memory`
limits how much memory MLX can keep in free buffers during
reference preparation. The limit depends on the image count.

| References | MLX free-buffer limit | Sampled full-edit peak | Full wall change |
| --- | ---: | ---: | ---: |
| [One](OPTIMIZATION_CAMPAIGN.md#single-reference-preparation) | 1,536 MiB | 12.16 → 6.03 GiB | +0.56 s |
| [Two](OPTIMIZATION_CAMPAIGN.md#two-reference-preparation) | 4,096 MiB | 12.35 → 8.14 GiB | +0.93 s |

Each row compares the limited worker with its own baseline.
The one-image edit used a warm modulation cache. The two-image
edit disabled it. Both sides of that comparison retained DiT scales.
The allocator can reclaim excess cached bytes
on later allocations. Active tensors and total memory can exceed
the limit. Only the preparation child changes its allocator
settings. Other counts, resolutions, priorities and devices keep
their existing settings.

## DiT numerical paths

`--dit-attention dense` uses the default MPSGraph attention. `--dit-attention block-sparse` skips selected image K/V tiles in later denoising steps while preserving the text prefix and a grid of global tiles. It applies to text-only 4096×4096 H3 W4 with `--priority performance` on M5 Max with at least 36 GiB. Other configurations use dense attention, including 1K generation and reference edits. Replay records the observed DiT `numeric_path`. Match the request, attention option and build to reproduce a render. [Quality and timing measurements](OPTIMIZATION_CAMPAIGN.md#block-sparse-dit-attention)

## VAE numerical paths

`--vae-precision fp32` uses the default decoder. The experimental `--vae-precision bf16-ffn` casts the operands of the FFN input matmul to BF16 and casts its result to FP32 before bias and gated activation in the same graph. Both modes read the same model package. The launcher checks the VAE native stage's numerical identity, and replay records it in the VAE stage's `numeric_path`. Use the same precision option, tile batch, build and request for a byte-for-byte replay. [Quality and timing measurements](OPTIMIZATION_CAMPAIGN.md#mixed-precision-vae-ffn)

## Legacy profile settings

| Profile | Text and DiT weights | VAE weights | VAE tiles | DiT weight cache | Weight prefetch | Q4 linear path |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `max-quality` | Stream | Resident | `tile16` | None | Next block | MPSGraph |
| `memory-min` | Stream | Stream | `tile16` | None | Off | MPSGraph |
| `m5-fast` | Stream | Resident | `tile16` | None | Next block | M5 neural accelerators |
| `speed-focus` | Stream | Resident | `tile16` | LRU, 24 GiB | Off | BF16 SIMD |

- The 21.86 GB text and 37.47 GB DiT packages stream on the 36 GB reference machine. The native stage rejects a resident request for either component.
- VAE decoding uses batches of up to 25 tiles by default with `tile16` geometry. Batches with multiple tiles use fused attention, gated activation, and residual graphs. Two rolling FP32 strips retain the rows needed for overlap blending. The streaming mode loads weights per batch and the resident mode reuses weights across batches. Batch size can affect rounding in the output. Use `ONYX_VAE_BATCH=1` to decode tiles individually. [VAE batching measurements](../benchmarks/results/campaign-20261123/round2-vae-tile-batching.json)
- The default MPSGraph Q4 path uses FP32 dequantization. `speed-focus` tests the BF16 SIMD kernel with the DiT weight cache. The vendored Steel FP16 port is available to probes.
- `m5-fast` uses the MLX affine Q4 kernel on M5 neural accelerators through Metal Performance Primitives. The engine falls back to MPSGraph on GPUs without neural accelerators. The kernel uses BF16 scales and biases, which adds resident memory and can change the generated image. [Latency, memory, and output comparison](../benchmarks/results/campaign-20261123/round4-nax-q4-kernel.json)
- The LRU reuses original packed weights across six DiT steps. A 24 GiB limit covers about 64% of the DiT package. The cache test checks equivalent bytes across streaming, LRU, and resident access. Its lifetime relies on synchronous MPSGraph completion.
- The `weight_prefetch` knob overlaps reads for the next text encoder layer or DiT block with GPU computation. It holds an extra set of weights in memory. `memory-min` defaults to serial reads for a smaller memory footprint. [Prefetch measurements](../benchmarks/results/campaign-20261123/round1-prefetch-pipeline.json)

## Validation gates

| Gate | Scope |
| --- | --- |
| `output_replay_identical` | Repeated runs of the same profile and request have the same SHA-256 |
| `profile_echo_must_match` | Native stages declare the expected profile and weights |
| `peak_process_bytes_max` | Process-tree physical footprint, with RSS fallback. Limits are 28.08 GiB for `max-quality`, `m5-fast`, and `speed-focus`, and a provisional 2 GiB for `memory-min`. |
| `min_samples` | Three measured runs per group |
| `bitwise_equal_to` | `memory-min` matches `max-quality` byte for byte |
| `numeric_equal_to` | `m5-fast` and `speed-focus` declare their tolerance to the `max-quality` output |
| `interleaved` | Profiles rotate through the measurement order |

The matrix runner uses the [replay memory sampler](VALIDATION.md#replay-peak-memory).
Check per-run `peak_footprint_bytes` before comparing `peak_process_bytes`
across revisions. A zero footprint selects `peak_rss_bytes`. Compare RSS
on both sides or rerun the matrix when older rows used this fallback.

The `speed-focus` speed gate uses a 3% median margin against comparable groups. A result within the margin is accepted. A slower result beyond both the margin and observed dispersion is rejected. Missing comparisons or excessive dispersion are inconclusive. Report inconclusive results explicitly.

Matrices bind to the registry SHA-256, the native binary hash, and the source revision. The checker rejects a mismatched registry. A historical VAE matrix remains available for comparison of the original experiment. Run warmups per resolution and rotate profile order during measured runs. The initial fixed order biased the 4096×4096 resident comparison by 12.2%.

## Running the checks

`onyx native-generate --profile <id>` resolves the registry, sends stage options, checks the returned settings, and records the resolved knobs and registry SHA-256. Each native stage requires explicit `--profile` and `--weights` arguments.

Weight prefetch follows the profile's `weight_prefetch` setting. Use `--prefetch-weights` or `--no-prefetch-weights` to override both text and DiT. Use `--dit-prefetch` or `--no-dit-prefetch` to override DiT alone. These stage-specific flags take precedence for DiT. Explicitly enabling DiT prefetch requires a zero DiT weight-cache budget. The launcher verifies each stage's `prefetch_weights` setting.

```bash
uv run python benchmarks/run_profiles.py --sizes 1024x1024 --runs 3 --output artifacts/benchmarks/profile-stage-matrix.json
uv run python tools/check_profile_gates.py artifacts/benchmarks/profile-stage-matrix.json
uv run python tools/native_validate.py --suite profiles
```

The runner above measures the VAE stage. The hosted profile suite checks registry and evidence with the Python standard library.

## Historical results and next questions

The November 18 VAE matrix used the same FP32 source weights, one warmup per resolution, and three rotated samples per configuration.

| Resolution | `max-quality` | `memory-min` | `speed-focus` |
| --- | --- | --- | --- |
| 1024×1024 | 6.30 s, 1.58 GiB | 10.25 s, 1.57 GiB | 5.55 s, 1.58 GiB |
| 4096×4096 | 85.23 s, 1.87 GiB | 155.28 s, 1.78 GiB | 97.40 s, 1.87 GiB |

All three VAE outputs matched per resolution. The two resident groups had the same VAE settings. At 4096×4096 their within-group dispersion was 39–41%, and the 14.3% median gap was inconclusive. The streaming group dispersion was about 0.3%. [Historical matrix](../benchmarks/results/profile-stage-matrix-v1.json)

Larger VAE tiles, conditioning reuse, and DiT cache tuning need independent evidence. Measure DiT-specific knobs end to end using the full W4 package. The 0.3.0 release comparison used one matched 1024×1024 request per profile and favored the default MPSGraph profile. [Optimization campaign](OPTIMIZATION_CAMPAIGN.md)
