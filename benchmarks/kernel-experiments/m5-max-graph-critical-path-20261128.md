# H3 graph execution on M5 Max

The campaign tracks complete batch-one generation on a 36 GiB M5 Max, initially pinned to `d525893`. The primary request is `teapot-1024.json` with the staged H3 W4S64 package, `max-quality`, seed 42, six PDD evaluations, default weight prefetch, and a warm modulation cache for each binary. The 1.50× speedup target corresponds to 66.7% of the baseline latency. [GitHub issue #18](https://github.com/phantom5125/onyx-infer/issues/18)

## Where the time goes

A diagnostic run with `ONYX_PROFILE=1` took 18.71 s end to end. The launcher recorded 2.28 s in text, 15.00 s in DiT and 1.42 s in VAE. The DiT process attributed 11.41 s to 1,208 W4 linear calls and 0.95 s to 300 fused QKV attention calls. The 59.51 GB of weight reads took 9.75 s across reader threads and other reads, with 0.68 ms of explicit blocking on prefetched results. Read time overlaps the DiT operations, and graph timings include graph compilation, encoding, submission and GPU completion.

At that calibration point the budget is 12.47 s, a reduction of 6.24 s. Removing all directly timed attention would save at most 0.95 s on this request. Halving only the W4 linear time would leave about 13.01 s. If all other wall time stayed fixed, the W4 linear bucket would need to drop from 11.41 s to 5.17 s. These calculations set priorities for the measured workload. Changes can alter overlap and shift the critical path.

The four block projections use `(N,K)` values `(21504,5376)`, `(5376,7168)`, `(28672,5376)` and `(5376,14336)`. With approximately 1,093 tokens, 50 blocks, six steps and two operations per multiply-add, they account for roughly 253 TFLOP of dense work per image. The input projection of the MLP produces about 60 MiB of BF16 activation per block at this size. Its successor needs half that width after SwiGLU. Keeping these operations inside a graph creates an opportunity to reduce an intermediate write and read, subject to what the graph compiler actually emits.

## Community findings and Onyx experiments

- **Batch graph encoding at block boundaries.** Apple's MPSGraph header documents that the incumbent `runWithMTLCommandQueue` call waits for each execution. Put dependent graphs on an `MPSCommandBuffer` and wait at a block boundary, retaining the existing operation boundaries and feed shapes. Test the whole block first, then a split between attention and the MLP or one extra block in flight. Metal can split the underlying command buffer. Check output hashes, footprint, and swap using the real denoiser. [Apple MPSGraph execution API](https://developer.apple.com/documentation/metalperformanceshadersgraph/mpsgraphexecutable?language=objc) · [MLX Metal command encoder](https://github.com/ml-explore/mlx/pull/3264)
- **Fuse the widest feed-forward activation.** Onyx already fuses the QKV layout, normalization, rotary embedding and SDPA. Adapt the intermediate-elimination idea from SVDQuant to the FFN input projection followed by SwiGLU. Scope the experiment to that one boundary. Validate bitwise first because graph fusion may change rounding. [Nunchaku fused operators](https://github.com/nunchux-ai/nunchaku/blob/main/nunchaku/ops/fused.py) · [FlashAttention paper](https://arxiv.org/abs/2205.14135)
- **Keep overlap bounded.** Issue #10 already compared a shared residency and prefetch budget. The 36 GiB trial saved 12.52 GB of reads per 1024² request while its end-to-end median rose from 17.31 s to 17.97 s and DiT footprint grew from 6.44 GiB to 8.81 GiB. This campaign leaves the weight budgets the same and measures whether a faster DiT exposes waits that the incumbent hid. [Onyx weight budget issue](https://github.com/phantom5125/onyx-infer/issues/10) · [Local comparison on PR #17](https://github.com/phantom5125/onyx-infer/pull/17)
- **Keep the accepted W4 numeric path as the reference.** The community H3 implementation uses W8A8 with rotated activations. It offers a same-model architectural reference for memory staging and shape-specific kernels. Apple describes native quantized TensorOps and, for the newer fused scale plane, E8M0 block scales. Onyx W4S64 has FP32 scales per 64 nibbles with a zero point of eight. Check an exact or explicitly bounded conversion before treating native quantized instructions as interchangeable. [Community H3 core](https://github.com/Anionex/h3-image-mlx/blob/eccdf321cf009e7c636253f7a3a477f076b8314c/src/h3_image_mlx/core.py) · [Apple TensorOps session](https://developer.apple.com/videos/play/wwdc2026/330/) · [MLX M5 tuning](https://github.com/ml-explore/mlx/pull/3211)

## Validation

Run full native CTest. Compare unprofiled generation samples in alternating or rotated order. Reject contended samples and measure copy-independent process peak footprint, RSS, and swap. Verify the effective paths printed by native DiT. For changes that preserve arithmetic, compare the complete latent and PNG SHA-256. Check a second text prompt and the 16 MP memory boundary before considering a default change.

## Framework trials

The first version on `d525893` submits the existing MPSGraph work one block at a time. It preserved the latent and PNG hashes. In the first repeated, uncontended 1024² comparison its median was 15.55 s against 17.86 s for per-operation submission. Incorporating the FFN input projection and SwiGLU into a single graph also preserved the hashes. Its 15.46 s median was within 0.1 s of block submission. Keep the original graph split between the projection and activation.

Splitting graph submission between attention and the MLP reduced the DiT footprint of a single-block batch from roughly 7.45 GiB to 6.98 GiB in the 1024² screen. Allowing one submitted block to overlap the recording of the next block improved latency further and held about 8.9 GiB. Encoding the existing Metal gate alongside the MPSGraph operations reduced the footprint to about 8.6 GiB in that configuration. All screened combinations produced the same latent and PNG. Timing shared a machine with other local native jobs. The raw report marks observed overlaps and has a dedicated confirmation series on `6126bf6`. [Raw measurements](../results/m5-max-36gb-graph-critical-path-v1.json)

Batching MPSGraph work in the text encoder reduced the standalone 69-token median from 1.622 to 1.184 s after warming text weights, with identical embedding bytes in all samples. The same change added approximately 0.97 s of prefetch wait in one complete request and left total encoder time near 2.2 s. Complete generation cycles exercise both the text and transformer packs and are the adoption metric for text changes.

## Integrated 1024² result

The best path combines the two-block submission pipeline and in-place Metal gate with a staged symmetric NAX kernel. The kernel uses the original FP32 scales and shares one converted weight tile among four SIMD groups. The public Metal 4.1 cooperative-register versions preserved the same values but ranged from 12.46 to 67.40 ms on QKV, compared with 8.71 ms for MPSGraph. Sharing the dequantized tile through threadgroup memory gave 6.10 ms on the same operator. [AKA contract and episode results](../../kernel-agent/contract-m5-max-q4-critical-path.md)

On the 36 GiB M5 Max, one Release build of `6126bf6` plus this patch ran three warm 1024² ABBA/BAAB/ABBA blocks. Each arm had six measured requests. The run medians were as follows.

| Metric | Stock execution | Integrated candidate |
| --- | ---: | ---: |
| Generation wall time after tokenization | 17.661 s | 10.930 s |
| Whole launcher process wall time | 17.825 s | 11.080 s |
| Native DiT | 14.013 s | 7.306 s |
| DiT peak physical footprint | 6.433 GiB | 4.809 GiB |

Generation reached 1.616× speed and whole process wall time reached 1.609×. Per-arm block median spread was at most 1.05%. Native DiT dispatched 1,200 FP32-scale NAX operations in each candidate run. All 12 latents and PNGs matched their respective SHA-256 hashes, and system swap usage was constant across the sample boundaries. Full native CTest passed 25/25. [Raw samples and hashes](../results/m5-max-36gb-graph-critical-path-v1.json)

The separate 154-token moka-pot prompt measured 18.052 → 11.257 s with a warm modulation cache. Starting with two empty modulation-cache directories for the teapot case measured 21.709 → 14.639 s. Both single pairs preserved latent and PNG hashes. The cold pair starts with an empty application cache while the OS may retain model pages.

A six-sample-per-arm confirmation on final binary `8e49254d` measured 17.547 → 11.339 s (1.547×), with exact latent and PNG hashes, no contention, and no swap growth. Both arms exceeded the 5% DiT drift gate (6.52% stock and 5.53% candidate), so these figures are descriptive and require a stable repeat before becoming final performance evidence. [Final-binary first batch](../results/m5-max-36gb-dit-graph-final-1k-v1.json)

The stable repeat passed all gates: six clean samples per arm measured 16.879 → 10.863 s (1.554×) end to end and 13.216 → 7.250 s in DiT. End-to-end range/median was 1.60% stock and 0.85% candidate; DiT range/median was 1.50% and 0.29%. Median DiT peak physical footprint fell from 6.46 to 5.00 GiB, every latent and PNG matched, no foreign process was observed, and all swap deltas were zero. [Final 1K evidence](../results/m5-max-36gb-dit-graph-final-1k-v2.json)

Two final-binary moka-pot pairs measured 17.259 → 11.293 s (1.528×) and 13.618 → 7.609 s in DiT. Both pairs matched latent and PNG hashes, had no foreign processes, and had zero swap deltas. [Second-prompt evidence](../results/m5-max-36gb-dit-graph-final-prompt-v1.json)

## 4K memory and latency

The first 4K pair matched latent and PNG hashes while other native GPU processes were active. A second pair with no overlapping native jobs measured 221.774 → 174.661 s end to end and 200.992 → 155.552 s in DiT. The DiT peak physical footprint was 12.174 → 13.233 GiB, system swap usage stayed level or declined, and the hashes matched the first pair. Treat these as single-pair figures. The 1.50× threshold for the clean stock run was 147.849 s, leaving 26.812 s to remove from the candidate.

Changing only the DiT submission depth to one block measured 181.303 s end to end and 162.304 s in DiT. Its DiT peak physical footprint was 10.055 GiB, about 3.18 GiB below the two-block sample. All three clean runs matched latent and PNG SHA-256 and both accelerated runs executed 1,200 staged NAX projections. The single-block setting gives a lower-memory 4K option. [Samples, hashes, and swap](../results/m5-max-36gb-graph-critical-path-v1.json)

The first repeated comparison on final binary `8e49254d` used three rotating pairs. Depth 1 measured 188.419, 204.256 and 200.770 s end to end; depth 2 measured 184.225, 189.575 and 187.897 s. Depth 2 won every pair, with a 187.897 versus 200.770 s median, but the depth-1 DiT range/median was 8.59%, so this batch fails the 5% drift gate and is not promotion evidence. All outputs matched. Median DiT peaks were 9.97 and 13.21 GiB, and no sample increased swap. [First repeated report](../results/m5-max-36gb-dit-graph-depth-4k-v1.json)

The repeat used whole-request foreign-process detection and excluded every marked sample. Three clean depth-1 samples measured 174.200, 172.118 and 172.389 s; four clean depth-2 samples measured 169.361, 169.085, 165.570 and 165.621 s. Their medians were 172.389 and 167.353 s, a 1.030× depth-2 improvement. DiT medians were 153.676 and 148.912 s, and drift stayed below 2.5% in both arms. Median DiT peak physical footprint rose from 10.06 to 13.21 GiB, all swap deltas were zero, and every latent and PNG matched. Depth 2 is the opt-in performance setting, depth 1 is the lower-memory setting, and no buffer-reuse episode is justified by these results. [Consolidated 4K evidence](../results/m5-max-36gb-dit-graph-depth-4k-v2-summary.json)

For full attention with 56 heads of width 128, two dense attention matmuls require roughly `4 × tokens² × 56 × 128` FLOP per block. The four Q4 projections grow linearly with tokens. Across 300 blocks, their theoretical work is approximately 253 TFLOP and attention is approximately 10 TFLOP at 1,093 tokens. At 16,453 tokens those estimates become 3.80 PFLOP and 2.33 PFLOP. This changes which areas can repay an optimization effort at 4K. The estimates count mathematical operations and GPU kernels can have different realized throughput.

In a separate stock 4K run, the synchronous GraphSession profile assigned 101.58 of the 195.18 DiT seconds to the Q4 linear graphs and 69.79 s to the fused QKV attention graphs. Explicit wait on the prefetched weight buffers totaled 0.80 ms. The attention number includes the surrounding graph operations and host submission and completion time. These measurements support prioritizing large-sequence attention alongside the Q4 projections at 4K.

On the real 16,453-token QKV and FFN-expansion shapes, the existing transposed MPSGraph path measured 93.404 and 124.307 ms, while staged NAX in the paired runs measured 93.727 and 124.649 ms. Medians come from three warmed ABBA/BAAB/ABBA blocks. Both layouts preserved every BF16 output. The differences are smaller than the observed timing spread and offer little leverage against a 26.81 s end-to-end gap. The host exposes native GraphSession timings through its current command-line tools. [Projection and stage measurements](../results/m5-max-36gb-graph-critical-path-v1.json)

## Trace and cross-device limits

A direct Xcode `xctrace` recording was attempted for depth 1 at 4096². The native run reached the sixth DiT step, but the host filled its remaining disk space, preventing latent output and causing Instruments package-lock cleanup to fail. The 40 KiB result lacked template metadata and could not be exported, so it was discarded. Depth 2 was not attempted under the same disk condition. The GraphSession profile above is a synchronous stage profile, not a replacement for tracing CPU submission and the union of actual GPU activity. A valid depth-1/depth-2 trace comparison requires freeing sufficient disk space first.

Only the 36 GiB M5 Max was available for this campaign. M4 Air validation remains open, so graph batching and the staged NAX path stay opt-in and the stock defaults remain unchanged.

## Reproduction

With the W4 model staged and both arms using the same Release binary, reproduce the warm interleave through the existing benchmark entry point.

```bash
uv run python benchmarks/ab_compare.py --label m5-graph-q4 --rounds 6 --warmup 1 --measure-dit \
  --case benchmarks/requests/teapot-1024.json \
  --arm 'stock .build/onyx-native' --arm 'candidate .build/onyx-native' \
  --env candidate=ONYX_TEXT_GRAPH_BATCH=1 \
  --env candidate=ONYX_DIT_GRAPH_BATCH=2 \
  --env candidate=ONYX_DIT_METAL_GATE=1 \
  --env candidate=ONYX_DIT_INDEXED_NORM=1 \
  --env candidate=ONYX_DIT_Q4_NAX_FP32=1
```
