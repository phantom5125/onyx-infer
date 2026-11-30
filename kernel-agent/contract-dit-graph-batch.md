# Task Contract: bounded DiT graph submission

- Task name: `dit-graph-batch-v1`
- Objective: Replace synchronous per-operation MPSGraph submission with bounded encoding at DiT block boundaries. Depth 1 waits at each block; depth 2 permits one submitted block while encoding the next. The fixed comparison build also enables the already validated Metal gate, indexed norm, and FP32-scale NAX projection path. Existing evidence in `benchmarks/results/m5-max-36gb-graph-critical-path-v1.json` records one clean 4096² depth-2 sample at 174.661 s end to end / 155.552 s DiT with a 14,208,780,856-byte DiT peak, and one depth-1 sample at 181.303 s / 162.304 s with a 10,796,173,760-byte peak. These single samples are not yet promotion evidence.
- Inputs: batch-one native H3 W4S64 generation, `max-quality`, six PDD evaluations, seed 42, the existing 1024² and 4096² teapot requests, default zero-cache weight prefetch, warmed modulation cache, and unchanged VAE settings. Activations remain BF16 and weight packing remains unchanged.
- Output: the existing latent and PNG files. Scheduling-only comparisons must match the stock latent and PNG SHA-256 byte for byte. The effective graph mode must appear in native DiT JSON.
- Correctness requirements: full native CTest and Python suites pass; graph batch unit coverage exercises deferred and immediate waits across dependent graphs; all measured 1024² and 4096² latent and PNG hashes match the pinned stock outputs. Any mismatch rejects the candidate.
- Constraints: opt-in `ONYX_DIT_GRAPH_BATCH=0|1|2`; no weight-pack, sampler, dtype, cache-budget, or VAE change; at most one prior block remains in flight; keep the existing Metal residual gate in the same command buffer; MPSGraph linears are required. Do not add intermediate-storage reuse unless repeated measurements show that depth 2 exceeds the 36 GiB target's memory safety budget. Depth 1 remains the lower-memory option. Do not change defaults without separate M4 validation.
- Validation command: `cmake --build .build && ctest --test-dir .build --output-on-failure && uv run pytest`.
- Evaluation command: after the completed warm safety pairs, run at least three uncontended, unprofiled rotating 4096² pairs with only `ONYX_DIT_GRAPH_BATCH=1|2` changed. Record every raw DiT/end-to-end time, DiT peak physical footprint and RSS, system swap delta, latent/PNG SHA-256, native binary and metallib hashes, and foreign-process check. A per-arm sample range over 5% of its median invalidates the timing batch for a promotion claim.
- Trace requirement: capture a separate Metal System Trace for each depth and align submission with actual GPU activity. Configured depth is not evidence of MPSGraph's internal command-buffer behavior. If the host lacks `xctrace`, record the blocker explicitly; the synchronous GraphSession profile may identify stage-level candidates but must not be presented as a Metal System Trace substitute.
- Promotion criteria: depth 2 must repeat a strict median latency improvement over depth 1 with exact outputs, no test regression, no swap-growth safety concern, and a measured footprint within the 36 GiB target budget. Otherwise retain depth 1 or reject depth 2. Keep both modes opt-in pending M4 Air validation. Report the remaining critical path separately from the graph-scheduling result.

# Draft

The initial 1024² issue-18 combination without NAX improved 17.08 to 13.90 s and increased DiT physical footprint by 2.22 GiB. The current integrated path has a separate six-sample-per-arm 1024² comparison and exact outputs, but the 4K depth comparison still needs repeated samples. Existing stage profiling at 4096² attributes 101.58 s to Q4 linear graphs and 69.79 s to fused QKV attention graphs in a 195.18 s stock DiT run. This motivates attention as the next large-sequence investigation, not a claim about actual GPU idle gaps.

Known risks: MPSGraph may split a root command buffer internally; deferred execution extends intermediate lifetimes; profiling changes submission timing. Mitigations are an explicit one-block bound, separate unprofiled timing and profiling runs, raw memory records, and the trace blocker disclosure above.

# Trace attempt and validation limits (2026-11-30)

Xcode became available during the campaign and its direct `xctrace` binary exposed the Metal System Trace template. A depth-1 4096² recording launched the final native binary and reached the sixth DiT step, but the host filled its remaining disk space. The latent could not be saved, and Instruments raised an `NSGenericException` while locking its package registry during cleanup. The resulting 40 KiB trace lacked template metadata and could not be exported. It was discarded as unusable. Depth 2 was not recorded because the same disk condition prevented a valid comparison.

The stage-level 4096² profile remains evidence for operator-level follow-up, but no claim is made about the union of GPU activity or CPU/GPU idle gaps. Repeating the two traces requires sufficient free disk space; ordinary stage timings are not presented as a trace substitute.

The available host is the 36 GiB M5 Max. No M4 Air is available for this campaign, so the implementation remains opt-in and the default execution path is unchanged. Metal System Trace and M4 Air remain open follow-ups for issue #18.

# E1. Initial repeated 4K depth comparison (2026-11-29)

Rejected as timing evidence because depth 1 exceeded the drift gate. Three rotating pairs on final binary `8e49254d40d81273675c205758361e048224d38c5460b04ed995d29329a5f392` produced depth-1 end-to-end samples of 188.419, 204.256 and 200.770 s, and depth-2 samples of 184.225, 189.575 and 187.897 s. Depth 2 won every pair and the medians were 200.770 versus 187.897 s, but depth-1 DiT range/median was 8.59%, above 5%; depth 2 was 2.21%. No foreign native process was observed by the original sampler.

Correctness and memory checks passed. Every sample matched latent SHA-256 `2a9b84fd0a9e20767fb30a5f17e0efa41ebb0671aea7391391025189ca1838fd` and PNG SHA-256 `c68d8fbe635ade8748f2be69477bc5d26f5493a5322d9052428e07d3e59d0c43`. Median DiT peak physical footprint was 10,700,294,496 bytes at depth 1 and 14,183,533,112 bytes at depth 2. No sample had a positive swap delta. The raw report is `benchmarks/results/m5-max-36gb-dit-graph-depth-4k-v1.json`; repeat the timing batch before promotion.

# E2. Clean 4K depth comparison (2026-11-29)

Promoted as an opt-in performance candidate. The improved sampler identified foreign native and benchmark processes throughout each request; all marked samples were excluded. Three clean depth-1 and four clean depth-2 samples remained, drawn from `m5-max-36gb-dit-graph-depth-4k-v2.json` and the three supplemental reports. Every included sample used final binary `8e49254d40d81273675c205758361e048224d38c5460b04ed995d29329a5f392` and matched the pinned latent and PNG hashes.

- Depth 1 end to end: 174.200, 172.118 and 172.389 s; median 172.389 s, range/median 1.21%.
- Depth 2 end to end: 169.361, 169.085, 165.570 and 165.621 s; median 167.353 s, range/median 2.27%.
- Depth 1 DiT: median 153.676 s, range/median 1.39%.
- Depth 2 DiT: median 148.912 s, range/median 2.48%.
- Median DiT peak physical footprint: 10,796,304,832 versus 14,189,005,404 bytes, a 3.16 GiB increase.
- Every included swap delta was zero.

Depth 2 saved 5.036 s end to end (1.030×) and passed the strict median, drift, correctness and memory gates. Keep it as the opt-in performance setting; retain depth 1 as the lower-memory setting. Both peaks fit the target's recommended working-set budget and no swap growth occurred, so intermediate-storage reuse is not justified in this campaign. The consolidated evidence is `benchmarks/results/m5-max-36gb-dit-graph-depth-4k-v2-summary.json`.

# E3. Final-binary warm 1K validation (2026-11-29)

Promoted as an opt-in integrated candidate. The first final-binary batch exceeded the 1.50× target but failed the drift gate. Its repeat used the contention sampler with launcher-tree exclusion and produced six clean samples per arm on the same `8e49254d` binary:

- Stock: 16.879 s end to end and 13.216 s DiT at the median; range/median 1.60% and 1.50%.
- Candidate: 10.863 s end to end and 7.250 s DiT at the median; range/median 0.85% and 0.29%.
- End-to-end speedup: 1.554×. Median DiT peak physical footprint fell from 6.46 to 5.00 GiB.
- No foreign processes or nonzero swap deltas occurred. Every latent and PNG matched.

The warm target is met on the final deliverable. The first, rejected-for-drift batch remains in `m5-max-36gb-dit-graph-final-1k-v1.json`; the accepted repeat is `m5-max-36gb-dit-graph-final-1k-v2.json`. Default execution remains unchanged pending cross-device validation.

The second-prompt check also passed on the final binary. Two moka-pot pairs measured 17.259 → 11.293 s end to end (1.528×) and 13.618 → 7.609 s in DiT. Latent and PNG hashes matched in both pairs, no foreign processes were observed, and swap deltas were zero. Evidence: `benchmarks/results/m5-max-36gb-dit-graph-final-prompt-v1.json`.
