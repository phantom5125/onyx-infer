# DiT execution evidence and weight-cache evaluation

- Objective. Make each native DiT result attributable to the path that actually ran. Use the current prefetch path as the weight-policy baseline.
- Baseline. The M5 Max experiment in [PR #17](https://github.com/phantom5125/onyx-infer/pull/17) measured 17.31 s end to end at 1024² for default prefetch and 17.97 s for the shared 4 GiB policy. DiT peak footprint grew from 6.44 to 8.81 GiB. The shared policy read 46.99 GB versus 59.51 GB. At 4096², the medians were 209.81 and 215.50 s, with timing spread above 5%. Latent and PNG hashes agreed between policies.
- Scope. Record the current DiT variants, graph reuse and weight policy from native execution. Preserve weight bytes, arithmetic, dispatch decisions, prefetch defaults and replay of existing records. Perform at most two measurement rounds.
- Correctness. Run the full native and Python suites, including a Q4 dispatch-count check and a RunRecord round trip. Compare the real 1024² latent and PNG hashes against a Release incumbent on the same machine.
- Measurement. Keep host-side timings and weight counters distinct. Compare the same request, build mode, resolved policy, modulation cache state and target with three ABBA blocks after warmup. Keep raw samples and reject timing batches with competing GPU work or greater than 5% drift. Record process footprint and swap separately.
- Promotion. For observability, use the existing 3% profile latency margin on a valid timing batch and require bitwise outputs. A weight-policy change must beat the shipping prefetch baseline in end-to-end latency or reduce footprint without a latency regression. Require bitwise outputs, a bounded budget and no added swap at the tested sizes. Record reduced read bytes as a diagnostic.

## Alternatives

[KVFlow](https://arxiv.org/abs/2507.07400) uses future workflow uses to retain token state and prefetch it. H3's six identical packed-weight scans offer a simpler deterministic schedule. The local evidence shows that the default pipeline already hides almost all of the projected read latency on the tested M5 Max. Preserve the small-budget candidate as measured research and require exposed foreground stalls on the target before trying another variant.

[ARC](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache) handles scans in a general-purpose cache. For a known six-pass schedule, static retention has lower policy complexity if measurements justify it. [Helium](https://arxiv.org/abs/2603.16104) uses explicit workflow dependencies to reuse LLM computation. Keep actual-path reporting at the existing native stage boundary. [vLLM's metrics](https://docs.vllm.ai/en/latest/design/metrics/) likewise distinguish cache activity from end-to-end latency.

[Diffusers group offloading](https://huggingface.co/docs/diffusers/optimization/memory#group-offloading) overlaps loading groups of diffusion layers with GPU work. Onyx already overlaps the next local packed-weight read with the current block on unified memory. Measure foreground read delay and the whole-system footprint before adding a second residency policy.

[DeepCache](https://arxiv.org/abs/2312.00858) reuses features across denoising steps. It changes the computed path and requires its own quality contract on the six-step H3 recipe. Packed-weight scheduling here requires byte-identical outputs. The two approaches therefore have independent acceptance criteria.
