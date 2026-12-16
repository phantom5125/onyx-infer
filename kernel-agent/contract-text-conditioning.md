# Exact text conditioning reuse

2026-12-16, [#65](https://github.com/phantom5125/onyx-infer/issues/65), baseline 0419406. The M5 Max 36 GiB known-hit screen measured 11.240 to 8.430 s for 1K H3 W4S64. Evaluate an opt-in local cache of the native BF16 [tokens, 5120] tensor for text-only requests. Preserve model layout, original tokenization, per-seed noise, DiT and VAE. Skip reference edits. Require validated keys, private bounded storage, safe fallback on damage or I/O failure, observable status and no fake text execution.

Use Release CTest and pytest. Compare disabled and warmed runs including lookup, copy, hash checks and output with the release teapot, performance priority, warm modulation, dense attention and FP32 VAE. Run ABBA, BAAB, ABBA for seeds 42, 43, 44. Record cold entry creation separately. Exclude overlap and positive swap. Require exact latent and PNG per seed and published seed-42 digests, identical Q4 dispatch, wall wins in all blocks outside observed variation and at most 5% block spread. Check changed prompts and a longer input. Keep disabled by default pending wider device and 4K validation.

## 2026-12-16 result

Keep the feature opt-in. With the actual cache, the three control block medians were 11.230, 11.260 and 11.346 s. Verified hits took 8.622, 8.927 and 8.693 s. The median reduction was 22.79%, with respective wall spreads of 1.03% and 3.51%. A single empty-cache write took 11.242 s. Median tree peak was 4.775 versus 4.816 GiB. The 12 timed samples had no detected overlap or swap growth. Latent and PNG digests matched for all three seeds including the seed-42 release. Q4 dispatch stayed at 1,200 NAX and eight MPSGraph calls. [Measurements](../benchmarks/results/m5-max-36gb-text-cache-v1.json)
