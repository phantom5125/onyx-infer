# Reuse reference posterior parameters

2026-12-16, [#66](https://github.com/phantom5125/onyx-infer/issues/66). The H3 W4S64 M5 Max 36 GiB known-hit screen on 0419406 measured 2.201 to 0.232 s for two-image preparation with the vision cache warm. Evaluate opt-in FP32 moments after tile blending. Keep the original random draws, precision, image order, sampled latents and normalization. Use the bounded private store from #65. No pack or native kernel changes.

Require pytest and Release CTest. Compare disabled and warm hits in ABBA, BAAB, ABBA order on seeds 42–44 with moka-pot-w4.jpg and teapot-1024.jpg, reversing image order in the third block. Exclude overlap and growing swap. Require matching tokens, dtypes, shapes and bytes of all nine tensors. Check duplicate images, mixed entries, invalidation, a rectangular input and an actual full edit. Promote as opt-in only for repeatable preparation gains beyond variation, at most 5% wall spread, no correctness loss or memory regression. A single full-edit pair only checks parity.

## 2026-12-16 result

Promote for explicit local reuse. The three control block medians were 2.266, 2.201 and 2.198 s. The hit path measured 0.244, 0.240 and 0.237 s. Preparation time fell 89.1% with 3.09% and 3.30% wall spread. No overlapping native job or swap growth was detected in the 12 samples. A single first write with the vision cache warm took 2.285 s. Sampled tree peaks were 10.89 and 0.37 GiB. Hits are short and the physical peak can be undersampled.

All nine tensors and the token file matched the original encoder on all three seeds. A separate 384×256 input between duplicate moka images produced identical outputs on a mixed hit/miss/hit pass and an all-hit pass. A full two-image edit matched the archived PNG and latent. DiT modulation was cold for the control and warm for the hit, so the full runs establish parity only. [Measurements](../benchmarks/results/m5-max-36gb-reference-moments-v1.json)
