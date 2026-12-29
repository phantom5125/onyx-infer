# AdaLN queue order on lazy reference edits

2026-12-28 UTC · [#160](https://github.com/phantom5125/onyx-infer/issues/160)
· 9db5f7f · Apple M5 Max 36 GiB · H3 W4S64

At 1,186 tokens the [depth-two profile](../benchmarks/results/m5-max-36gb-lazy-nax-depth-v1.json)
reported 1,263.022 ms of host prefetch wait and 1,192.931 ms during
step one. The 50 block AdaLN weights accounted for 1,192.683 ms
across all steps. The unprofiled wall median was 27.203 s.
Measure the overlap of those groups and steps directly.

## Scope and decision

A queues block i+1 before the AdaLN table for i+2. In B, queue
the table first for blocks 2–49 during the first sampling step.
Keep the initial pair, final table and subsequent steps unchanged.
Limit B to lazy NAX edits with one 32×32 grid, performance priority,
1024² output, prefetch, zero weight budget and explicit
`--no-modulation-cache`. Keep two blocks in flight, two readers,
gathered BF16 modulation, retained scales, six dense evaluations,
FP32 VAE, table arithmetic and dependencies. No new weight buffers,
cache protocol, flags, changes to packing or kernels.

Require Release CTest and pytest, exact pinned conditioning,
embeddings, noise, latent and PNG hashes, 1,200 FP32-scale NAX
and eight MPSGraph Q4 calls, and 85,658,962,496 logical bytes.
Check seed 43, 1,229 and 1,281 tokens, two references, 4096²,
low-memory, successful and failed saves, hits and text-only.

Warm the private vision and posterior caches separately. Use the
gallery teapot, seed 42 at 1,100 tokens and seed 777 for the
lettering prompts at 1,185, 1,186 and 1,280. Time fresh unprofiled
processes including startup, hashing and exit. Warm both arms and
rotate ABBA / BAAB / ABBA at each length. Compare medians of block
medians. Retain and repeat swap growth, overlapping native jobs,
local server activity of at least 0.1 CPU seconds (0.15 at 4K)
or wall or DiT spread above 5% within either arm (max/min minus
one). Require lower wall and DiT in every block and median gains
above both spreads at every length. Limit growth in median tree
and DiT physical peaks to 1% each. Keep A on uncertainty.

## Reproduction

Build both arms with identical profiling support and Metal library.
For separate diagnostic runs at 1,186 tokens set
`ONYX_DIT_WEIGHT_PROFILE=1`. Sum tensor waits for step one,
split AdaLN by block, and check totals against phase and drain
counters. These waits can overlap GPU work. Only unprofiled edits
decide promotion.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label lazy-order
```

For a separate check of the default path, compare the unmodified
9db5f7f binary against A at 1,186 tokens with profiling off.
Use the same warmups, orders, timing and exclusion rules. Treat
differences inside the observed spread as inconclusive.

Use this revision as A. Apply the [candidate patch](../benchmarks/patches/lazy-adaln-order-9db5f7f.patch)
to that revision and rebuild for B. Use the prompts in the
[raw record](../benchmarks/results/m5-max-36gb-lazy-adaln-order-v1.json).
For example, from the repository root with a local H3 W4 pack,
run the final command twice with the same temporary directory
to warm the caches before collecting the trace. Timed runs used the
release benchmark launcher with private vision and VAE directories
and additional tensor hashing in the child.

```bash
record=benchmarks/results/m5-max-36gb-lazy-adaln-order-v1.json
prompt=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompts"]["1186"])' "$record")
tmp=$(mktemp -d)
HOME="$tmp" ONYX_DIT_WEIGHT_PROFILE=1 .venv/bin/python -m onyx.native \
  --priority performance --models artifacts/models/h3-w4 \
  --native-bin .build/onyx-native --output "$tmp/edit.png" \
  --reference site/assets/gallery/teapot-1024.jpg \
  --reference-vae-cache "$tmp/posterior" --no-modulation-cache \
  --width 1024 --height 1024 --prompt "$prompt" --seed 777 --measure-dit
```

## Episode 1 · 2026-12-29 UTC · REJECTED

| Tokens | Metric | A projections first | B AdaLN first | Change | Spread A / B |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,100 | Full edit (s) | 26.579 | 26.607 | +0.105% | 0.249% / 0.548% |
| 1,100 | DiT (s) | 21.470 | 21.482 | +0.059% | 0.078% / 0.227% |
| 1,100 | Sampled tree peak (GiB) | 6.709 | 6.709 | −0.008% | 0.089% / 0.388% |
| 1,100 | DiT physical peak (GiB) | 6.665 | 6.687 | +0.318% | 0.273% / 0.354% |
| 1,100 | Prefetch wait (ms) | 1366.367 | 1363.181 | −0.233% | 4.611% / 2.612% |
| 1,185 | Full edit (s) | 27.179 | 27.149 | −0.110% | 0.181% / 0.076% |
| 1,185 | DiT (s) | 21.912 | 21.924 | +0.052% | 0.156% / 0.046% |
| 1,185 | Sampled tree peak (GiB) | 6.778 | 6.780 | +0.021% | 0.413% / 0.048% |
| 1,185 | DiT physical peak (GiB) | 6.742 | 6.729 | −0.195% | 0.812% / 0.567% |
| 1,185 | Prefetch wait (ms) | 1237.780 | 1247.016 | +0.746% | 2.594% / 4.182% |
| 1,186 | Full edit (s) | 27.169 | 27.122 | −0.172% | 0.099% / 0.169% |
| 1,186 | DiT (s) | 21.947 | 21.902 | −0.205% | 0.146% / 0.011% |
| 1,186 | Sampled tree peak (GiB) | 6.781 | 6.789 | +0.119% | 0.215% / 0.578% |
| 1,186 | DiT physical peak (GiB) | 6.727 | 6.754 | +0.394% | 0.215% / 0.342% |
| 1,186 | Prefetch wait (ms) | 1271.396 | 1230.181 | −3.242% | 3.047% / 1.244% |
| 1,280 | Full edit (s) | 27.645 | 27.602 | −0.157% | 0.343% / 0.186% |
| 1,280 | DiT (s) | 22.355 | 22.293 | −0.277% | 0.250% / 0.204% |
| 1,280 | Sampled tree peak (GiB) | 6.857 | 6.858 | +0.009% | 0.129% / 0.125% |
| 1,280 | DiT physical peak (GiB) | 6.815 | 6.805 | −0.144% | 0.207% / 0.213% |
| 1,280 | Prefetch wait (ms) | 1254.921 | 1164.103 | −7.237% | 8.106% / 0.409% |

| First step at 1,186 tokens | A (ms) | B (ms) |
| --- | ---: | ---: |
| All tensors | 1197.170 | 1171.578 |
| AdaLN weights (0–49) | 1196.877 | 1150.489 |
| AdaLN weights (2–49) | 1196.876 | 1150.489 |
| QKV, output, FC1, FC2 weights | 0.017 | 18.554 |
| QKV weights | 0.006 | 1.143 |
| FC1 weights | 0.004 | 15.694 |

In the first step, queuing AdaLN earlier cut the median wait
for the 48 moved weights by 46.4 ms. Projection waits rose
from 0.017 to 18.554 ms, including 15.694 ms at FC1 in B.
The first step saved 25.6 ms of host wait overall. These
medians are computed independently and can overlap GPU work.
The profiled transformer payload peak fell from 2,711,687,744
to 2,552,718,912 bytes in all six samples per arm. This
counter excludes activations and allocator overhead.

Only 1,186 tokens passed both timing gates. Its wall gain
of 0.172% barely exceeded the larger spread of 0.169%.
At 1,100 tokens both medians rose. At 1,185 tokens DiT rose
and the wall gain fell inside the spread. At 1,280 tokens
prefetch wait fell by 7.24% but only two of three blocks
improved wall and DiT. Both physical peaks passed the 1%
growth limit at every length. Keep the existing queue order.

All 48 timed edits, 12 separate profiles and 17 controls
matched pinned outputs. Timed edits kept depth two, gathered
modulation, 1,200 FP32-scale NAX and eight MPSGraph Q4 calls,
and 85,658,962,496 logical weight bytes. Conditioning,
embeddings, noise, latent and PNG matched across builds.

The 1,229-token and seed-43 controls used the lazy NAX path.
Both builds preserved table payloads on successful saves.
Reopens preserved file hashes, sizes, inodes and modification
times. Disabled caching created no tables. At 1,281 tokens,
on a blocked save, with two references and at 4096², dispatch
stayed at 1,208 MPSGraph Q4 calls. Low-memory kept serial
indexed modulation. Text-only kept depth two.

Swap growth required repeating seven timed blocks, three
profiled blocks, one cache warmup and one 1,281-token control.
The raw record includes partial blocks. No retained comparison
had swap growth or detected overlap. Tree sampling can miss
short peaks.

## Cost with profiling disabled

We also compared this revision directly against unmodified
9db5f7f with profiling disabled at 1,186 tokens. All 12 timed
edits matched. Swap growth required repeating one additional
block. Both timings and both peak differences fell inside
the larger arm spread. There is no clear default-path change.

| Metric | 9db5f7f | This revision | Change | Spread base / this revision |
| --- | ---: | ---: | ---: | ---: |
| Full edit (s) | 27.211 | 27.176 | −0.129% | 0.132% / 0.379% |
| DiT (s) | 21.967 | 21.918 | −0.219% | 0.202% / 0.332% |
| Sampled tree peak (GiB) | 6.781 | 6.783 | +0.021% | 0.278% / 0.223% |
| DiT physical peak (GiB) | 6.735 | 6.732 | −0.035% | 0.657% / 0.289% |
