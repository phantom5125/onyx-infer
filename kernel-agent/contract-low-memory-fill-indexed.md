# Indexed modulation after a low-memory single-reference save

2026-12-24 · [#127](https://github.com/phantom5125/onyx-infer/issues/127)
· baseline fe4b7fd · M5 Max 36 GiB · H3 W4S64

The [serial buffer study](../benchmarks/results/m5-max-36gb-serial-reference-fill-v1.json)
measured 36.492 s of DiT in a 45.553 s fill and a 6.130 GiB DiT
peak. On the blocking path compare A (gather six expanded tensors)
with B (index the compact table inside both norms and both gated
residuals). The [depth-two experiment](contract-single-reference-fill-indexed.md)
missed its timing gates. Its performance priority, NAX projections
and submission depth differ from this case.

## Scope and decision

Change only successful modulation writes on the existing serial
buffer path for low-memory 1024² edits with one 32×32 reference
grid and at most 1,185 combined text and vision tokens. Require
M5 Max 36 GiB, MPSGraph linears, individual blocking submissions,
no prefetch and zero weight cache budget. Keep dense attention,
RNG, six PDD evaluations, FP32 VAE, conditioning cache bypass,
weight format and sampling unchanged. No new runtime buffers,
cache keys or user options. Preserve indexed hits.

Require Release CTest and pytest in both arms. Check every BF16
word from both norms and residuals at 3,148 and 3,233 rows. Require
lower isolated medians at both sizes. Verify the pinned table
payload, file integrity and reopening. Compare all conditioning,
embedding, noise, latent and PNG hashes to the serial buffer study.
Confirm 1,208 MPSGraph Q4 calls, 91,680,082,496 logical weight bytes
and 1,200 main scale reads on eligible fills. Check seed 43, the
1,185-token lettering prompt and the 1,186-token fallback, disabled
caching, failed writes, performance priority, two references and 4K.

Rotate ABBA, BAAB, ABBA with 100 repetitions per probe block and
one per full edit block. Compare medians of three block medians.
Exclude swap growth, overlapping native jobs and activity by the
local model server (0.1 CPU seconds per sample, 0.15 for 4096²).
Retain all attempts. Repeat comparisons above 5% spread in either
arm for isolated latency, wall time or DiT time (max/min minus
one). Require wall and DiT time to improve in every block with
median reductions above the larger respective spread. Allow at
most 1% growth in median sampled tree and DiT lifetime peaks.
Keep A on uncertainty.

## Reproduction

Use separate Release builds and identical compiled Metal libraries.
Use the [blocking probe layout](contract-indexed-reference.md)
with the real tag order and deterministic synthetic tensors.

```bash
.venv/bin/python tools/native_validate.py --suite contract --label low-fill-indexed
.build/onyx-dit-modulation-probe 3148
.build/onyx-dit-modulation-probe 3233
```

Follow the [serial fill procedure](contract-serial-reference-fill.md#reproduction).
Use the 1024² teapot request with a gallery teapot reference and
seed 42. Use a fresh child and empty private modulation directory
per fill. Profile one excluded fill per arm and warm each build up
once without profiling. Include child launch, tensor hashes and
exit in the wall time. Reopen the last timed directory in each arm.

## Episode 1 · 2026-12-24 · PROMOTED

### Blocking AdaLN operations

| Rows | A gathered (ms) | B indexed (ms) | Change |
| ---: | ---: | ---: | ---: |
| 3,148 | 11.242 | 7.860 | −30.09% |
| 3,233 | 11.492 | 7.692 | −33.07% |

Both shapes passed on the first attempt. All 137,217,024 BF16
words agreed. Each sample includes two norms and two gated
residuals. A also gathers six expanded BF16 tensors per main
block. B avoids those outputs (203,083,776 bytes at 3,148 rows
and 208,567,296 at 3,233). These byte counts describe tensor
sizes. The peak measurements below account for overlapping
lifetimes and allocator reuse.

### Full edits

| Metric | A gathered | B indexed | Change |
| --- | ---: | ---: | ---: |
| Full edit (s) | 45.472 | 44.070 | −3.08% |
| DiT (s) | 36.419 | 35.082 | −3.67% |
| Sampled tree peak (GiB) | 6.101 | 5.903 | −3.25% |
| DiT physical peak (GiB) | 6.089 | 5.859 | −3.78% |

All four metrics fell in every block. Wall and DiT timing spreads
were below 0.40% in both arms. Both profiled fills read 1,200
main weights and 1,200 scales. Each timed edit used 1,208 MPSGraph
Q4 calls with 91,680,082,496 logical DiT weight bytes and matched
all pinned tensors, PNG and table payload. The full-file checksum
depends on the executable.

The first profiled baseline fill grew swap by 332,136,448 bytes and
was repeated.
No timed edit had swap growth or detected native overlap.

Seed 43 and lettering at 1,185 tokens used indexed modulation on
B. At 1,186 tokens, with two references, disabled caching, a blocked
write or 4096², B retained gathered modulation and MPSGraph Q4.
The short performance fill kept gathered modulation and NAX at
depth two. Both builds reopened the last table with its checksum
unchanged and indexed modulation. All controls matched the pinned
hashes.

[Raw samples, controls and exclusions](../benchmarks/results/m5-max-36gb-low-memory-fill-indexed-v1.json)
