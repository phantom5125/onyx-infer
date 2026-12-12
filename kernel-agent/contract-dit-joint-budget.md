# DiT weight residency with prefetch

Issue [#10](https://github.com/phantom5125/onyx-infer/issues/10), 2026-12-12. Baseline c3a2b0b, M5 Max 36 GiB, H3 W4S64, teapot seed 42, performance priority, dense attention and FP32 VAE. Warm timestep modulation, two readers, graph depth two, six steps. The [planner](../benchmarks/results/h3-dit-weight-budget-v1.json) predicts 59,514,797,120 bytes at zero cache and 49,881,005,120 with ten pinned blocks. The [read traces](../benchmarks/results/m5-max-36gb-dit-read-diagnostics-v1.json) show about 1.45 s exposed in step one but only 10 ms per later step. Retention may only save bandwidth.

Compare A, zero-cache prefetch, B, prefetch retaining all four Q4 projections in ten blocks, and L, the existing synchronous LRU. Rank blocks by median summed blocked wait over the three archived profiles. Freeze IDs 1, 42, 14, 37, 20, 41, 49, 33, 26 and 44. Use the same 1,926,758,400-byte admission ceiling for B and L. Enforce a separate 4 GiB total live transformer payload cap for both, including scales and reads in flight. Charge before allocation and release only upon Metal buffer destruction. A uses the same counting with no limit. Exclude activations, other models, modulation tables and allocator overhead. Check insufficient budget. Do not change numerical paths or model layout.

Build Release and run CTest, Python tests, schema and published table validation. Compare the release runner's teapot requests on one private binary. Rotate ABL LBA / BLA ALB / LAB BAL after warmups. Exclude overlap and positive swap and repeat above 5% block spread. Record wall, DiT, exposed waits, read bytes, physical peaks and high-water payload. Require exact release latent and PNG hashes and unchanged dispatch. Reject B unless it wins all three paired 1K wall and DiT blocks with both medians clearly outside observed variation, within cap. A single 4K pass per arm checks output and memory only. Wider adoption requires independent repeated 4K and M4 validation. No default change from the M5 control alone. Stop after two consecutive misses or eight episodes.

## Episode 1, 2026-12-12

REJECTED. All three paired blocks favored default prefetch for DiT. The 18 accepted warm 1K measurements used one instrumented binary with the same live allocation accounting in all three arms. Every request matched the released latent and PNG, retained 1,200 NAX plus eight MPSGraph Q4 calls, and had no positive swap or competing native process. The runner discarded partial blocks on any contention or swap growth and restarted the full block. A one-byte limit rejected allocation. A and B ran the same prefetch queue. For B the caller retained four projection buffers per selected block after their initial handoff and the existing queue skipped those names on later steps. L used the normal synchronous LRU. In the private launcher L alone supplied the admission budget before resolving prefetch. The three modes shared the same numerical settings.

| Warm 1K metric | A default | B pinned | L LRU |
| --- | ---: | ---: | ---: |
| Wall, seconds | 11.320 | 11.289 | 11.619 |
| DiT, seconds | 7.402 | 7.462 | 7.734 |
| Exposed prefetch wait, seconds | 1.492 | 1.413 | n/a |
| DiT peak physical, GiB | 4.81 | 6.59 | 6.12 |
| Process tree peak physical, GiB | 4.82 | 6.60 | 6.04 |
| Maximum tracked payload, bytes | 1,904,825,920 | 3,908,665,408 | 3,236,539,968 |
| Transformer read bytes | 59,514,797,120 | 49,881,005,120 | 59,514,797,120 |
| Projection or LRU hits | 0 | 200 | 0 |

Timing and physical peaks use the median of three block medians. The process tree is sampled, so its peak can miss a short-lived maximum recorded by the DiT process. L waits synchronously with prefetch disabled. Its zero prefetch wait does not imply zero I/O. B saves 16.19% of traffic but raises process peak by 1.78 GiB and loses 0.061 s of DiT time. The 31 ms launcher difference is below observed spread. The M5 control does not establish the outcome on a 24 GB M4.

In separate 1K profiles the last five steps spent 49.00 ms waiting for prefetch in A and 0.18 ms in B. L spent 6.064 s inside synchronous pread. These counters are attribution only.

### Single 4096² checks

| Mode | Wall s | DiT s | Prefetch wait s | Read GB | Peak weight GiB | DiT peak GiB | Tree peak GiB | Swap change MiB | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A | 173.042 | 154.269 | 0.230 | 59.51 | 1.758 | 13.13 | 13.12 | 0.000 | no |
| B | 168.476 | 149.416 | 0.216 | 49.88 | 3.550 | 14.97 | 14.99 | -8.000 | no |
| L | 168.062 | 149.391 | n/a | 59.51 | 3.014 | 14.38 | 14.39 | 0.000 | no |

All three 4K checks ran without overlap or positive swap. Each mode reproduced the published 4K latent and PNG. These single profiled runs do not establish a 4K speed difference.

[Raw samples and plan](../benchmarks/results/m5-max-36gb-dit-joint-budget-v1.json)
