# Identify stalled replay subprocesses in contract tests

2026-12-19 · [#90](https://github.com/phantom5125/onyx-infer/issues/90)
· 35d5c2d · one candidate

In [hosted CI](https://github.com/phantom5125/onyx-infer/actions/runs/50514832949/job/155866886757)
the contract watchdog identified a wait in `test_replay.py` line 41
during `test_replay_distinguishes_cached_text_from_execution`. The
75-second and 300-second samples showed the parent blocked reading
a pipe. The check failed after 300.064 s. The same revision passed
on retry. Neither sample identified the Python frames inside replay
or the synthetic generator.

## Decision criteria

Limit instrumentation to the real subprocess tests under contract
validation. Preserve `python -m onyx.replay`, its generator and argv,
the CLI, memory measurements, output checks, stage and cache metrics.
Reuse the existing test deadline and process group. Keep production
replays, especially 4K runs, free of deadlines and diagnostic hooks.

Use deliberate nested stalls with a scaled test deadline. Require
the original failing status and parent phase, plus evidence from
inside the replay worker and synthetic generator when running. Check
startup, monitor sampling, source identity, exit and open pipe waits.
Keep stall output bounded to 2,000 characters without copying argument
payloads, environment values, absolute paths or raw child output.
Require no surviving monitored process in the supervised group.
Do not infer a historical root cause from a synthetic reproduction.

Run the original replay tests with fresh workers. Warm stock and
candidate, then rotate ABBA, BAAB, ABBA. Compare medians of within-block
medians. Repeat on wall spread above 5% (max/min − 1) per arm. Require
less than 5% median overhead, the same original tests and outputs,
improved diagnostic coverage, full pytest, Release CTest and contract
validation. Keep any rejected series in the evidence.

## Reproduction

On the M5 Max 36 GiB use the locked environment and the [contract
suite](../docs/VALIDATION.md#examples) from the project root. Compare
the stock `tools/contract_pytest.py` from 35d5c2d with the current one.
The stock worker leaves nested sampling off. Use the same checkout,
fixture and outer launcher for both arms. For each sample set
`PYTEST_ADDOPTS` to `--basetemp=<new private directory> tests/test_replay.py`.
Clear inherited watcher settings. Time the whole command through exit.

```python
from tools.native_validate import run_contract_pytest

result = run_contract_pytest(["uv", "run", "python", worker], 300)
```

Require eight passing tests, eight protobuf records, nonzero wall time,
source identity and seed 42. Compare each generated PNG to its record
and the common digest. Remove the sample directory after checking it.
The existing tests check references, device selection, output verification,
native dispatch reporting and text and reference cache metrics.

## Controlled stalls

Use a temporary pytest module that calls `run_replay` from the fixture.
Select the module in `PYTEST_ADDOPTS` and use a four-second deadline in
the launcher above. Leave all processes in the original test group.
Check fixture PIDs after cleanup. In ABBA order, block inside a Python
function in the generator with `time.sleep(12)`. Write its PID and parent
PID to a private file first. Print a sentinel to detect output leakage.
Repeat on B with these isolated substitutions.

| Fixture | Evidence at the live snapshot and deadline |
| --- | --- |
| Replace the interpreter in the test with a sleeping stub | Neither interpreter wrote a startup marker |
| Put a sleeping Git stub on the fixture PATH | Replay in `source_tree_identity`, no generator marker |
| Delay the monitor thread's memory query while allowing the main thread to sample | Both the delayed sampler and the main thread in `__exit__` |
| Register the sleeping Python function with `atexit` | Generator callback frame before the exit marker |
| Exit the generator after spawning a sleeping child with inherited stdout | Generator exit marker while replay waits in `communicate` |

Only the controlled pipe fixture establishes who held the descriptor.
A production trace with the same markers still requires investigation.
A preliminary two-second trial using the same sampling period for the
parent and children missed the child frames in the live snapshot. The
nested interpreters started later. Halving their interval allows earlier
samples. The deadline traces in that trial did contain the frames.

## Episode 1 · 2026-12-19 · contract validation only

| Original replay suite | Stock | Nested diagnostics |
| --- | ---: | ---: |
| Median check wall s | 1.0783 | 1.1149 |
| Block spread | 0.62% | 0.57% |
| Timed replay subprocesses | 48 | 48 |
| Forced generator stalls with a live generator frame | 0/2 | 2/2 |

Median overhead was 36.6 ms per eight-test suite (+3.40%). All three
blocks were slower, within the 5% budget. Both arms passed all timed
tests and produced the same fixture PNG digest. No timing blocks were
excluded. All nine scaled timeout probes failed with code 124 and
left no monitored fixture process running. Synthetic waits validate
diagnostic coverage. The cause of the historical hosted stall remains
unknown.

For the full deadline test, run the normal contract CLI with a pytest
fixture invoking the same replay and a synthetic generator that sleeps
360 seconds inside a Python function. The live snapshot appeared
75.12 s after launch. Both the live and final snapshots included
`run_replay`, the child in `execute_case` and the generator inside
`wait_for_image`. Neither contained the output or environment sentinel.
The check stopped at 300.008 s with code 124, validation exited 1 and
the JSON and Markdown failure reports survived. Both monitored processes
were gone at the 150 ms follow-up.

The normal contract passed 153 Python tests and 31 CTests. Standalone
pytest also passed. See the [marker definitions](../docs/VALIDATION.md#nested-replay-tests)
and [raw timing and stall evidence](../benchmarks/results/m5-max-36gb-ci-replay-v1.json).
