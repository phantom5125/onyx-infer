# Bound Python contract checks and preserve stall evidence

2026-12-19 · [#85](https://github.com/phantom5125/onyx-infer/issues/85)
· baseline 164cd98 · validation infrastructure only

The [PR check](https://github.com/phantom5125/onyx-infer/actions/runs/50448220761/job/155660141568)
reached compileall 11.26 s after logging the pytest command. The
[main job](https://github.com/phantom5125/onyx-infer/actions/runs/50448505390/job/155661034940)
and [retry](https://github.com/phantom5125/onyx-infer/actions/runs/50448505390/job/155669803851)
hit the 30-minute job limit with the same source tree. Neither logged
a test name or a stack. The launcher allows 7,200 s. Local stock
`uv run pytest` passed 146 tests in 2.14 s of pytest time.

## Decision criteria

Scope the change to the Python tests in contract validation. Preserve
collection and exit semantics, including ordinary failures. Bound
the child group lifetime to five minutes plus cleanup on macOS.
Differentiate pre-Python startup, collection, running tests and exit.
Produce a bounded diagnostic before the job deadline, without copying
test parameters, captured output or absolute paths into stall evidence.
Keep the JSON and Markdown reports on failure. No changes to numerical
paths, native checks or other validation suites.

Exercise real subprocess stalls in isolation with scaled deadlines.
Require a failing result, phase and Python frame when available and
no surviving child in the original process group. Check both ordinary
pass and failure. Run `uv run pytest`, Release CTest and the actual
contract suite. Time stock and candidate on the same tests with warmup
then ABBA, BAAB, ABBA in fresh processes. Compare medians of three
block medians. Repeat if either arm's block spread (max/min − 1)
exceeds 5%. Keep all samples. Require less than 5% median overhead,
a clean validation run and a strict improvement in diagnostic coverage
on forced stalls. Report any hosted stall separately. A passing
rerun alone does not identify the original cause.

## Reproduction

On M5 Max 36 GiB with Python 3.13.18, uv 0.13.6 and pytest 9.2.0, use
`uv sync --locked --extra reference` and run the contract suite from
[the validation guide](../docs/VALIDATION.md#examples). Load a copy of
`tools/native_validate.py` from 164cd98 as A and the new module as B.
Point both modules' `ROOT` at the same checkout containing the five
new tests. Use a fresh Reporter for each sample. Measure its
`python-tests` check duration through child exit. Warm both arms once
for each suite, then run ABBA, BAAB, ABBA. First use all tests, then
set `PYTEST_ADDOPTS=--ignore=tests/test_contract_pytest.py` for both
arms to repeat with only the original 146. No other pytest overrides
are needed for the normal comparison.

```python
a.run("python-tests", ["uv", "run", "pytest"])
b.run("python-tests", ["uv", "run", "python", "tools/contract_pytest.py"],
      timeout=300, runner=candidate.run_contract_pytest)
```

| Tests in both arms | A median s | B median s | A / B spread | Change |
| --- | ---: | ---: | ---: | ---: |
| 151 including the new regressions | 2.4340 | 2.4218 | 0.62% / 0.38% | −0.50% |
| Original 146 | 2.1323 | 2.1249 | 0.18% / 0.18% | −0.35% |

Both met the overhead limit. All 24 timed invocations passed without
positive swap deltas or detected native stages at the boundaries.
These comparisons hold the test set fixed. The added regressions
themselves take about 0.3 s locally. This is a reliability change.
No generation or inference speed result is implied.

## Deliberate stalls

In a temporary directory outside the source tree create a test module.
Set `PYTEST_ADDOPTS` to `-s` and the absolute module path. Use a separate
module for each of the following cases.

- Sleep 20 s at module scope during collection.
- In a parametrized test print a sentinel repeatedly, start a Python
  child sleeping for 15 s, record its PID and block on `wait()`.
- Register a Python callback via `atexit` that sleeps 20 s on exit.
- Run a normal assertion failure and a passing test as controls.

Use the same two launchers with a 2 s timeout on both arms. Run the
child case in ABBA order. After the command returns, check the PIDs
of the fixture processes, then stop any surviving fixture processes.
Inspect the live log, result code and report tail. For a full deadline
check use the child case with a 360 s sleep and the normal contract CLI
without any timeout override. Confirm a failing command, reports on disk,
the last test and stack and absence of the child after cleanup.

## Episode 1 · 2026-12-19 · adopt the contract watchdog

With 2 s deadlines, all four stalled A checks reported code 127 with
no phase or stack. The collection and shutdown workers survived the
timeout. Both child waits left a live child 150 ms later. The probe
cleaned up the leftover processes. B reported code 124, a live phase
and a Python frame on all four stalls. No monitored fixture process
survived. Both arms returned 1 on the assertion and 0 on success.
An earlier direct native sleep registered with `atexit` had no Python
callback frame to display. The exit marker remained available.

With the production deadline the CLI emitted the live test name and
`subprocess.wait` frames within 75.30 s of launch. The check failed at
300.009 s with code 124 and the validator exited 1. Both JSON and
Markdown reported the failed test. The child had exited by the 150 ms
follow-up. Neither the parameter sentinel nor the output sentinel
appeared in either report or the console. An initial verification
also rejected the two ordinary console lines naming the output files.
Rechecking the saved logs located the temporary directory only in
those lines. The stall diagnostics contained no directory paths.

The normal contract passed the build, 151 Python tests and 31 CTests.
This measures a controlled failure and does not establish the cause of
the earlier hosted stalls. See [the supervisor limits](../docs/VALIDATION.md#python-test-stalls)
and [the timing and failure records](../benchmarks/results/m5-max-36gb-ci-pytest-v1.json).
