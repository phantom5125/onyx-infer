import json
import sys

import pytest

from tools import native_validate as validation


def test_contract_runs_python_tests_with_deadline():
    calls = {}

    class Recorder:
        def run(self, name, command, **kwargs):
            calls[name] = (command, kwargs)

    validation.contract_steps(Recorder(), skip_build=True)
    command, options = calls["python-tests"]
    assert command == ["uv", "run", "python", "tools/contract_pytest.py"]
    assert options == {"runner": validation.run_contract_pytest, "timeout": 300}
    assert all("runner" not in kwargs for name, (_, kwargs) in calls.items() if name != "python-tests")


def test_test_runner_preserves_nonzero_exit_and_limits_output():
    command = [sys.executable, "-c", "print('x' * 100000 + 'failed'); raise SystemExit(3)"]
    result = validation.run_contract_pytest(command, 10)
    assert result.returncode == 3
    assert len(result.stdout) <= 4000
    assert result.stdout.endswith("failed\n")


def test_snapshot_keeps_recent_locations_without_source_or_parent_path(tmp_path):
    (tmp_path / "phase").write_text("teardown test_case.py::test_wait")
    (tmp_path / "stacks").write_text(
        'Timeout (0:00:01)!\n  File "/private/old.py", line 1 in old\n'
        'Timeout (0:00:01)!\n  File "/private/test_case.py", line 12 in test_wait\n'
        '    print("sensitive")\n'
    )
    assert validation._pytest_snapshot(tmp_path).splitlines() == [
        "[python-tests] teardown test_case.py::test_wait",
        "  test_case.py:12 in test_wait",
    ]


def test_timeout_before_worker_start_writes_failed_reports(tmp_path):
    reporter = validation.Reporter("contract", "stall", "tile16")
    with pytest.raises(RuntimeError, match="waiting for Python startup"):
        reporter.run("python-tests", [sys.executable, "-c", "import time; time.sleep(20)"],
                     timeout=0.1, runner=validation.run_contract_pytest)
    report, summary = reporter.write(tmp_path)
    data = json.loads(report.read_text())
    assert data["status"] == "fail"
    assert data["checks"][0]["returncode"] == 124
    assert "pytest timed out" in data["checks"][0]["log_tail"]
    assert "waiting for Python startup" in summary.read_text()


def test_worker_tracks_phases_without_parameter_values(tmp_path):
    import subprocess

    case = tmp_path / "test_example.py"
    case.write_text("""
from pathlib import Path
import pytest

def phase():
    return Path(__file__).with_name("phase").read_text().strip()

assert phase() == "collecting test_example.py"

@pytest.fixture
def setup():
    assert phase() == "setup test_example.py::test_one"
    yield
    assert phase() == "teardown test_example.py::test_one"

@pytest.mark.parametrize("token", ["private"])
def test_one(setup, token):
    assert phase() == "call test_example.py::test_one"
""")
    subprocess.run([sys.executable, str(validation.ROOT / "tools/contract_pytest.py"),
                    str(tmp_path), "60", str(case)], cwd=tmp_path, check=True, timeout=30)
    assert (tmp_path / "phase").read_text().strip() == "interpreter exit"


def test_snapshot_distinguishes_replay_threads_and_generator_exit(tmp_path):
    (tmp_path / "phase").write_text("call test_replay.py::test_example")
    (tmp_path / "stacks").write_text('  File "/private/test_replay.py", line 41 in run_replay\n')
    worker = tmp_path / "replay-one"
    worker.mkdir()
    startup = validation._pytest_snapshot(tmp_path)
    assert "[replay] no startup marker" in startup
    assert "[generator] no startup marker" in startup
    (worker / "replay").write_text(
        'started\nTimeout (0:00:30)!\nThread 0xab:\n'
        + '  File "/private/replay.py", line 80 in memory_bytes\n' * 50
        + 'Thread 0xcd:\n  File "/private/replay.py", line 111 in __exit__\n'
    )
    (worker / "generator").write_text("started\nprivate output\natexit\n")
    result = validation._pytest_snapshot(tmp_path)
    assert "replay.py:80 in memory_bytes" in result
    assert "replay.py:111 in __exit__" in result
    assert "[generator] atexit" in result
    assert "test_replay.py:41 in run_replay" in result
    assert "private" not in result and len(result) <= 2000


def test_replay_watch_only_arms_the_nested_interpreters(tmp_path):
    import os
    import subprocess

    hooks = validation.ROOT / "tests/replay_watch"
    env = dict(os.environ, ONYX_REPLAY_WATCH=str(tmp_path), ONYX_CONTRACT_SAMPLE_SECONDS="60",
               PYTHONPATH=str(hooks))
    script = """import os, subprocess, sys
os.environ["ONYX_OUTPUT"] = "fixture"
subprocess.run([sys.executable, "-c", "print('ok')"], check=True, timeout=10)
"""
    result = subprocess.run([sys.executable, "-c", script], env=env, text=True,
                            capture_output=True, check=True, timeout=20)
    assert result.stdout == "ok\n"
    for role in ("replay", "generator"):
        assert (tmp_path / role).read_text() == "started\natexit\n"
