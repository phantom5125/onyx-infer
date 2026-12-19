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
