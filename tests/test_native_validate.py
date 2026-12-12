import argparse
import datetime
import json
import sys
from types import SimpleNamespace

import pytest

import tools.native_validate as native_validate
from tools.native_validate import Reporter, case_file, iso_timestamp


def test_reporter_writes_structured_pass_report(tmp_path):
    reporter = Reporter("contract", "unit-test", "tile16")
    reporter.run("smoke", [sys.executable, "-c", "print('ok')"])
    reporter.write(tmp_path)
    report = json.loads((tmp_path / "unit-test.json").read_text())
    assert report["protocol"] == "onyx.ci.v1"
    assert report["status"] == "pass"
    assert report["checks"][0]["returncode"] == 0
    check = report["checks"][0]
    assert datetime.datetime.fromisoformat(check["started_at"]) <= datetime.datetime.fromisoformat(check["finished_at"])
    assert report["timing"]["first_result_at"] == check["finished_at"]
    assert report["timing"]["decision_at"] == report["finished_at"]
    assert report["timing"]["candidate_ready_to_first_result_seconds"] >= 0
    assert report["timing"]["candidate_ready_to_decision_seconds"] >= 0
    assert report["git"]["revision"]
    assert "Candidate turnaround" in (tmp_path / "unit-test.md").read_text()


def test_reporter_records_failure_and_blocked_state(tmp_path):
    reporter = Reporter("contract", "failure-test", "tile16")
    with pytest.raises(RuntimeError):
        reporter.run("expected-failure", [sys.executable, "-c", "raise SystemExit(3)"])
    reporter.write(tmp_path)
    report = json.loads((tmp_path / "failure-test.json").read_text())
    assert report["status"] == "fail"
    assert report["checks"][0]["returncode"] == 3
    assert "expected-failure" in report["reason"]

    blocked = Reporter("h3", "blocked-test", "tile16")
    blocked.block("model package is not staged")
    blocked.write(tmp_path)
    blocked_report = json.loads((tmp_path / "blocked-test.json").read_text())
    assert blocked_report["status"] == "blocked"
    assert blocked_report["details"]["blocked_reason"]


def test_report_label_is_filesystem_safe(tmp_path):
    reporter = Reporter("contract", "../../unsafe label", "tile16")
    assert reporter.label == "unsafe-label"
    reporter.write(tmp_path)
    assert (tmp_path / "unsafe-label.json").is_file()


def test_case_aliases_resolve_to_real_requests():
    assert case_file("teapot-1024").is_file()
    assert case_file("teapot-4096").is_file()
    assert case_file("metal-only") is None


def candidate_args(screen="kernel"):
    return SimpleNamespace(
        screen=screen,
        expect_replay_sha256=None,
        skip_build=True,
        adaln_rows=1093,
        variant="tile16",
        runs=1,
        m=1024,
        n=21504,
        k=5376,
        group=64,
        iterations=10,
    )


def test_candidate_defaults_to_screen_then_1024_without_4k(monkeypatch):
    events = []
    reporter = Reporter("candidate", "candidate-default", "tile16")
    monkeypatch.setattr(
        native_validate, "ensure_target",
        lambda reporter, target, skip_build: events.append(("build", target)),
    )
    monkeypatch.setattr(native_validate, "kernel_step", lambda *args: events.append("screen"))

    def fake_native(reporter, label, runs, case, compare, detail_key="native", check_name="native-generation"):
        events.append((detail_key, case, check_name))
        reporter.details[detail_key] = {"all_outputs_identical": True}

    monkeypatch.setattr(native_validate, "native_steps", fake_native)
    replay_case = case_file("teapot-1024")
    native_validate.candidate_steps(reporter, candidate_args(), replay_case, None)

    assert events == [
        ("build", "onyx-metal-bench"),
        "screen",
        ("build", "onyx-native"),
        ("replay", replay_case, "native-replay-1024"),
    ]
    assert reporter.details["candidate"]["acceptance_case"] is None
    assert "acceptance" not in reporter.details


def test_candidate_screen_failure_skips_all_image_runs(monkeypatch):
    built = []
    reporter = Reporter("candidate", "candidate-screen-failure", "tile16")
    monkeypatch.setattr(
        native_validate, "ensure_target",
        lambda reporter, target, skip_build: built.append(target),
    )

    def fail_screen(*args):
        raise RuntimeError("screen failed")

    monkeypatch.setattr(native_validate, "kernel_step", fail_screen)
    monkeypatch.setattr(native_validate, "native_steps", lambda *args, **kwargs: pytest.fail("image run was not skipped"))

    with pytest.raises(RuntimeError, match="screen failed"):
        native_validate.candidate_steps(
            reporter, candidate_args(), case_file("teapot-1024"), case_file("teapot-4096"),
        )
    assert built == ["onyx-metal-bench"]


def test_candidate_replay_failure_skips_4k(monkeypatch):
    events = []
    reporter = Reporter("candidate", "candidate-replay-failure", "tile16")
    monkeypatch.setattr(native_validate, "ensure_target", lambda *args: None)
    monkeypatch.setattr(native_validate, "kernel_step", lambda *args: events.append("screen"))

    def fail_replay(*args, **kwargs):
        events.append(kwargs["detail_key"])
        raise RuntimeError("replay failed")

    monkeypatch.setattr(native_validate, "native_steps", fail_replay)
    with pytest.raises(RuntimeError, match="replay failed"):
        native_validate.candidate_steps(
            reporter, candidate_args(), case_file("teapot-1024"), case_file("teapot-4096"),
        )

    assert events == ["screen", "replay"]


def test_candidate_runs_explicit_4k_after_successful_adaln_and_replay(monkeypatch):
    events = []
    reporter = Reporter("candidate", "candidate-4k", "tile16")
    monkeypatch.setattr(native_validate, "ensure_target", lambda *args: None)
    monkeypatch.setattr(native_validate, "adaln_step", lambda *args: events.append("adaln"))

    def fake_native(reporter, label, runs, case, compare, detail_key="native", check_name="native-generation"):
        events.append((detail_key, case, check_name))
        reporter.details[detail_key] = {"all_outputs_identical": True}

    monkeypatch.setattr(native_validate, "native_steps", fake_native)
    native_validate.candidate_steps(
        reporter, candidate_args(screen="adaln"), case_file("teapot-1024"), case_file("teapot-4096"),
    )

    assert events == [
        "adaln",
        ("replay", case_file("teapot-1024"), "native-replay-1024"),
        ("acceptance", case_file("teapot-4096"), "native-acceptance"),
    ]


def test_candidate_ready_timestamp_requires_timezone_and_is_normalized():
    assert iso_timestamp("2026-12-01T12:00:00-08:00") == "2026-12-01T20:00:00+00:00"
    with pytest.raises(argparse.ArgumentTypeError, match="timezone"):
        iso_timestamp("2026-12-01T12:00:00")


@pytest.mark.parametrize("initial,acceptance", [(4096, 4096), (1024, 1024)])
def test_candidate_checks_dimensions_before_build(tmp_path, monkeypatch, initial, acceptance):
    monkeypatch.setattr(native_validate, "ensure_target", lambda *args: pytest.fail("build started"))
    path = tmp_path / "misleading-name-1024.json"
    path.write_text(case_file(f"teapot-{initial}").read_text())
    with pytest.raises(ValueError, match="requires"):
        native_validate.candidate_steps(
            Reporter("candidate", "shape", "tile16"), candidate_args(), path, case_file(f"teapot-{acceptance}"),
        )


def test_candidate_png_mismatch_blocks_4k(monkeypatch):
    args = candidate_args()
    args.expect_replay_sha256 = "a" * 64
    monkeypatch.setattr(native_validate, "ensure_target", lambda *args: None)
    monkeypatch.setattr(native_validate, "kernel_step", lambda *args: None)

    def replay(reporter, *args, **kwargs):
        assert kwargs["detail_key"] == "replay"
        reporter.details["replay"] = {"runs": [{"output_sha256": "b" * 64}], "all_outputs_identical": True}

    monkeypatch.setattr(native_validate, "native_steps", replay)
    with pytest.raises(RuntimeError, match="PNG differs"):
        native_validate.candidate_steps(
            Reporter("candidate", "hash", "tile16"), args, case_file("teapot-1024"), case_file("teapot-4096"),
        )
