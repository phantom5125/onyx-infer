import json
from types import SimpleNamespace

from benchmarks import run_community


def test_pinned_model_preflight_checks_size(tmp_path):
    (tmp_path / "tokenizer.json").write_bytes(b"word")
    files = [
        {"path": "tokenizer.json", "bytes": 4},
        {"path": "text.onxpack", "bytes": 100},
    ]
    assert run_community.missing_files(tmp_path, {"files": files}) == files[1:]
    (tmp_path / "text.onxpack").write_bytes(b"wrong length")
    assert run_community.missing_files(tmp_path, {"files": files}) == files[1:]


def test_4k_stream_replay_preserves_memory_and_failure_scope(tmp_path, monkeypatch):
    target = tmp_path / "target.json"
    args = SimpleNamespace(community=tmp_path, models=tmp_path / "models",
                           output=tmp_path / "results", case=tmp_path / "teapot-4096.json", dit_mode="stream")
    metric_values = {
        "process_peak_rss": 200, "process_peak_physical_footprint": 0,
        "swap_used_before": 100, "swap_used_after": 140,
    }
    (tmp_path / "run.json").write_text(json.dumps({
        "metrics": [{"name": key, "value": value} for key, value in metric_values.items()],
    }))
    (tmp_path / "community-metrics.json").write_text("{}")

    def replay(command, **_):
        assert command[command.index("--dit-mode") + 1] == "stream"
        assert command[command.index("--case") + 1] == str(args.case)
        assert command[command.index("--target") + 1] == str(target)
        assert command[command.index("--expect-output-sha256") + 1] == "known"
        return SimpleNamespace(returncode=1, stdout=json.dumps({
            "run_record": str(tmp_path / "run.pb"), "return_code": 1,
            "peak_bytes": 200, "error": "Command exited 1",
        }))

    monkeypatch.setattr(run_community.subprocess, "run", replay)
    result = run_community.run(args, target, {"revision": "pin", "files": []}, "2.0", expected="known")
    assert result["peak_rss_bytes"] == 200
    assert result["peak_physical_footprint_bytes"] is None
    assert result["swap_delta_bytes"] == 40
    assert result["process_log"] == str(tmp_path / "process.log")
    assert result["community_metrics"] == str(tmp_path / "community-metrics.json")
