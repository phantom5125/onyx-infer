import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import psutil

from google.protobuf import json_format

from onyx.artifacts import artifact_from_path, write_proto_json
from onyx.loop.v1 import loop_pb2
from onyx.replay import ProcessMonitor
from onyx.trace.v1 import trace_pb2


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = """import hashlib, os
from PIL import Image
payload = (os.environ['ONYX_PROMPT'] + os.environ['ONYX_SEED']).encode()
color = tuple(hashlib.sha256(payload).digest()[:3])
Image.new('RGB', (int(os.environ['ONYX_WIDTH']), int(os.environ['ONYX_HEIGHT'])), color).save(os.environ['ONYX_OUTPUT'])
"""


def run_replay(output_root, expected=None, target=None, case=None, generator=None, arguments=()):
    command = [
        sys.executable, "-m", "onyx.replay",
        "--case", str(case or ROOT / "benchmarks/requests/teapot-1024.json"),
        "--output-root", str(output_root),
        "--backend-version", "test-generator-v1",
        "--numeric-profile", "test-rgb",
        "--rng-algorithm", "numpy.pcg64.standard_normal",
        "--rng-version", "test",
        "--cache-state", "cold",
    ]
    if expected:
        command += ["--expect-output-sha256", expected]
    if target is not None:
        command += ["--target", str(target)]
    command += ["--", sys.executable, "-c", generator or GENERATOR, *arguments]
    watch = os.environ.get("ONYX_CONTRACT_WATCH")
    scope = tempfile.TemporaryDirectory(prefix="replay-", dir=watch) if watch else nullcontext()
    with scope as directory:
        env = None
        if directory:
            # Preserve both real CLI invocations. Only these subprocesses load the hook.
            hooks = str(ROOT / "tests/replay_watch")
            paths = [hooks, os.environ.get("PYTHONPATH")]
            env = dict(os.environ, ONYX_REPLAY_WATCH=directory,
                       PYTHONPATH=os.pathsep.join(filter(None, paths)))
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_real_process_replay_and_output_verification(tmp_path):
    first = run_replay(tmp_path)
    second = run_replay(tmp_path, first["output_sha256"])
    assert first["return_code"] == second["return_code"] == 0
    assert first["output_sha256"] == second["output_sha256"]
    record = trace_pb2.RunRecord.FromString(Path(second["run_record"]).read_bytes())
    metrics = {metric.name: metric for metric in record.metrics}
    rss = metrics["process_peak_rss"]
    physical = metrics["process_peak_physical_footprint"]
    assert rss.source == "psutil"
    assert physical.source == ("proc_pid_rusage" if physical.value else "unavailable")
    assert record.peak_memory_bytes == second["peak_bytes"] == (physical.value or rss.value)
    assert record.protocol == "onyx.trace.v1"
    assert record.replay_request.seed == 42
    assert record.rng.actual_seed == 42
    assert len(record.request_digest) == 32
    assert len(record.build.source_tree_sha256) == 32
    assert record.events[-1].WhichOneof("payload") == "completed"
    assert record.outputs[0].sha256.hex() == first["output_sha256"]
    assert record.total_wall_time_ns > 0
    assert not record.build.native_binary_sha256
    assert not record.stages


def test_replay_preserves_observed_native_dit_path(tmp_path):
    def run_with_norm(mode):
        execution = {
            "norm_mode": mode,
            "gate_mode": "gathered",
            "weight_policy": "prefetch",
            "weight_cache_budget_bytes": 0,
            "weight_read_bytes": 59_514_797_120,
            "prefetch_wait_ns": 182_000,
            "modulation_cache_status": "hit",
            "q4_dispatches": {"q4.mpsgraph.f32": 1208, "q4.nax": 4},
            "graph_instances": 25,
            "graph_cache_hits": 2800,
        }
        if mode == "indexed":
            execution["graph_batch_depth"] = 2
            execution["priority"] = "performance"
        report = {
            "backend": "onyx-native-cpp-metal",
            "native_binary_sha256": "ab" * 32,
            "stage_seconds": {"text": 2.0, "dit": 13.5, "vae": 1.0},
            "dit_execution": execution,
        }
        if mode == "indexed":
            report["dit_numeric_path"] = "dit.attention.block-list.v1"
            report["vae_numeric_path"] = "vae.ffn-input.bf16-matmul-gate.v2"
        run = run_replay(tmp_path, generator=GENERATOR + f"print({json.dumps(report)!r})")
        return trace_pb2.RunRecord.FromString(Path(run["run_record"]).read_bytes())

    gathered = run_with_norm("gathered")
    indexed = run_with_norm("indexed")
    assert gathered.plan_id == indexed.plan_id
    assert gathered.stages[1].dit_execution.norm_mode == "gathered"
    execution = indexed.stages[1].dit_execution
    assert execution.norm_mode == "indexed"
    assert execution.weight_policy == "prefetch"
    assert execution.weight_read_bytes == 59_514_797_120
    assert execution.prefetch_wait_ns == 182_000
    assert execution.q4_dispatches == {"q4.mpsgraph.f32": 1208, "q4.nax": 4}
    assert execution.priority == "performance"
    assert not gathered.stages[1].dit_execution.HasField("priority")
    assert execution.graph_batch_depth == 2
    assert not gathered.stages[1].dit_execution.HasField("graph_batch_depth")
    assert execution.graph_cache_hits == 2800
    assert not indexed.stages[0].HasField("dit_execution")
    assert indexed.build.native_binary_sha256 == bytes.fromhex("ab" * 32)
    assert not gathered.stages[1].HasField("numeric_path")
    assert indexed.stages[1].numeric_path == "dit.attention.block-list.v1"
    assert not gathered.stages[2].HasField("numeric_path")
    assert indexed.stages[2].numeric_path == "vae.ffn-input.bf16-matmul-gate.v2"
    assert list(indexed.build.kernel_variant_ids) == [
        indexed.stages[1].numeric_path, "q4.mpsgraph.f32", "q4.nax", indexed.stages[2].numeric_path,
    ]


def test_process_monitor_samples_live_process():
    with ProcessMonitor(psutil.Process()) as monitor:
        assert monitor.samples >= 1
        assert monitor.peak_rss > 0


def test_process_monitor_keeps_rss_when_footprint_unavailable(monkeypatch):
    process = psutil.Process()
    for query in (None, Mock(return_value=-1)):
        monkeypatch.setattr("onyx.replay._proc_pid_rusage", query)
        rss, footprint = ProcessMonitor.memory_bytes(process)
        assert rss > 0
        assert footprint == 0


def test_process_monitor_peaks_are_tree_sums_and_survive_exit(monkeypatch):
    root, child = Mock(), Mock()
    root.children.side_effect = [[child], [child], psutil.NoSuchProcess(1)]
    root.memory_info.side_effect = psutil.NoSuchProcess(1)
    monitor = ProcessMonitor(root)
    reads = Mock(side_effect=[(10, 7), (30, 5), (11, 4), (8, 12), (0, 0)])
    monkeypatch.setattr(monitor, "memory_bytes", reads)
    for _ in range(3):
        monitor.sample()
    assert (monitor.peak_rss, monitor.peak_footprint, monitor.samples) == (40, 16, 2)


def test_process_monitor_rejects_partial_tree_even_after_recovery(monkeypatch):
    root, child = Mock(), Mock()
    root.children.return_value = [child]
    monitor = ProcessMonitor(root)
    reads = Mock(side_effect=[(10, 7), (30, 5), (11, 4), (50, 0), (10, 7), (30, 5)])
    monkeypatch.setattr(monitor, "memory_bytes", reads)
    for _ in range(3):
        monitor.sample()
    assert (monitor.peak_rss, monitor.peak_footprint, monitor.samples) == (61, 0, 3)


def test_process_monitor_does_not_confuse_exit_with_denial(monkeypatch):
    root, child = Mock(), Mock()
    root.children.return_value = [child]
    child.status.return_value = psutil.STATUS_IDLE
    for error, expected in ((psutil.NoSuchProcess(2), 7), (psutil.AccessDenied(2), 0)):
        child.memory_info.side_effect = error
        monitor = ProcessMonitor(root)
        reads = Mock(side_effect=[(10, 7), (0, 0)])
        monkeypatch.setattr(monitor, "memory_bytes", reads)
        monitor.sample()
        assert monitor.peak_footprint == expected


def test_process_monitor_reads_live_macos_footprint():
    if sys.platform == "darwin":
        rss, footprint = ProcessMonitor.memory_bytes(psutil.Process())
        assert rss > 0 and footprint > 0


def test_process_monitor_denied_enumeration_preserves_release_policy(monkeypatch):
    root = Mock()
    root.children.side_effect = psutil.AccessDenied(1)
    for strict, expected in ((True, 0), (False, 7)):
        monitor = ProcessMonitor(root, require_complete_footprint=strict)
        monkeypatch.setattr(monitor, "memory_bytes", lambda process: (10, 7))
        monitor.sample()
        assert (monitor.peak_rss, monitor.peak_footprint) == (10, expected)


def test_replay_records_selected_device_instead_of_reference_machine(tmp_path):
    target = json.loads((ROOT / "config/targets/m5-max-36gb.json").read_text())
    target.update(target_id="local-m4", model_identifier="Mac16,12", chip="Apple M4",
                  cpu_cores=10, gpu_cores=10, physical_memory_bytes=24 * 1024**3)
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(target))
    run = run_replay(tmp_path / "runs", target=target_path)
    record = trace_pb2.RunRecord.FromString(Path(run["run_record"]).read_bytes())
    assert record.device.target_id == "local-m4"
    assert record.device.chip == "Apple M4"
    assert record.device.physical_memory_bytes == 24 * 1024**3
    assert record.device.gpu_cores == 10


def test_replay_expands_verified_references_in_order(tmp_path):
    benchmark = loop_pb2.BenchmarkCase()
    json_format.Parse((ROOT / "benchmarks/requests/teapot-1024.json").read_text(), benchmark)
    paths = [tmp_path / "ref 2.png", tmp_path / "ref-{seed}.png"]
    for path in paths:
        path.write_bytes(path.name.encode())
        benchmark.request.references.append(artifact_from_path(path, locator=path.name))
    case = tmp_path / "case.json"
    write_proto_json(benchmark, case)
    expected = [argument for path in paths for argument in ("--reference", str(path))]
    encoded = json.dumps(expected).encode().hex()
    generator = f"import json, sys\nassert sys.argv[1:] == json.loads(bytes.fromhex({encoded!r}))\n" + GENERATOR
    result = run_replay(tmp_path / "runs", case=case, generator=generator, arguments=("{references}",))
    record = trace_pb2.RunRecord.FromString(Path(result["run_record"]).read_bytes())
    assert record.replay_request.references == benchmark.request.references


def test_replay_distinguishes_cached_text_from_execution(tmp_path):
    report = {"backend": "onyx-native-cpp-metal", "stage_seconds": {"text_cache": 0.002, "dit": 7.5},
              "text_cache": "hit"}
    run = run_replay(tmp_path, generator=GENERATOR + f"print({json.dumps(report)!r})")
    record = trace_pb2.RunRecord.FromString(Path(run["run_record"]).read_bytes())
    assert [stage.stage.stage_id for stage in record.stages] == ["text_cache", "dit"]
    assert any(metric.name == "text_cache_hit" and metric.value == 1 for metric in record.metrics)


def test_replay_counts_reference_vae_hits_and_misses(tmp_path):
    report = {"backend": "onyx-native-cpp-metal", "stage_seconds": {"references": 1.2},
              "reference_vae_cache": ["hit", "miss", "hit"], "text_cache": "bypassed"}
    run = run_replay(tmp_path, generator=GENERATOR + f"print({json.dumps(report)!r})")
    record = trace_pb2.RunRecord.FromString(Path(run["run_record"]).read_bytes())
    metrics = {metric.name: metric.value for metric in record.metrics}
    assert metrics["reference_vae_cache_hit"] == 2
    assert metrics["reference_vae_cache_miss"] == 1
    assert metrics["text_cache_bypassed"] == 1
