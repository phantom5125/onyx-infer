import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from onyx.h3_video_package import build_h3_video_package
from onyx.importer import import_h3_video
from onyx.quantize import PackWriter
from onyx.replay import load_case
from onyx.safetensors import SafeTensorFile
from onyx.trace.v1 import trace_pb2


ROOT = Path(__file__).resolve().parents[1]


def video_config(root):
    files = {
        "FL2VA/text_encoder/config.json": {"hidden_size": 5120},
        "FL2VA/transformer/config.json": {"hidden_size": 5376},
        "FL2VA/video_vae/config.json": {"latent_channels": 24},
        "FL2VA/audio_vae/config.json": {"latent_channels": 32},
    }
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))


def test_video_import_is_deterministic(tmp_path):
    source = tmp_path / "source"
    video_config(source)
    lock = ROOT / "config/sources/h3-fl2va-files.json"
    first, report = import_h3_video(source, lock, tmp_path / "first", metadata_only=True)
    second, _ = import_h3_video(source, lock, tmp_path / "second", metadata_only=True)
    assert first == second
    assert first.model_id == "minimax-h3-fl2va"
    assert first.source_revision == "824573e7e59eb2f7c69efe82081c5092a19400b0"
    assert len(first.graphs) == 4
    assert len(first.graphs[1].nodes) == 53
    assert len(first.components) == 5
    assert first.recipes[0].request_constraints["pixel_area_max"].integer == 768 * 1344
    assert first.recipes[0].request_constraints["num_inference_steps"].integer == 20
    assert report["semantic_digest"] == first.semantic_digest.hex()


def make_pack(source, component, output):
    directory = source / "FL2VA" / component
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "model.safetensors"
    save_file({"test.weight": np.array([1.0, -2.0], dtype=np.float32)}, str(weights))
    parsed = SafeTensorFile(weights)
    writer = PackWriter(output, {"source_component": component})
    writer.add_raw(parsed, parsed.tensors["test.weight"])
    writer.finish()


def test_video_package_and_native_info(tmp_path):
    source = tmp_path / "source"
    video_config(source)
    (source / "FL2VA/tokenizer").mkdir(parents=True)
    (source / "FL2VA/tokenizer/tokenizer.json").write_text("{}")
    (source / "FL2VA/video_vae/source").mkdir(parents=True)
    save_file({"video": np.array([0.0], dtype=np.float32)}, str(source / "FL2VA/video_vae/source/model.safetensors"))
    save_file({"audio": np.array([0.0], dtype=np.float32)}, str(source / "FL2VA/audio_vae/model.safetensors"))
    manifest_dir = tmp_path / "manifest"
    import_h3_video(source, ROOT / "config/sources/h3-fl2va-files.json", manifest_dir, metadata_only=True)
    output = tmp_path / "package"
    transformer = output / "FL2VA/transformer/transformer.onxpack"
    text = tmp_path / "shared-text.onxpack"
    make_pack(source, "transformer", transformer)
    make_pack(source, "text_encoder", text)
    manifest = build_h3_video_package(source, manifest_dir / "manifest.pb", output, transformer, text)
    assert manifest.quantization.profile_id == "onyx-w4s64-linear-v1"
    assert (output / "FL2VA/text_encoder/text_encoder.onxpack").is_file()
    assert not (output / "FL2VA/transformer/model.safetensors").exists()
    binary = ROOT / ".build/onyx-h3-native"
    if not binary.is_file():
        pytest.skip("native H3 binary is not built")
    result = subprocess.run([
        str(binary), "--models", str(output), "--weights", "stream",
        "--profile", "max-quality", "--info", "1",
    ], capture_output=True, text=True, env={**os.environ, "H3_QWEN_PREFETCH": "0"})
    assert result.returncode == 0, result.stderr
    details = json.loads(result.stdout)
    assert details["model_id"] == "minimax-h3-fl2va"
    assert details["transformer_files"] == 1
    assert details["text_encoder_files"] == 1
    assert details["video_vae_files"] == 1
    assert details["audio_vae_files"] == 1


def test_video_case_validation(tmp_path):
    case = load_case(ROOT / "benchmarks/requests/h3-t2va-768.json")
    assert case.request.video.frames == 107
    assert case.request.video.steps == 20
    assert case.request.audio.sample_rate == 32000
    data = json.loads((ROOT / "benchmarks/requests/h3-t2va-768.json").read_text())
    data["request"]["video"]["frames"] = 108
    path = tmp_path / "invalid-h3-video-case.json"
    try:
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=r"5 \+ 17"):
            load_case(path)
    finally:
        path.unlink(missing_ok=True)


def test_video_replay_records_mp4(tmp_path):
    output_root = tmp_path / "runs"
    command = [
        sys.executable, "-m", "onyx.replay",
        "--case", str(ROOT / "benchmarks/requests/h3-t2va-768.json"),
        "--output-root", str(output_root), "--output-name", "output.mp4",
        "--backend-version", "test-video-v1", "--rng-algorithm", "test-pcg",
        "--", sys.executable, "-c",
        "import os; open(os.environ['ONYX_OUTPUT'], 'wb').write(b'\\x00\\x00\\x00\\x18ftypmp42onyx-video')",
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    run = json.loads(result.stdout)
    record = trace_pb2.RunRecord.FromString(Path(run["run_record"]).read_bytes())
    assert record.outputs[0].media_type == "video/mp4"
    assert record.replay_request.video.frames == 107
    assert record.events[-1].WhichOneof("payload") == "completed"
