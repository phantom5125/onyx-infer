import hashlib
import json
from io import BytesIO
from urllib.parse import unquote

import pytest

from onyx.artifacts import message_digest, write_proto_json
from onyx.model.v1 import model_pb2
from tools import modelscope_fetch, preconverted_w4


@pytest.fixture
def source_bundle(tmp_path):
    source = tmp_path / "source"
    identity = {
        "model_id": preconverted_w4.MODEL_ID,
        "source_revision": "abcd" * 10,
        "quantization_profile": preconverted_w4.PROFILE,
    }
    for name in preconverted_w4.REQUIRED:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name * 5).encode())
    manifest = model_pb2.ModelManifest(
        model_id=identity["model_id"], source_revision=identity["source_revision"],
    )
    manifest.quantization.profile_id = identity["quantization_profile"]
    manifest.quantization.tool_identity = "onyx-infer:test"
    for component in ("text_encoder", "transformer"):
        data = (source / f"{component}.onxpack").read_bytes()
        manifest.components.add(component_id=component).artifacts.add(
            byte_size=len(data), sha256=hashlib.sha256(data).digest(),
        )
    manifest.semantic_digest = message_digest(manifest)
    identity["semantic_digest"] = manifest.semantic_digest.hex()
    write_proto_json(manifest, source / "manifest.json")
    (source / "manifest.pb").write_bytes(manifest.SerializeToString(deterministic=True))
    report = {"protocol": "onyx.model-package.v1", **identity}
    for key, name in (("transformer_pack", "transformer.onxpack"), ("text_encoder_pack", "text_encoder.onxpack")):
        data = (source / name).read_bytes()
        report[key] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (source / "package-report.json").write_text(json.dumps(report))
    return source, preconverted_w4.create_lock(source)


class RangeResponse(BytesIO):
    status = 206

    def __init__(self, data, start, end):
        super().__init__(data[start:end + 1])
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}


def test_install_resumes_and_activates_atomically(tmp_path, source_bundle, monkeypatch):
    source, lock = source_bundle
    destination = tmp_path / "installed"
    calls = []
    interrupted = True

    def urlopen(request, timeout):
        path = unquote(request.full_url.split("/release/", 1)[1])
        start, end = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        calls.append((path, start))
        data = (source / path).read_bytes()
        return RangeResponse(data, start, end)

    def download(url, start, end, path):
        nonlocal interrupted
        if interrupted and start == 16:
            interrupted = False
            raise OSError("simulated connection loss")
        return modelscope_fetch.download_range(url, start, end, path, retries=1)

    monkeypatch.setattr(modelscope_fetch, "urlopen", urlopen)
    monkeypatch.setattr(preconverted_w4, "CHUNK_SIZE", 16)
    monkeypatch.setattr(preconverted_w4, "download_range", download)
    with pytest.raises(OSError, match="connection loss"):
        preconverted_w4.install_package(destination, lock, "https://example.test/release")
    assert not destination.exists()
    expected_first = calls[0]
    preconverted_w4.install_package(destination, lock, "https://example.test/release")
    assert calls.count(expected_first) == 1
    preconverted_w4.verify_package(destination, lock)
    before = len(calls)
    preconverted_w4.install_package(destination, lock, "https://example.test/release")
    assert len(calls) == before


def test_bad_hash_and_wrong_recipe_are_rejected(tmp_path, source_bundle, monkeypatch):
    source, lock = source_bundle
    destination = tmp_path / "installed"

    def urlopen(request, timeout):
        path = request.full_url.split("/release/", 1)[1]
        data = (source / path).read_bytes()
        return RangeResponse(b"x" * len(data), 0, len(data) - 1)

    monkeypatch.setattr(modelscope_fetch, "urlopen", urlopen)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        preconverted_w4.install_package(destination, lock, "https://example.test/release")
    assert not destination.exists()
    with pytest.raises(ValueError, match="format or recipe"):
        preconverted_w4.install_package(destination, {**lock, "quantization_profile": "w3"}, "https://example.test/release")
    bad_lock = {**lock, "source_revision": "0" * 40}
    with pytest.raises(ValueError, match="Package identity differs"):
        preconverted_w4.verify_package(source, bad_lock)


def test_manifest_and_converter_must_match(source_bundle):
    source, lock = source_bundle
    with pytest.raises(ValueError, match="converter"):
        preconverted_w4.verify_package(source, {**lock, "converter": "other"})
    (source / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Conflicting"):
        preconverted_w4.create_lock(source)


def test_install_rejects_unsafe_paths_and_preserves_existing_files(tmp_path, source_bundle):
    source, lock = source_bundle
    destination = tmp_path / "installed"
    with pytest.raises(ValueError, match="HTTPS"):
        preconverted_w4.install_package(destination, lock, "http://example.test/release")
    staging = tmp_path / "stage"
    staging.mkdir()
    (staging / "vae").symlink_to(source / "vae")
    entry = next(e for e in lock["files"] if e["path"] == "vae/config.json")
    with pytest.raises(ValueError, match="link in staging"):
        preconverted_w4.fetch_entry("https://example.test", staging, entry)
    destination.mkdir()
    (destination / "manifest.json").write_text("existing")
    with pytest.raises(ValueError, match="mismatch"):
        preconverted_w4.install_package(destination, lock, "https://example.test")
    assert (destination / "manifest.json").read_text() == "existing"


def test_changed_pack_cannot_reuse_an_old_manifest(source_bundle):
    source, _ = source_bundle
    (source / "text_encoder.onxpack").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Manifest artifact differs"):
        preconverted_w4.create_lock(source)
