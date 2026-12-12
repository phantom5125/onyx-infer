"""Create, verify, or install a versioned preconverted H3 W4 model bundle."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import quote, urlsplit

from google.protobuf.json_format import Parse

from onyx.artifacts import message_digest, sha256_file
from onyx.model.v1 import model_pb2
from tools.modelscope_fetch import CHUNK_SIZE, download_range, plan_ranges


FORMAT = "onyx.preconverted-h3-w4.v1"
MODEL_ID = "minimax-h3-image"
PROFILE = "onyx-w4s64-linear-v1"
REQUIRED = {
    "manifest.json", "manifest.pb", "package-report.json", "transformer.onxpack",
    "text_encoder.onxpack", "pdd_config.json", "pdd_fused_heads.safetensors",
    "tokenizer/tokenizer.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
}
OPTIONAL = {"LICENSE", "NOTICE"}


def validate_lock(lock):
    if (lock["protocol"], lock["model_id"], lock["quantization_profile"]) != (FORMAT, MODEL_ID, PROFILE):
        raise ValueError("Unsupported preconverted package format or recipe")
    if (not re.fullmatch(r"[0-9a-f]{40}", lock["source_revision"])
            or not re.fullmatch(r"[0-9a-f]{64}", lock["semantic_digest"])
            or not lock["converter"]):
        raise ValueError("Missing pinned source revision or invalid model digest")
    names = [entry["path"] for entry in lock["files"]]
    if len(names) != len(set(names)) or not REQUIRED <= set(names) <= REQUIRED | OPTIONAL:
        raise ValueError("Invalid file list for preconverted H3")
    for entry in lock["files"]:
        if (type(entry["bytes"]) is not int or entry["bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
            raise ValueError(f"Invalid size or digest for {entry['path']}")


def verify_identity(directory, lock):
    report = json.loads((directory / "package-report.json").read_text())
    manifest = model_pb2.ModelManifest.FromString((directory / "manifest.pb").read_bytes())
    if manifest != Parse((directory / "manifest.json").read_text(), model_pb2.ModelManifest()):
        raise ValueError("Conflicting JSON and protobuf manifests")
    if manifest.quantization.tool_identity != lock["converter"]:
        raise ValueError("Mismatched converter identity")
    expected = tuple(lock[key] for key in ("model_id", "source_revision", "quantization_profile", "semantic_digest"))
    recorded = tuple(report[key] for key in ("model_id", "source_revision", "quantization_profile", "semantic_digest"))
    actual = (manifest.model_id, manifest.source_revision, manifest.quantization.profile_id, manifest.semantic_digest.hex())
    if report["protocol"] != "onyx.model-package.v1" or actual != expected or recorded != expected:
        raise ValueError("Package identity differs from the preconverted lock")
    manifest.ClearField("semantic_digest")
    if message_digest(manifest).hex() != lock["semantic_digest"]:
        raise ValueError("Invalid manifest semantic digest")
    components = {c.component_id: c for c in manifest.components}
    entries = {entry["path"]: entry for entry in lock["files"]}
    for name, path in (("transformer_pack", "transformer.onxpack"), ("text_encoder_pack", "text_encoder.onxpack")):
        component = components.get(Path(path).stem)
        if component is None or len(component.artifacts) != 1:
            raise ValueError(f"Missing unique manifest artifact for {path}")
        artifact = component.artifacts[0]
        if (artifact.byte_size, artifact.sha256.hex()) != (entries[path]["bytes"], entries[path]["sha256"]):
            raise ValueError(f"Manifest artifact differs from the preconverted lock for {path}")
        if any(report[name][key] != entries[path][key] for key in ("bytes", "sha256")):
            raise ValueError(f"Package report differs from the preconverted lock for {path}")


def create_lock(directory):
    report = json.loads((directory / "package-report.json").read_text())
    manifest = model_pb2.ModelManifest.FromString((directory / "manifest.pb").read_bytes())
    names = REQUIRED | {name for name in OPTIONAL if (directory / name).is_file()}
    files = []
    for name in sorted(names):
        path = directory / name
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    lock = {
        "protocol": FORMAT,
        "converter": manifest.quantization.tool_identity,
        **{key: report[key] for key in ("model_id", "source_revision", "quantization_profile", "semantic_digest")},
        "files": files,
    }
    validate_lock(lock)
    verify_identity(directory, lock)
    return lock


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and sha256_file(path) == entry["sha256"]


def verify_package(directory, lock):
    validate_lock(lock)
    for entry in lock["files"]:
        if not matches(directory / entry["path"], entry):
            raise ValueError(f"Size or SHA-256 mismatch for {entry['path']}")
    verify_identity(directory, lock)


def fetch_entry(base_url, staging, entry):
    destination = staging / entry["path"]
    partial = destination.with_name(destination.name + ".part")
    chunk = destination.with_name(destination.name + ".range")
    if any(p.is_symlink() for p in (destination.parent, destination, partial, chunk, chunk.with_suffix(".tmp"))):
        raise ValueError(f"Unexpected link in staging for {entry['path']}")
    if destination.exists():
        if not matches(destination, entry):
            raise ValueError(f"Invalid staged file {entry['path']}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = entry["bytes"]
    existing = partial.stat().st_size if partial.exists() else 0
    if existing > total:
        raise ValueError(f"Oversized partial for {entry['path']}")
    url = base_url.rstrip("/") + "/" + quote(entry["path"], safe="/")
    chunk.unlink(missing_ok=True)
    chunk.with_suffix(".tmp").unlink(missing_ok=True)
    for start, end in plan_ranges(total, existing, chunk_size=CHUNK_SIZE):
        download_range(url, start, end, chunk)
        with chunk.open("rb") as source, partial.open("ab") as target:
            shutil.copyfileobj(source, target, 1024 * 1024)
        chunk.unlink()
    if not matches(partial, entry):
        partial.unlink(missing_ok=True)
        raise ValueError(f"Size or SHA-256 mismatch for {entry['path']}")
    os.replace(partial, destination)


def install_package(directory, lock, base_url):
    validate_lock(lock)
    source = urlsplit(base_url)
    loopback = source.scheme == "http" and source.hostname in {"127.0.0.1", "::1"}
    if ((source.scheme != "https" and not loopback) or not source.hostname
            or source.username is not None or source.query or source.fragment):
        raise ValueError("Expected an HTTPS release directory URL or HTTP loopback")
    directory = directory.absolute()
    directory.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()[:16]
    staging = directory.with_name(f".{directory.name}.{key}.partial")
    with directory.with_name(f".{directory.name}.install.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if directory.exists() or directory.is_symlink():
            verify_package(directory, lock)
            return
        if staging.is_symlink():
            raise ValueError(f"Expected a local staging directory at {staging}")
        staging.mkdir(mode=0o700, exist_ok=True)
        for entry in lock["files"]:
            fetch_entry(base_url, staging, entry)
        verify_identity(staging, lock)
        staging.rename(directory)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("create-lock", "verify", "install"):
        command = commands.add_parser(name)
        command.add_argument("--directory", type=Path, required=True)
        if name != "create-lock":
            command.add_argument("--lock", type=Path, required=True)
        if name == "install":
            command.add_argument("--base-url", required=True)
    args = cli.parse_args()
    if args.command == "create-lock":
        print(json.dumps(create_lock(args.directory), indent=2))
        return
    lock = json.loads(args.lock.read_text())
    if args.command == "verify":
        verify_package(args.directory, lock)
    else:
        install_package(args.directory, lock, args.base_url)
    print(f"Verified preconverted package {lock['semantic_digest']} at {args.directory}")


if __name__ == "__main__":
    main()
