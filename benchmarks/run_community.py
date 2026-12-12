"""Replay a pinned H3 request through the external h3-image-mlx runtime."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from onyx.artifacts import canonical_json


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks/requests/teapot-1024.json"
OUT = ROOT / "artifacts/benchmarks/community-h3"
COMMUNITY = ROOT / "external/h3-image-mlx"
MODELS = ROOT / "artifacts/models/community-int8"
TARGET = ROOT / "config/targets/m5-max-36gb.json"
REVISION = "eccdf321cf009e7c636253f7a3a477f076b8314c"


def read_command(*command):
    return subprocess.check_output(command, text=True).strip()


def checked_target(path, output):
    target = json.loads(path.read_text())
    actual = {
        "model_identifier": read_command("sysctl", "-n", "hw.model"),
        "chip": read_command("sysctl", "-n", "machdep.cpu.brand_string"),
        "physical_memory_bytes": int(read_command("sysctl", "-n", "hw.memsize")),
    }
    for field, value in actual.items():
        if target[field] != value:
            raise ValueError(f"Target {target['target_id']} requires {field}={target[field]!r}, observed {value!r}")
    target["macos_version"] = read_command("sw_vers", "-productVersion")
    target["macos_build"] = read_command("sw_vers", "-buildVersion")
    path = output / "target.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(target, indent=2) + "\n")
    return target, path


def missing_files(models, manifest):
    return [
        entry for entry in manifest["files"]
        if not (models / entry["path"]).is_file() or (models / entry["path"]).stat().st_size != entry["bytes"]
    ]


def run(args, target_path, manifest, numpy_version, expected=None):
    runner = args.community / ".venv/bin/h3-image-mlx"
    command = [
        sys.executable, "-m", "onyx.replay",
        "--case", str(args.case), "--output-root", str(args.output), "--target", str(target_path),
        "--backend-version", REVISION,
        "--plan-id", f"community.w8a8.{args.dit_mode}",
        "--numeric-profile", "community.w8a8.fp16-bf16",
        "--quantization-profile", "comfy.int8-convrot.v1",
        "--resolved-source-revision", manifest["revision"],
        "--manifest-digest", hashlib.sha256(canonical_json(manifest["files"])).hexdigest(),
        "--rng-algorithm", "numpy.pcg64.standard_normal",
        "--rng-version", numpy_version,
        "--cache-state", "unspecified",
    ]
    if expected:
        command += ["--expect-output-sha256", expected]
    command += [
        "--", str(runner), "generate", "--models", str(args.models), "--output", "{output}",
        "{references}", "--prompt", "{prompt}", "--width", "{width}", "--height", "{height}", "--seed", "{seed}",
        "--backend", "w8a8", "--dit-mode", args.dit_mode, "--metrics", "{run_dir}/community-metrics.json",
    ]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "ONYX_REPLAY": "1"})
    if not process.stdout:
        raise RuntimeError(process.stderr.strip() or "Replay produced no result")
    result = json.loads(process.stdout)
    run_dir = Path(result["run_record"]).parent
    record = json.loads((run_dir / "run.json").read_text())
    counters = {item["name"]: int(item.get("value", 0)) for item in record["metrics"]}
    result["peak_rss_bytes"] = counters["process_peak_rss"] or None
    result["peak_physical_footprint_bytes"] = counters["process_peak_physical_footprint"] or None
    result["swap_delta_bytes"] = counters["swap_used_after"] - counters["swap_used_before"]
    metrics = run_dir / "community-metrics.json"
    if metrics.is_file():
        result["community_metrics"] = str(metrics)
    if process.returncode or result["return_code"]:
        result["process_log"] = str(run_dir / "process.log")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE)
    parser.add_argument("--community", type=Path, default=COMMUNITY)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--dit-mode", choices=("resident", "stream"), default="resident")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmups < 0:
        parser.error("--runs must be positive and --warmups nonnegative")
    for key in ("case", "community", "models", "target", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if not args.community.is_dir():
        parser.error(f"Missing external checkout {args.community}")
    revision = read_command("git", "-C", str(args.community), "rev-parse", "HEAD")
    tracked_changes = read_command("git", "-C", str(args.community), "status", "--porcelain", "--untracked-files=no")
    if revision != REVISION or tracked_changes:
        parser.error(f"Expected a clean external checkout at {REVISION}")
    manifest = json.loads((args.community / "src/h3_image_mlx/weights.json").read_text())
    missing = missing_files(args.models, manifest)
    if missing:
        size = sum(entry["bytes"] for entry in missing)
        parser.error(f"Missing or wrong-sized pinned weights in {args.models}: {len(missing)} files ({size:,} bytes)")
    runner = args.community / ".venv/bin/h3-image-mlx"
    if not runner.is_file():
        parser.error(f"Missing external executable {runner}")
    try:
        target, target_path = checked_target(args.target, args.output)
    except ValueError as error:
        parser.error(str(error))
    subprocess.run([str(runner), "verify", "--models", str(args.models)], check=True)
    numpy_version = read_command(str(args.community / ".venv/bin/python"), "-c", "import numpy; print(numpy.__version__)")
    case = json.loads(args.case.read_text())
    runs = []
    expected = None
    for index in range(args.warmups + args.runs):
        print(f"Community generation {index+1}/{args.warmups+args.runs}", flush=True)
        sample = run(args, target_path, manifest, numpy_version, expected)
        sample["sample_kind"] = "first_after_verification" if index == 0 else "subsequent_fresh_cli"
        sample["warmup"] = index < args.warmups
        runs.append(sample)
        if sample["return_code"]:
            break
        expected = sample["output_sha256"]
    measured = [value for value in runs if not value["warmup"] and not value["return_code"]]
    seconds = [item["seconds"] for item in measured]
    observation = {
        "case_id": case["case_id"],
        "request": case["request"],
        "implementation": "Anionex/h3-image-mlx",
        "implementation_revision": REVISION,
        "weights_source": f"{manifest['preferred_source']} {manifest['repo']}",
        "weights_revision": manifest["revision"],
        "weights_manifest_digest": hashlib.sha256(canonical_json(manifest["files"])).hexdigest(),
        "precision": "INT8 ConvRot W8A8",
        "dit_mode": args.dit_mode,
        "target_id": target["target_id"],
        "target": target,
        "warmups": args.warmups,
        "measured_runs": len(measured),
        "process_model": "fresh CLI per run; weights verified first; OS page cache not purged",
        "seconds_median": statistics.median(seconds) if seconds else None,
        "seconds_max": max(seconds, default=None),
        "seconds_p95": sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1] if seconds else None,
        "peak_bytes_max": max((item["peak_bytes"] for item in measured), default=None),
        "memory_scope": "sampled process tree; peak_bytes falls back to RSS when physical footprint is unavailable",
        "all_outputs_identical": bool(expected) and all(
            not item["return_code"] and item["output_sha256"] == expected for item in runs
        ),
        "output_rgb_or_png_hash_scope": "PNG file SHA-256",
        "runs": runs,
    }
    (args.output / "summary.json").write_text(json.dumps(observation, indent=2) + "\n")
    print(json.dumps({key: value for key, value in observation.items() if key != "runs"}, indent=2))
    return 1 if any(item["return_code"] for item in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
