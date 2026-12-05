import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from run_h3_native import run_once as run_onyx_once


ROOT = Path(__file__).resolve().parents[1]
H3C_REVISION = "8974cc055ea9c02fcd14cc27dfda3e1027c05153"


def run_h3c_once(output_root, case_path, models, binary, mode, target, ffmpeg, ffprobe):
    case = json.loads(case_path.read_text())
    request = case["request"]
    command = [
        sys.executable, "-m", "onyx.replay",
        "--case", str(case_path), "--output-root", str(output_root),
        "--output-name", "output.mp4", "--backend-version", f"h3.c@{H3C_REVISION}",
        "--plan-id", f"h3c.{mode}.50-layer-euler.v1",
        "--numeric-profile", "h3c-bf16-fp32-sensitive" if mode == "stream" else "h3c-default-mixed-precision",
        "--rng-algorithm", "h3.pcg32xshrr.box_muller.v1",
        "--rng-version", f"h3.c@{H3C_REVISION}", "--cache-state", "unspecified",
        "--resolved-source-revision", request["model"]["source_revision"],
    ]
    if target is not None:
        command.extend(["--target", str(target)])
    command.extend([
        "--", str(binary), "-d", str(models), "-p", request["prompt"],
        "--width", str(request["size"]["width"]), "--height", str(request["size"]["height"]),
        "--frames", str(request["video"]["frames"]), "--steps", str(request["video"]["steps"]),
        "--seed", str(request["seed"]), "--layers", "50", "--reuse", "1",
        "--profile", "-o", "{output}",
    ])
    if mode == "stream":
        command.extend([
            "--ssd-streaming", "--use-slower-bf16-mlp", "--use-slower-bf16-qkv",
            "--use-slower-bf16-attention-output",
        ])
    environment = os.environ.copy()
    if ffmpeg:
        environment["H3_FFMPEG"] = str(ffmpeg)
    if ffprobe:
        environment["H3_FFPROBE"] = str(ffprobe)
    result = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    run = json.loads(result.stdout)
    record_path = Path(run["run_record"])
    record = json.loads(record_path.with_suffix(".json").read_text())
    run["stage_seconds"] = {
        stage["stage"]["stage_id"]: int(stage["wall_time_ns"]) / 1e9
        for stage in record["stages"]
    }
    return run


def median(runs, engine, field="seconds"):
    return statistics.median(run[field] for run in runs if run["engine"] == engine)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=ROOT / "benchmarks/requests/h3-t2va-768.json")
    parser.add_argument("--models", type=Path, default=ROOT / "artifacts/models/h3-video-w4")
    parser.add_argument("--h3c-models", type=Path, default=ROOT / "artifacts/models/h3-video-source")
    parser.add_argument("--native-bin", type=Path, default=ROOT / ".build/onyx-h3-native")
    parser.add_argument("--h3c-bin", type=Path, default=ROOT / "external/h3-c-reference/h3")
    parser.add_argument("--target", type=Path, default=ROOT / "config/targets/m5-max-36gb.json")
    parser.add_argument("--ffmpeg", type=Path, default=ROOT / "artifacts/tools/ffmpeg/ffmpeg")
    parser.add_argument("--ffprobe", type=Path, default=ROOT / "artifacts/tools/ffmpeg/ffprobe")
    parser.add_argument("--h3c-mode", choices=("stream", "best"), default="stream")
    parser.add_argument("--rotations", type=int, default=3)
    parser.add_argument("--label", default="abba")
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if args.rotations < 3:
        parser.error("--rotations must be at least 3 for ABBA evidence")
    for path in (args.models, args.h3c_models, args.native_bin, args.h3c_bin, args.ffmpeg):
        if not path.exists():
            raise FileNotFoundError(f"H3 comparison input is missing: {path}")
    output_root = ROOT / "artifacts/benchmarks/h3-video-comparison"
    for index in range(args.warmups):
        run_onyx_once(output_root / "warmup", "warmup.onyx", args.case, args.models, args.native_bin, args.target, args.ffmpeg)
        run_h3c_once(output_root / "warmup", args.case, args.h3c_models, args.h3c_bin, args.h3c_mode, args.target, args.ffmpeg, args.ffprobe)
    runs = []
    for _ in range(args.rotations):
        for engine in ("onyx", "h3c", "h3c", "onyx"):
            if engine == "onyx":
                run = run_onyx_once(output_root, "h3.fl2va.w4.two-slot-stream.v1", args.case, args.models, args.native_bin, args.target, args.ffmpeg)
            else:
                run = run_h3c_once(output_root, args.case, args.h3c_models, args.h3c_bin, args.h3c_mode, args.target, args.ffmpeg, args.ffprobe)
            run["engine"] = engine
            runs.append(run)
    onyx_seconds = median(runs, "onyx")
    h3c_seconds = median(runs, "h3c")
    ratio = onyx_seconds / h3c_seconds
    summary = {
        "protocol": "onyx.h3-video-comparison.v1",
        "label": args.label,
        "case_id": json.loads(args.case.read_text())["case_id"],
        "h3c_revision": H3C_REVISION,
        "h3c_mode": args.h3c_mode,
        "order": "ABBA",
        "rotations": args.rotations,
        "onyx_seconds_median": onyx_seconds,
        "h3c_seconds_median": h3c_seconds,
        "onyx_over_h3c": ratio,
        "parity_threshold": 1.05,
        "parity": ratio <= 1.05,
        "onyx_peak_bytes_max": max(run["peak_bytes"] for run in runs if run["engine"] == "onyx"),
        "h3c_peak_bytes_max": max(run["peak_bytes"] for run in runs if run["engine"] == "h3c"),
        "onyx_outputs_identical": len({run["output_sha256"] for run in runs if run["engine"] == "onyx"}) == 1,
        "h3c_outputs_identical": len({run["output_sha256"] for run in runs if run["engine"] == "h3c"}) == 1,
        "runs": runs,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / f"{args.label}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))
    if not summary["onyx_outputs_identical"] or not summary["h3c_outputs_identical"]:
        raise RuntimeError("Non-deterministic output in H3 comparison")


if __name__ == "__main__":
    main()
