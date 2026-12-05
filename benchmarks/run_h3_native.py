import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_once(output_root, plan_id, case_path, models, native_bin=None, target=None, ffmpeg=None):
    package = json.loads((models / "package-report.json").read_text())
    command = [
        sys.executable, "-m", "onyx.replay",
        "--case", str(case_path),
        "--output-root", str(output_root),
        "--output-name", "output.mp4",
        "--backend-version", "onyx-h3-native-w4-stream",
        "--plan-id", plan_id,
        "--numeric-profile", "h3-video-w4a16-fp32accum",
        "--quantization-profile", "onyx-w4s64-linear-v1",
        "--resolved-source-revision", package["source_revision"],
        "--manifest-digest", package["semantic_digest"],
        "--rng-algorithm", "h3.pcg32xshrr.box_muller.v1",
        "--rng-version", "h3.c@8974cc055ea9c02fcd14cc27dfda3e1027c05153",
        "--cache-state", "unspecified",
        "--", sys.executable, "-m", "onyx.h3_native",
        "--models", str(models),
        "--native-bin", str(native_bin or ROOT / ".build/onyx-h3-native"),
        "--output", "{output}", "--prompt", "{prompt}",
        "--width", "{width}", "--height", "{height}", "--frames", "{frames}",
        "--steps", "{steps}", "--seed", "{seed}", "--weights", "stream",
    ]
    if target is not None:
        command[3:3] = ["--target", str(target)]
    if ffmpeg is not None:
        command.extend(["--ffmpeg", str(ffmpeg)])
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    run = json.loads(result.stdout)
    record_path = Path(run["run_record"])
    record = json.loads(record_path.with_suffix(".json").read_text())
    run["stage_seconds"] = {
        stage["stage"]["stage_id"]: int(stage["wall_time_ns"]) / 1e9
        for stage in record["stages"]
    }
    for line in (record_path.parent / "process.log").read_text().splitlines():
        try:
            details = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "stage_seconds" in details:
            run["backend"] = details
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--plan-id", default="h3.fl2va.w4.two-slot-stream.v1")
    parser.add_argument("--case", type=Path, default=ROOT / "benchmarks/requests/h3-t2va-768.json")
    parser.add_argument("--models", type=Path, default=ROOT / "artifacts/models/h3-video-w4")
    parser.add_argument("--native-bin", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--ffmpeg", type=Path)
    args = parser.parse_args()
    output_root = ROOT / "artifacts/benchmarks/onyx-native-h3-video"
    runs = [
        run_once(output_root, args.plan_id, args.case, args.models, args.native_bin, args.target, args.ffmpeg)
        for _ in range(args.runs)
    ]
    latest = {"run": runs[-1]}
    (output_root / "latest.json").write_text(json.dumps(latest, indent=2) + "\n")
    summary = {
        "label": args.label,
        "plan_id": args.plan_id,
        "case_id": json.loads(args.case.read_text())["case_id"],
        "runs": runs,
        "seconds_median": statistics.median(item["seconds"] for item in runs),
        "peak_bytes_max": max(item["peak_bytes"] for item in runs),
        "all_outputs_identical": len({item["output_sha256"] for item in runs}) == 1,
    }
    (output_root / f"{args.label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
