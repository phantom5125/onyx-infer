import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="onyx native-generate-video")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--frames", type=int, default=107)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--native-bin", type=Path, default=ROOT / ".build/onyx-h3-native")
    parser.add_argument("--profile", default="max-quality")
    parser.add_argument("--weights", choices=("stream",), default="stream")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--ffprobe", type=Path)
    parser.add_argument("--info", action="store_true")
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    binary = args.native_bin.resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Native H3 executable not found: {binary}")
    models = args.models.resolve()
    command = [
        str(binary), "--models", str(models), "--weights", args.weights,
        "--profile", args.profile,
    ]
    if args.ffmpeg:
        command.extend(["--ffmpeg", str(args.ffmpeg.resolve())])
    if args.ffprobe:
        command.extend(["--ffprobe", str(args.ffprobe.resolve())])
    if args.info:
        command.extend(["--info", "1"])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        print(result.stdout, end="")
        return

    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="onyx-h3-video-") as temporary:
        generated = Path(temporary) / "output.mp4"
        command.extend([
            "--prompt", args.prompt, "--output", str(generated),
            "--width", str(args.width), "--height", str(args.height),
            "--frames", str(args.frames), "--steps", str(args.steps), "--seed", str(args.seed),
        ])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Native H3 generation failed: {result.stderr.strip()}")
        if not generated.is_file():
            raise RuntimeError("Native H3 exited successfully without producing MP4 output")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        partial = args.output.with_suffix(args.output.suffix + ".part")
        shutil.copyfile(generated, partial)
        os.replace(partial, args.output)
    details = json.loads(result.stdout)
    details["launcher_total_seconds"] = time.monotonic() - began
    details["stage_logs"] = {"native": result.stderr}
    details["output"] = str(args.output)
    print(json.dumps(details))


if __name__ == "__main__":
    main()
