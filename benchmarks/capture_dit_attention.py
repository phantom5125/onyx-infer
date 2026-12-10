"""Capture the first H3 DiT block's native packed QKV and preparation tensors."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from ab_compare import case_request, macos_device
from onyx.artifacts import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=Path(".build/onyx-native"))
    parser.add_argument("--modulation-cache", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = case_request(args.case)
    width, height = request["size"]["width"], request["size"]["height"]
    seed = int(request["seed"])
    models = args.models.resolve()
    native = args.native_bin.resolve()
    tokenizer = Tokenizer.from_file(str(models / "tokenizer/tokenizer.json"))
    text = tokenizer.encode(request["prompt"], add_special_tokens=False).ids[:4096]
    if not text:
        parser.error("The request prompt produced no tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    environment = {name: value for name, value in os.environ.items() if not name.startswith("ONYX_")}
    with tempfile.TemporaryDirectory(prefix="onyx-attention-") as temporary:
        work = Path(temporary)
        text_args = []
        dit_args = []
        if args.reference:
            (work / "reference-request.json").write_text(json.dumps({
                "models": str(models), "prompt_ids": text, "seed": seed,
                "paths": [str(path.resolve()) for path in args.reference],
            }))
            subprocess.run([sys.executable, "-m", "onyx.reference.conditioning", work],
                           env=environment, check=True)
            text_args = ["--vision", work / "vision.safetensors"]
            dit_args = ["--references", work / "references.safetensors"]
        else:
            (work / "tokens.json").write_text(json.dumps({"ids": text, "count": len(text)}))
        noise = np.random.default_rng(seed).standard_normal((24, height // 16, width // 16), dtype=np.float32)
        save_file({"latent": noise}, str(work / "noise.safetensors"))
        profile = ["--profile", "performance", "--weights", "stream", "--prefetch-weights"]
        subprocess.run([native, "text", "--model", models / "text_encoder.onxpack",
                        "--tokens", work / "tokens.json", "--output", work / "embedding.safetensors",
                        *profile, *text_args], env=environment, check=True, stdout=subprocess.DEVNULL)
        process = subprocess.run([
            native, "dit", "--model", models / "transformer.onxpack",
            "--embedding", work / "embedding.safetensors", "--noise", work / "noise.safetensors",
            "--pdd", models / "pdd_fused_heads.safetensors", "--output", work / "latent.safetensors",
            "--width", str(width), "--height", str(height), "--modulation-cache", args.modulation_cache.resolve(),
            "--capture-attention", args.output.resolve(), *profile, *dit_args,
        ], env=environment, capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError(f"The native DiT capture failed: {process.stderr.strip()}")
    capture = json.loads(process.stdout)
    if capture.get("stage") != "dit-attention-capture":
        raise RuntimeError("The native runtime did not confirm H3 attention capture")
    capture.update(
        case=str(args.case), image_size=[width, height], seed=seed, native_sha256=sha256_file(native),
        device=macos_device(), references=[sha256_file(path) for path in args.reference],
        model_manifest_digest=json.loads((models / "package-report.json").read_text())["semantic_digest"],
        artifacts={path.name: sha256_file(path) for path in sorted(args.output.glob("*.safetensors"))},
    )
    (args.output / "capture.json").write_text(json.dumps(capture, indent=2) + "\n")
    print(json.dumps(capture, indent=2))


if __name__ == "__main__":
    main()
