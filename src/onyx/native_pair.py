"""Generate two independent H3 images with a single streamed encoder pass."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata

from tokenizers import Tokenizer

from onyx import native
from onyx.artifacts import sha256_file
from onyx.conditioning_cache import valid_embedding
from onyx.quantize import PackReader


@dataclass(frozen=True)
class PreparedText:
    ids: list[int]
    binary_digest: str
    path: Path
    digest: str

    def install(self, ids, binary_digest, destination):
        if ids != self.ids or binary_digest != self.binary_digest or sha256_file(self.path) != self.digest:
            raise ValueError("Prepared text no longer matches the request")
        shutil.copyfile(self.path, destination)


def check_models(models):
    for relative in ("pdd_fused_heads.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"):
        if not (models / relative).is_file():
            raise ValueError(f"Missing H3 component {relative}")
    for component, tensor, shape in (
        ("text_encoder", "model.language_model.layers.0.self_attn.q_proj.weight", [8192, 5120]),
        ("transformer", "blocks.0.attn.qkv_proj.weight", [21504, 5376]),
    ):
        pack = PackReader(models / f"{component}.onxpack")
        q = pack.header.get("quantization", {})
        spec = pack.tensors.get(tensor, {})
        if (pack.header.get("source_component") != component or not pack.header.get("complete_component")
                or q.get("bits") != 4 or q.get("group_size") != 64 or q.get("scale_dtype") != "F32"
                or spec.get("shape") != shape or spec.get("dtype") != "Q4S64"):
            raise ValueError(f"Expected a complete H3 W4S64 {component} pack")
        payload_bytes = pack.path.stat().st_size - pack.data_begin
        for entry in pack.tensors.values():
            fields = ("data_offsets", "scale_offsets") if entry["dtype"] == "Q4S64" else ("data_offsets",)
            for field in fields:
                start, end = entry[field]
                if not 0 <= start < end <= payload_bytes:
                    raise ValueError(f"Invalid {field} in {component} pack")


def validate_outputs(outputs, models, binary):
    # Resolve existing parent symlinks and the common case-insensitive macOS aliases.
    def key(path):
        return unicodedata.normalize("NFD", str(path.resolve())).casefold()

    first, second = outputs
    if key(first) == key(second) or (first.exists() and second.exists() and first.samefile(second)):
        raise ValueError("Use two different output files")
    if any(key(path) == key(parent) for path, other in ((first, second), (second, first))
           for parent in other.parents):
        raise ValueError("An output file cannot also be an output directory")
    for path in outputs:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular output file at {path}")
        if (Path(key(path)).is_relative_to(Path(key(models))) or key(path) == key(binary)
                or (path.exists() and binary.exists() and path.samefile(binary))):
            raise ValueError("Keep outputs separate from the model and native executable")
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent):
            pass


def prepare(args, work):
    if not args.native_bin.is_file():
        raise ValueError(f"Native executable not found at {args.native_bin}")
    check_models(args.models)
    tokenizer = Tokenizer.from_file(str(args.models / "tokenizer/tokenizer.json"))
    inputs = [tokenizer.encode(prompt, add_special_tokens=False).ids[:4096] for prompt in args.prompt]
    if not all(inputs):
        raise ValueError("Both prompts must contain tokens")
    for i, ids in enumerate(inputs):
        (work / f"{i}.json").write_text(json.dumps({"ids": ids, "count": len(ids)}))
    binary_digest = sha256_file(args.native_bin)
    # A separate stage makes older binaries fail before any generation.
    command = [args.native_bin, "text-pair", "--model", args.models / "text_encoder.onxpack",
               "--work", work, "--profile", "performance", "--weights", "stream", "--prefetch-weights"]
    env = {key: value for key, value in os.environ.items() if not key.startswith("ONYX_")}
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    if result.returncode:
        raise RuntimeError(f"Native text-pair failed. Check the native build. {result.stderr.strip()}")
    details = native.verify_stage_echo("text-pair", result.stdout, "performance", "stream")
    if (details.get("tokens") != list(map(len, inputs)) or details.get("q4_mpsgraph_f32") != [350, 350]
            or not details.get("graph_batch") or not details.get("prefetch_weights")
            or details.get("prefetch_depth") != 1 or details.get("weight_read_bytes") != 13_714_457_600):
        raise RuntimeError("Native build did not confirm both text encodings")
    slots = []
    for i, ids in enumerate(inputs):
        path = work / f"{i}.embedding"
        if not valid_embedding(path.read_bytes(), len(ids)):
            raise RuntimeError(f"Invalid embedding for item {i + 1}")
        slots.append(PreparedText(ids, binary_digest, path, sha256_file(path)))
    return details, slots


def generate_one(args, index, slot, work):
    staging = work / f"{index}.png"
    command = ["--priority", "performance", "--models", str(args.models), "--native-bin", str(args.native_bin),
               f"--prompt={args.prompt[index]}", "--seed", str(args.seed[index]), "--output", str(staging)]
    if args.modulation_cache:
        command.extend(["--modulation-cache", str(args.modulation_cache)])
    result = native.generate(command, prepared_text=slot)
    target = args.output[index]
    # Stage a complete file on the destination filesystem before replacing an existing PNG.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / "image.png"
        shutil.copyfile(staging, partial)
        os.replace(partial, target)
    return {"embedding_sha256": slot.digest, "latent_sha256": result["dit_measurements"]["latent_sha256"],
            "stage_seconds": result["stage_seconds"], "dit_execution": result["dit_execution"],
            "vae_numeric_path": result["vae_numeric_path"]}


def run(args):
    start = time.monotonic()
    jobs = [{"output": str(path), "seed": seed, "status": "pending"} for path, seed in zip(args.output, args.seed)]
    report = {"jobs": jobs, "priority": "performance", "size": [1024, 1024], "text_cache": "disabled"}
    current = None
    try:
        validate_outputs(args.output, args.models, args.native_bin)
        with tempfile.TemporaryDirectory(prefix="onyx-pair-") as tmp:
            details, slots = prepare(args, Path(tmp))
            report.update(text_pair=details, native_binary_sha256=slots[0].binary_digest)
            for i, slot in enumerate(slots):
                current = jobs[i]
                current.update(generate_one(args, i, slot, Path(tmp)))
                current.update(status="completed", published_seconds=time.monotonic() - start)
                current = None
    except (Exception, KeyboardInterrupt) as exc:
        for job in jobs:
            if job["status"] == "pending":
                job["status"] = "failed" if job is current else "skipped"
        report["error"] = "Interrupted" if isinstance(exc, KeyboardInterrupt) else str(exc) or type(exc).__name__
    report["total_seconds"] = time.monotonic() - start
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="onyx native-pair", description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=native.ROOT / ".build/onyx-native")
    parser.add_argument("--modulation-cache", type=Path)
    parser.add_argument("--prompt", action="append", required=True, help="Repeat twice, in output order")
    parser.add_argument("--output", action="append", type=Path, required=True, help="Repeat twice for separate PNGs")
    parser.add_argument("--seed", action="append", type=int, help="Repeat twice or omit for two seeds of 42")
    args = parser.parse_args(argv)
    args.models = args.models.resolve()
    args.native_bin = args.native_bin.resolve()
    args.seed = args.seed or [42, 42]
    if any(len(values) != 2 for values in (args.prompt, args.output, args.seed)) or min(args.seed) < 0:
        parser.error("Expected two prompts, two outputs and optionally two nonnegative seeds")
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        report = run(args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(report))
    if "error" in report:
        print(report["error"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
