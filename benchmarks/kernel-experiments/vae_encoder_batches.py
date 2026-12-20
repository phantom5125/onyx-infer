"""Check H3 reference VAE tile identity under the 1,536 MiB MLX cache policy."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from onyx.reference.vae_encoder import reference_moments, sample_reference
from onyx.reference.weights import Weights


def digest(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def measure(models, image, profile):
    mx.set_cache_limit(1536 << 20)
    result = {"size": image.size, "mlx": mx.__version__}
    batches = []

    # Inspect the private tile grid at return, without changing encoder arithmetic.
    def observe(frame, event, _):
        code = frame.f_code
        if event == "call" and code.co_name == "moments" and code.co_filename == reference_moments.__code__.co_filename:
            batches.append(frame.f_locals["tile"].shape)
        if event == "return" and code is reference_moments.__code__ and "raw" in frame.f_locals:
            raw = np.asarray(frame.f_locals["raw"])
            result.update(raw_shape=raw.shape, raw_sha256=digest(raw))

    weights = Weights(models / "vae/diffusion_pytorch_model.safetensors", resident=True)
    previous = sys.getprofile()
    try:
        if profile:
            sys.setprofile(observe)
        started = time.monotonic()
        moments = reference_moments(weights, image)
        result["seconds"] = time.monotonic() - started
    finally:
        if profile:
            sys.setprofile(previous)
        weights.close()

    if profile:
        if not batches or "raw_sha256" not in result:
            raise RuntimeError("Encoder internals changed. Check tile capture before comparing outputs.")
        result["batches"] = batches
    result.update(shape=moments.shape, dtype=str(moments.dtype), moments_sha256=digest(moments))
    stats = json.loads((models / "vae/config.json").read_text())
    for seed in (42, 43):
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
        result[f"latent_{seed}"] = digest(sample_reference(moments, stats, rng))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--fixture", choices=("landscape", "portrait"))
    parser.add_argument("--profile", action="store_true", help="Capture raw tiles and batch shapes outside timing runs")
    parser.add_argument("--compare", type=Path, help="Require identical tensors to a JSON result from the same mode")
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
    else:
        w, h = (1248, 1024) if args.fixture == "landscape" else (1024, 1248)
        image = Image.fromarray(np.random.default_rng(115).integers(0, 256, (h, w, 3), dtype=np.uint8))
    result = measure(args.models, image, args.profile)
    output = json.dumps(result, indent=2)
    print(output)
    if args.compare:
        expected = json.loads(args.compare.read_text())
        observed = json.loads(output)
        keys = ["size", "shape", "dtype", "moments_sha256", "latent_42", "latent_43"]
        if args.profile:
            keys.extend(["raw_shape", "raw_sha256"])
        differences = [key for key in keys if expected.get(key) != observed[key]]
        if differences:
            raise SystemExit("Encoder mismatch in " + ", ".join(differences))


if __name__ == "__main__":
    main()
