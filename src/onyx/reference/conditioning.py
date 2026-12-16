"""Prepare H3's ordered vision features and reference latent patches."""

import hashlib
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from onyx.artifacts import sha256_file
from onyx.conditioning_cache import cache_key, load_entry, store_entry
from onyx.reference.vae_encoder import encode_reference, reference_moments, sample_reference
from onyx.reference.vision import reference_size, visual_features
from onyx.reference.vision_cache import (
    FEATURE_NAMES, file_identity, load_vision_cache, store_vision_cache, vision_cache_identity,
)
from onyx.reference.weights import Weights


def posterior_identity(vae_identity, stats):
    # Share the vision fingerprint for image preprocessing, MLX and device identity.
    return cache_key({
        "version": "h3-vae-moments-v1",
        "backend": vision_cache_identity(vae_identity).hex(),
        "config": stats,
        "sources": [sha256_file(Path(__file__).with_name(name)) for name in ("vae_encoder.py", "vae.py")],
    })


def cached_moments(vae, rgb, directory, identity, digest, weights_id):
    width, height = reference_size(rgb, 2048)
    shape = (height // 16, width // 16, 48)
    length = int(np.prod(shape)) * 4
    key = cache_key([identity, digest.hex(), shape])
    payload = load_entry(directory, key, length)
    if payload is not None and len(payload) == length:
        return np.frombuffer(payload, dtype=np.float32).reshape(shape), "hit"
    moments = reference_moments(vae, rgb)
    if (moments.shape == shape and moments.dtype == np.float32
            and file_identity(vae.path.stat()) == weights_id
            and store_entry(directory, key, moments.tobytes())):
        return moments, "miss"
    return moments, "write_failed"


def prepare(models, work, prompt_ids, paths, seed, vision_cache=None, vae_cache=None):
    tokenizer = Tokenizer.from_file(str(models / "tokenizer/tokenizer.json"))
    ids, positions, tags, visual_rows, grids = [], [], [], [], []
    features = {name: [] for name in FEATURE_NAMES}
    patches = []
    position = 0

    def append_text(tokens, tag=1):
        nonlocal position
        ids.extend(tokens)
        positions.extend((offset, offset, offset) for offset in range(position, position + len(tokens)))
        tags.extend([tag] * len(tokens))
        position += len(tokens)

    latent_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    latent_rng = np.random.default_rng(latent_seed)
    noise_rng = np.random.default_rng(noise_seed)
    vision_path = models / "text_encoder.onxpack"
    weights_identity = file_identity(vision_path.stat()) if vision_cache is not None else None
    cache_identity = vision_cache_identity(weights_identity) if weights_identity is not None else None
    vision = None
    cache_hits = 0
    vae = Weights(models / "vae/diffusion_pytorch_model.safetensors", resident=True)
    statuses = []
    try:
        stats = json.loads((models / "vae/config.json").read_text())
        if vae_cache is not None:
            vae_id = file_identity(os.fstat(vae.file.fileno()))
            identity = posterior_identity(vae_id, stats)
        for number, path in enumerate(paths, 1):
            entry = None
            digest = None
            with Path(path).open("rb") as stream:
                if cache_identity is not None or vae_cache is not None:
                    image_identity = file_identity(os.fstat(stream.fileno()))
                    digest = hashlib.file_digest(stream, "sha256").digest()
                    stream.seek(0)
                with Image.open(stream) as image:
                    short, long = sorted(image.size)
                    if short < 128 or long > 8192 or long > short * 4:
                        raise ValueError(f"Reference {number} must be 128–8192 pixels per side, up to 4:1")
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    if digest is not None and file_identity(os.fstat(stream.fileno())) != image_identity:
                        digest = None
                    if digest is not None and cache_identity is not None:
                        key = hashlib.sha256(cache_identity + digest).hexdigest()
                        entry = vision_cache / f"vision-{key}.npz"
            append_text(tokenizer.encode(f"Picture {number}: ", add_special_tokens=False).ids)
            append_text([151652], tag=0)
            cached = load_vision_cache(entry) if entry is not None else None
            if cached is None:
                if vision is None:
                    vision = Weights(vision_path, resident=True)
                merged, deepstack, grid = visual_features(vision, rgb)
                visual = [value.astype(mx.bfloat16) for value in (merged, *deepstack)]
                mx.eval(*visual)
                if entry is not None and file_identity(vision_path.stat()) == weights_identity:
                    store_vision_cache(entry, [np.asarray(value.view(mx.uint16)) for value in visual], grid)
            else:
                visual, grid = cached
                cache_hits += 1
            rows, columns = grid
            count = rows * columns
            visual_rows.extend(range(len(ids), len(ids) + count))
            ids.extend([151655] * count)
            positions.extend((position, position + y, position + x)
                             for y in range(rows) for x in range(columns))
            tags.extend([0] * count)
            position += max(rows, columns)
            append_text([151653], tag=0)
            for key, value in zip(features, visual, strict=True):
                features[key].append(value)
            if vae_cache is not None and digest is not None:
                moments, status = cached_moments(vae, rgb, vae_cache, identity, digest, vae_id)
                statuses.append(status)
                latent = np.asarray(sample_reference(moments, stats, latent_rng))
                del moments
            else:
                if vae_cache is not None:
                    statuses.append("bypassed")
                latent = np.asarray(encode_reference(vae, rgb, stats, latent_rng))
            channels, height, width = latent.shape
            rows, columns = height // 2, width // 2
            grids.append((rows, columns))
            latent = 0.999 * latent + 0.001 * noise_rng.standard_normal(latent.shape, dtype=np.float32)
            packed = latent.reshape(channels, rows, 2, columns, 2).transpose(1, 3, 0, 2, 4)
            patches.append(mx.array(packed.reshape(rows * columns, channels * 4)))
            print(f"Encoded reference {number}/{len(paths)}", file=sys.stderr, flush=True)
    finally:
        if vision is not None:
            vision.close()
        vae.close()
    if vision_cache is not None:
        print(f"Reference vision cache: {cache_hits}/{len(paths)} hits", file=sys.stderr, flush=True)
    if vae_cache is not None:
        (work / "reference-vae-cache.json").write_text(json.dumps(statuses))
    append_text(prompt_ids)
    (work / "tokens.json").write_text(json.dumps({"ids": ids, "count": len(ids)}))
    mx.save_safetensors(str(work / "vision.safetensors"), {
        "positions": mx.array(positions, dtype=mx.int32),
        "rows": mx.array(visual_rows, dtype=mx.int32),
        **{key: mx.concatenate(values, axis=0) for key, values in features.items()},
    })
    mx.save_safetensors(str(work / "references.safetensors"), {
        "text_tags": mx.array(tags, dtype=mx.int32),
        "grids": mx.array(grids, dtype=mx.int32),
        "patches": mx.concatenate(patches, axis=0),
    })


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    request = json.loads((directory / "reference-request.json").read_text())
    cache = request.get("vision_cache")
    vae_cache = request.get("vae_cache")
    prepare(Path(request["models"]), directory, request["prompt_ids"], request["paths"], request["seed"],
            Path(cache) if cache else None, Path(vae_cache) if vae_cache else None)
