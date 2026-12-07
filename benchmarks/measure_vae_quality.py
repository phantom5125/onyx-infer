"""Measure RGB8 error, luminance SSIM and tile-overlap error for VAE PNGs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from onyx.artifacts import sha256_file
from onyx.native import VAE_NUMERIC_PATHS
from tools.ssim_check import ssim_channel


def overlap_pixels(pixels):
    tile, overlap, scale = 16, 4, 16
    length = pixels // scale
    mask = np.zeros(pixels, dtype=bool)
    if length <= tile:
        return mask
    stride = tile - overlap
    count = (length - overlap + stride - 1) // stride
    shortfall, remainder = divmod(stride * count + overlap - length, count - 1)
    start = 0
    for index in range(count - 1):
        next_start = start + stride - shortfall - (index < remainder)
        mask[next_start * scale:(start + tile) * scale] = True
        start = next_start
    return mask


def compare(reference, candidate):
    with Image.open(reference) as image:
        fp32 = np.asarray(image.convert("RGB"))
    with Image.open(candidate) as image:
        bf16 = np.asarray(image.convert("RGB"))
    if fp32.shape != bf16.shape:
        raise ValueError(f"Image shape mismatch: {fp32.shape} != {bf16.shape}")
    delta = np.abs(bf16.astype(np.int16) - fp32).astype(np.uint8)
    error = np.mean(np.square(delta, dtype=np.float32), dtype=np.float64)
    luma = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    height, width = fp32.shape[:2]
    overlap = overlap_pixels(height)[:, None] | overlap_pixels(width)[None, :]
    return {
        "size": [width, height],
        "png_sha256": {VAE_NUMERIC_PATHS["fp32"]: sha256_file(reference),
                       VAE_NUMERIC_PATHS["bf16-ffn"]: sha256_file(candidate)},
        "psnr_db": 10 * math.log10(255**2 / error) if error else None,
        "luminance_ssim": ssim_channel(fp32 @ luma, bf16 @ luma),
        "p99_rgb8_delta": float(np.percentile(delta, 99)),
        "max_rgb8_delta": int(delta.max()),
        "overlap_max_rgb8_delta": int(delta[overlap].max()) if overlap.any() else None,
        "interior_max_rgb8_delta": int(delta[~overlap].max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    print(json.dumps(result, indent=2))
    if ((result["psnr_db"] is not None and result["psnr_db"] < 40)
            or result["luminance_ssim"] < 0.99 or result["p99_rgb8_delta"] > 3):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
