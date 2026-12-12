"""Compare matched dense and block-sparse H3 renders on the luminance plane."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from onyx.artifacts import sha256_file
from tools.ssim_check import ssim_channel


def compare(dense, sparse):
    luma = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
    with Image.open(dense) as image:
        reference = np.asarray(image.convert("RGB")) @ luma
    with Image.open(sparse) as image:
        candidate = np.asarray(image.convert("RGB")) @ luma
    if reference.shape != candidate.shape or min(reference.shape) < 64:
        raise ValueError("Attention quality comparison needs matching images at least 64 pixels wide and high")
    return {
        "size": [reference.shape[1], reference.shape[0]],
        "png_sha256": {"dense": sha256_file(dense), "block-sparse": sha256_file(sparse)},
        "luminance_ssim": ssim_channel(reference, candidate),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("block_sparse", type=Path)
    args = parser.parse_args()
    result = compare(args.dense, args.block_sparse)
    print(json.dumps(result, indent=2))
    if not 0.95 <= result["luminance_ssim"] <= 1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
