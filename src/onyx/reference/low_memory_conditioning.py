"""Run uncached low-memory conditioning with a process-local MLX cache policy."""

import json
import sys
from pathlib import Path

import mlx.core as mx

from onyx.reference.conditioning import prepare


def main(directory: Path):
    request = json.loads((directory / "reference-request.json").read_text())
    device = mx.device_info()
    if device.get("device_name") == "Apple M5 Max" and device.get("memory_size") == 36 << 30:
        # Two images can reuse more free buffers while staying below the measured DiT peak.
        limit_mib = 4096 if len(request["paths"]) == 2 else 1536
        mx.set_cache_limit(limit_mib << 20)
    prepare(Path(request["models"]), directory, request["prompt_ids"], request["paths"], request["seed"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
