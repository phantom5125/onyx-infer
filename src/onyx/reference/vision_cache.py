"""Local cache of the prompt-independent part of H3 reference conditioning."""

import fcntl
import hashlib
import os
import platform
import stat
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import mlx.core as mx
import numpy as np
from PIL import __version__ as pillow_version

from onyx.artifacts import canonical_json

FEATURE_NAMES = ("vision", "deepstack_0", "deepstack_1", "deepstack_2")
CACHE_BYTES = 512 * 1024 * 1024


def file_identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def vision_cache_identity(weights_identity) -> bytes:
    # Local file identity avoids hashing the complete pack for each reference edit.
    return canonical_json({
        "schema": "h3-vision-cache-v1",
        "weights": [str(value) for value in weights_identity],
        "mlx": mx.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "macos": platform.mac_ver()[0],
        "gpu": mx.device_info().get("architecture"),
        "device": str(mx.default_device()),
        "implementation": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("conditioning.py", "vision.py", "weights.py")
        },
    })


def load_vision_cache(path: Path):
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as stored:
            grid = stored["grid"]
            if grid.shape != (2,) or grid.dtype != np.int32 or np.any(grid <= 0):
                return None
            rows, columns = map(int, grid)
            tensors = [stored[name] for name in FEATURE_NAMES]
            shape = tensors[0].shape
            if len(shape) != 2 or shape[0] != rows * columns or shape[1] == 0 or any(
                value.dtype != np.uint16 or value.shape != shape for value in tensors
            ):
                return None
        return [mx.array(value).view(mx.bfloat16) for value in tensors], (rows, columns)
    except (OSError, TypeError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def store_vision_cache(path: Path, tensors, grid):
    if sum(tensor.nbytes for tensor in tensors) >= CACHE_BYTES:
        return
    temporary = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez(stream, grid=np.asarray(grid, dtype=np.int32), **{
                name: tensor
                for name, tensor in zip(FEATURE_NAMES, tensors, strict=True)
            })
        used = temporary.stat().st_size
        if used > CACHE_BYTES:
            return
        with (path.parent / ".write-lock").open("ab") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            entries = []
            for entry in path.parent.glob("vision-" + "[0-9a-f]" * 64 + ".npz"):
                if entry == path:
                    continue
                info = entry.lstat()
                if stat.S_ISREG(info.st_mode):
                    entries.append((info.st_mtime_ns, info.st_size, entry))
            for _, size, entry in sorted(entries, reverse=True):
                if used + size > CACHE_BYTES:
                    entry.unlink(missing_ok=True)
                else:
                    used += size
            os.replace(temporary, path)
    except OSError:
        # A cache write or eviction failure does not invalidate the prepared features.
        pass
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
