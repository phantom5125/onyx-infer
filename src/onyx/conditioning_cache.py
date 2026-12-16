"""Opt-in, local storage for exact H3 conditioning outputs."""

import fcntl
import hashlib
import json
import os
import platform
import stat
import tempfile
from contextlib import suppress
from pathlib import Path

from onyx.artifacts import sha256_file


CACHE_BYTES = 256 * 1024**2


def file_identity(path):
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def text_key(models, ids, binary_digest, profile, knobs, environment):
    """Use effective tokens and execution identity. Noise is sampled downstream."""
    # Replay exports request metadata, including a unique output directory per run.
    replay_fields = {"ONYX_OUTPUT", "ONYX_RUN_DIR", "ONYX_PROMPT", "ONYX_SEED", "ONYX_WIDTH", "ONYX_HEIGHT"}
    return cache_key({
        "version": "h3-text-v1",
        "pack": file_identity(models / "text_encoder.onxpack"),
        "tokenizer": sha256_file(models / "tokenizer/tokenizer.json"),
        "tokens": ids,
        "native": binary_digest,
        "profile": profile,
        "knobs": knobs,
        "machine": (platform.node(), platform.machine(), platform.release(), platform.mac_ver()[0]),
        "environment": {k: v for k, v in environment.items() if k.startswith("ONYX_") and k not in replay_fields},
    })


def _directory(root):
    directory = root / "onyx-conditioning-v1"
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Cache requires a private directory")
    return directory


def load_entry(root, key, limit):
    """Bind the digest to the expected key and bound reads before allocating."""
    try:
        path = _directory(root) / f"{key}.bin"
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            if not 32 < size <= min(CACHE_BYTES, limit + 32):
                return None
            expected = stream.read(32)
            payload = stream.read(size - 32)
        checksum = hashlib.sha256(key.encode())
        checksum.update(payload)
        if len(payload) == size - 32 and checksum.digest() == expected:
            return payload
    except OSError:
        pass
    return None


def store_entry(root, key, payload):
    """Publish a complete entry or let a concurrent writer finish instead."""
    size = 32 + len(payload)
    if size > CACHE_BYTES:
        return False
    temporary = None
    try:
        (root / "onyx-conditioning-v1").mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = _directory(root)
        path = directory / f"{key}.bin"
        checksum = hashlib.sha256(key.encode())
        checksum.update(payload)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(checksum.digest())
            stream.write(payload)
        with (directory / ".lock").open("ab") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            entries = []
            for entry in directory.glob("[0-9a-f]" * 64 + ".bin"):
                info = entry.lstat()
                if entry != path and stat.S_ISREG(info.st_mode):
                    entries.append((info.st_mtime_ns, info.st_size, entry))
            for _, length, entry in sorted(entries, reverse=True):
                if size + length > CACHE_BYTES:
                    entry.unlink(missing_ok=True)
                else:
                    size += length
            os.replace(temporary, path)
        return True
    except OSError:
        return False
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def valid_embedding(payload, count):
    if not payload:
        return False
    length = int.from_bytes(payload[:8], "little")
    size = count * 5120 * 2
    if not 0 < length <= 4096 or len(payload) != 8 + length + size:
        return False
    try:
        return json.loads(payload[8:8 + length]) == {
            "embedding": {"dtype": "BF16", "shape": [count, 5120], "data_offsets": [0, size]}
        }
    except (ValueError, RecursionError):
        return False


def restore_embedding(root, key, output, count):
    payload = load_entry(root, key, count * 5120 * 2 + 4104)
    if not valid_embedding(payload, count):
        return False
    output.write_bytes(payload)
    return True


def save_embedding(root, key, output, count):
    payload = output.read_bytes()
    return valid_embedding(payload, count) and store_entry(root, key, payload)
