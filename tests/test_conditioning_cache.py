import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from onyx import conditioning_cache as cache
from onyx import native


def embedding(count=1, dtype="BF16"):
    data = bytes(count * 5120 * 2)
    header = json.dumps({"embedding": {
        "shape": [count, 5120], "dtype": dtype, "data_offsets": [0, len(data)]
    }}).encode()
    return len(header).to_bytes(8, "little") + header + data


def models(root):
    (root / "tokenizer").mkdir()
    (root / "tokenizer/tokenizer.json").write_bytes(b"v1")
    (root / "text_encoder.onxpack").write_bytes(b"pack")
    return root


def test_effective_tokens_model_and_policy_key(tmp_path):
    root = models(tmp_path)

    def key(ids=(1,), binary="v1", policy="performance", **env):
        return cache.text_key(root, ids, binary, policy, {}, env)

    first = key()
    assert key(ONYX_SEED="2", ONYX_OUTPUT="new", ONYX_RUN_DIR="/new", ONYX_WIDTH="4096") == first
    assert key(ids=(2,)) != first
    assert key(binary="v2") != first
    assert key(policy="low-memory") != first
    assert key(ONYX_Q4_LINEAR="nax") != first
    (root / "text_encoder.onxpack").write_bytes(b"pack2")
    second = key()
    assert second != first
    (root / "tokenizer/tokenizer.json").write_bytes(b"v2")
    assert key() != second


def test_reject_damage_wrong_shape_and_substitution(tmp_path):
    key, other = "a" * 64, "b" * 64
    dst = tmp_path / "result"
    data = embedding()
    for bad in (embedding(2), embedding(dtype="F16"), data[:-1], b"bad"):
        assert cache.store_entry(tmp_path, key, bad)
        assert not cache.restore_embedding(tmp_path, key, dst, 1)
    assert cache.store_entry(tmp_path, key, data)
    path = next(tmp_path.rglob("*.bin"))
    assert path.stat().st_mode & 0o077 == 0
    assert path.parent.stat().st_mode & 0o077 == 0
    path.rename(path.with_name(other + ".bin"))
    assert not cache.restore_embedding(tmp_path, other, dst, 1)
    assert cache.store_entry(tmp_path, key, data)
    path.write_bytes(path.read_bytes()[:-1] + b"!")
    assert not cache.restore_embedding(tmp_path, key, dst, 1)
    assert not dst.exists()


def test_budget_concurrent_writers_and_unusable_root(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_BYTES", 40)
    key = "a" * 64
    values = [bytes([n]) * 8 for n in range(16)]
    with ThreadPoolExecutor(4) as pool:
        assert any(list(pool.map(lambda v: cache.store_entry(tmp_path, key, v), values)))
    assert cache.load_entry(tmp_path, key, 8) in values
    assert not cache.store_entry(tmp_path, key, bytes(9))
    assert cache.store_entry(tmp_path, "b" * 64, b"12345678")
    assert cache.load_entry(tmp_path, key, 8) is None
    blocked = tmp_path / "file"
    blocked.touch()
    assert not cache.store_entry(blocked, key, b"test")
    assert cache.load_entry(blocked, key, 8) is None


def test_native_reuses_only_verified_text_and_keeps_noise_fresh(tmp_path, monkeypatch, capsys):
    root = models(tmp_path)
    binary = root / "native"
    binary.touch()
    monkeypatch.setattr(native, "Tokenizer", SimpleNamespace(from_file=lambda _: SimpleNamespace(
        encode=lambda *_a, **_k: SimpleNamespace(ids=[7]))))
    stages, noises = [], []

    def run(command, **kwargs):
        stage = command[1]
        stages.append(stage)
        details = {"stage": stage, "profile": "max-quality", "prefetch_weights": True}
        output = Path(command[command.index("--output") + 1])
        if stage == "text":
            output.write_bytes(embedding())
        elif stage == "dit":
            assert Path(command[command.index("--embedding") + 1]).read_bytes() == embedding()
            noises.append(Path(command[command.index("--noise") + 1]).read_bytes())
            details.update(weight_cache={"budget": 0}, modulation_cache="disabled")
        else:
            output.write_bytes(b"png")
        return SimpleNamespace(stdout=json.dumps(details), stderr="", returncode=0)

    monkeypatch.setattr(native.subprocess, "run", run)
    args = ["--models", str(root), "--native-bin", str(binary), "--prompt", "tea",
            "--output", str(root / "out.png"), "--no-modulation-cache"]
    for seed, status in enumerate(("disabled", "miss", "hit", "miss")):
        stages.clear()
        if seed == 3:
            next(root.rglob("*.bin")).write_bytes(b"damaged")
        native.main(args + ["--seed", str(seed)] + (["--text-cache", str(root)] if seed else []))
        record = json.loads(capsys.readouterr().out)
        assert record["text_cache"] == status
        assert stages == (["dit", "vae"] if status == "hit" else ["text", "dit", "vae"])
        assert ("text_cache" in record["stage_seconds"]) == (status == "hit")
        assert ("text" in record["stage_logs"]) == (status != "hit")
    assert len(set(noises)) == 4
