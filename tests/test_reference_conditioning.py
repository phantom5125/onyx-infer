from concurrent.futures import ThreadPoolExecutor
import json
from types import SimpleNamespace

import numpy as np
import pytest

from onyx.native import main, reference_worker


def test_native_rejects_more_than_16_references(capsys):
    args = ["--models", "models", "--prompt", "Edit", "--output", "output.png"]
    args.extend(value for i in range(17) for value in ("--reference", f"image-{i}.png"))
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    assert "up to 16" in capsys.readouterr().err


def test_conditioning_preserves_all_16_references(monkeypatch, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from PIL import Image
    from onyx.reference import conditioning

    class Weights:
        def __init__(self, path, resident):
            pass

        def close(self):
            pass

    class Tokenizer:
        @classmethod
        def from_file(cls, path):
            return cls()

        def encode(self, prompt, add_special_tokens):
            return SimpleNamespace(ids=[100 + int(prompt.split()[1][:-1])])

    monkeypatch.setattr(conditioning, "Weights", Weights)
    monkeypatch.setattr(conditioning, "Tokenizer", Tokenizer)

    vision_calls = []

    def vision(_weights, image):
        vision_calls.append(image)
        pixel = image.getpixel((0, 0))[0]
        features = mx.full((2, 3), pixel)
        return features, [features + offset for offset in (1, 2, 3)], (1, 2)

    def latent(_weights, image, _stats, _rng):
        return mx.full((24, 2, 4), image.getpixel((0, 0))[0], dtype=mx.float32)

    monkeypatch.setattr(conditioning, "visual_features", vision)
    monkeypatch.setattr(conditioning, "encode_reference", latent)
    models = tmp_path / "models"
    (models / "vae").mkdir(parents=True)
    (models / "vae/config.json").write_text("{}")
    (models / "text_encoder.onxpack").write_bytes(b"first revision")
    paths = []
    for i in reversed(range(16)):
        path = tmp_path / f"image-{i}.png"
        Image.new("RGB", (128, 128), (i, 0, 0)).save(path)
        paths.append(path)

    conditioning.prepare(models, tmp_path, [77], paths, 42)
    tokens = json.loads((tmp_path / "tokens.json").read_text())
    assert tokens["count"] == 81
    assert tokens["ids"][::5] == [*range(101, 117), 77]
    vis = mx.load(str(tmp_path / "vision.safetensors"))
    refs = mx.load(str(tmp_path / "references.safetensors"))
    assert vis["rows"].tolist() == [5 * i + row for i in range(16) for row in (2, 3)]
    assert vis["positions"][:5].tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [4, 4, 4]]
    assert vis["vision"][::2, 0].tolist() == list(reversed(range(16)))
    assert vis["deepstack_2"][::2, 0].tolist() == list(reversed(range(3, 19)))
    assert refs["grids"].tolist() == [[1, 2]] * 16
    assert refs["text_tags"].tolist() == [1, 0, 0, 0, 0] * 16 + [1]
    np.testing.assert_allclose(np.asarray(refs["patches"])[::2, 0], np.arange(15, -1, -1) * 0.999, atol=0.004)

    cache = tmp_path / "cache"
    work = tmp_path / "work"
    work.mkdir()
    count = len(vision_calls)
    conditioning.prepare(models, work, [77], paths[:2], 42, cache)
    assert len(vision_calls) == count + 2

    changed_order = list(reversed(paths[:2]))
    conditioning.prepare(models, work, [78], changed_order, 43, cache)
    assert len(vision_calls) == count + 2
    cached = {p.name: p.read_bytes() for p in work.iterdir()}
    conditioning.prepare(models, work, [78], changed_order, 43)
    assert len(vision_calls) == count + 4
    assert {p.name: p.read_bytes() for p in work.iterdir()} == cached

    for p in cache.glob("*.npz"):
        p.write_bytes(b"corrupt")
    conditioning.prepare(models, work, [78], changed_order, 43, cache)
    assert len(vision_calls) == count + 6
    assert {p.name: p.read_bytes() for p in work.iterdir()} == cached

    Image.new("RGB", (128, 128), (200, 0, 0)).save(changed_order[0])
    conditioning.prepare(models, work, [78], changed_order, 43, cache)
    assert len(vision_calls) == count + 7
    (models / "text_encoder.onxpack").write_bytes(b"second revision")
    conditioning.prepare(models, work, [78], changed_order, 43, cache)
    assert len(vision_calls) == count + 9


def test_reference_cache_concurrent_writes_and_eviction(monkeypatch, tmp_path):
    mx = pytest.importorskip("mlx.core")
    from onyx.reference import vision_cache

    tensors = [mx.full((2, 3), value, dtype=mx.bfloat16) for value in range(4)]
    first = tmp_path / ("vision-" + "0" * 64 + ".npz")
    second = tmp_path / ("vision-" + "1" * 64 + ".npz")
    encoded = [np.asarray(tensor.view(mx.uint16)) for tensor in tensors]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: vision_cache.store_vision_cache(first, encoded, (1, 2)), range(8)))
    loaded, grid = vision_cache.load_vision_cache(first)
    assert grid == (1, 2)
    assert [tensor.tolist() for tensor in loaded] == [tensor.tolist() for tensor in tensors]
    monkeypatch.setattr(vision_cache, "CACHE_BYTES", first.stat().st_size)
    vision_cache.store_vision_cache(second, encoded, (1, 2))
    assert not first.exists()
    assert list(tmp_path.glob("*.npz")) == [second]


def test_reference_posterior_cache_reuses_parameters_before_sampling(monkeypatch, tmp_path):
    pytest.importorskip("mlx.core")
    from PIL import Image
    from onyx.reference import conditioning
    from onyx.reference.vae_encoder import sample_reference

    rgb = Image.new("RGB", (384, 256))
    path = tmp_path / "weights"
    path.write_bytes(b"v1")
    vae = SimpleNamespace(path=path)
    stats = {"latents_mean": [0.0] * 24, "latents_std": [1.0] * 24}
    weights_id = conditioning.file_identity(path.stat())
    identity = conditioning.posterior_identity(weights_id, stats)
    calls = []
    moments = np.random.default_rng(777).standard_normal((64, 96, 48), dtype=np.float32)

    def encode(weights, image):
        calls.append(image)
        return moments

    monkeypatch.setattr(conditioning, "reference_moments", encode)

    def get(digest=b"one", key=identity, version=weights_id):
        return conditioning.cached_moments(vae, rgb, tmp_path, key, digest, version)

    first, status = get()
    assert status == "miss"
    second, status = get()
    assert status == "hit" and len(calls) == 1
    np.testing.assert_array_equal(first, second)
    a = np.random.default_rng(123)
    b = np.random.default_rng(123)
    baseline = [np.asarray(sample_reference(moments, stats, a)) for _ in range(2)]
    reused = [np.asarray(sample_reference(item, stats, b)) for item in (first, second)]
    assert not np.array_equal(*reused)
    np.testing.assert_array_equal(baseline, reused)
    next(tmp_path.rglob("*.bin")).write_bytes(b"partial")
    assert get()[1] == "miss"
    assert get(b"two")[1] == "miss"
    assert get()[1] == "hit"
    path.write_bytes(b"replacement")
    new_id = conditioning.file_identity(path.stat())
    new_key = conditioning.posterior_identity(new_id, stats)
    assert new_key != identity
    assert get(key=new_key, version=new_id)[1] == "miss"
    assert conditioning.posterior_identity(new_id, {"different": 1}) != new_key


@pytest.mark.parametrize("chip,gib,count,limits", [
    ("Apple M5 Max", 36, 1, [1536 << 20]),
    ("Apple M5 Max", 36, 2, [4096 << 20]),
    ("Apple M5 Max", 48, 1, []),
    ("Apple M5 Max", 48, 2, []),
    ("Apple M4 Max", 36, 1, []),
    ("Apple M4 Max", 36, 2, []),
])
def test_low_memory_reference_worker(monkeypatch, tmp_path, chip, gib, count, limits):
    mx = pytest.importorskip("mlx.core")
    from onyx.reference import low_memory_conditioning as worker

    calls = []
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": chip, "memory_size": gib << 30})
    monkeypatch.setattr(mx, "set_cache_limit", calls.append)
    monkeypatch.setattr(worker, "prepare", lambda *args: calls.append(args))
    paths = ["first.jpg", "second.jpg"][:count]
    request = {
        "models": str(tmp_path), "paths": paths,
        "prompt_ids": [42, 7], "seed": 0, "vision_cache": None, "vae_cache": None,
    }
    (tmp_path / "reference-request.json").write_text(json.dumps(request))
    worker.main(tmp_path)
    assert calls == [*limits, (tmp_path, tmp_path, [42, 7], paths, 0)]


def test_reference_worker_is_limited_to_one_or_two_low_memory_images():
    for count in (1, 2):
        assert reference_worker("low-memory", count, 1024, 1024) == "onyx.reference.low_memory_conditioning"
        for priority in ("performance", "batch", "ttft", None):
            assert reference_worker(priority, count, 1024, 1024) == "onyx.reference.conditioning"
        for width, height in [(4096, 4096), (1024, 768), (768, 1024)]:
            assert reference_worker("low-memory", count, width, height) == "onyx.reference.conditioning"
    for count in (0, 3, 16):
        assert reference_worker("low-memory", count, 1024, 1024) == "onyx.reference.conditioning"
