import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from onyx import native, native_pair as pair


def tensor(token):
    data = bytes([token]) * 10240
    header = json.dumps({"embedding": {
        "shape": [1, 5120], "dtype": "BF16", "data_offsets": [0, len(data)]
    }}).encode()
    return len(header).to_bytes(8, "little") + header + data


@pytest.fixture
def setup(tmp_path, monkeypatch):
    models = tmp_path / "weights"
    models.mkdir()
    binary = tmp_path / "native"
    binary.touch()
    args = SimpleNamespace(models=models, native_bin=binary, prompt=["a", "b"], seed=[42, 43],
                           output=[tmp_path / "a.png", tmp_path / "b.png"], modulation_cache=None)
    stages = []
    tokenizer = SimpleNamespace(from_file=lambda _: SimpleNamespace(
        encode=lambda s, **kw: SimpleNamespace(ids=[ord(s)] if s else [])))
    monkeypatch.setattr(pair, "Tokenizer", tokenizer)
    monkeypatch.setattr(native, "Tokenizer", tokenizer)
    monkeypatch.setattr(pair, "check_models", lambda _: None)

    def command(cmd, **kwargs):
        def path(flag):
            return Path(cmd[cmd.index(flag) + 1])

        stage = cmd[1]
        stages.append(stage)
        echo = dict(stage=stage, profile="performance", prefetch_weights=True)
        if stage == "text-pair":
            assert not any(k.startswith("ONYX_") for k in kwargs["env"])
            work = path("--work")
            for index in range(2):
                token = json.loads((work / f"{index}.json").read_text())["ids"][0]
                (work / f"{index}.embedding").write_bytes(tensor(token))
            echo.update(tokens=[1, 1], q4_mpsgraph_f32=[350, 350], graph_batch=True,
                        prefetch_depth=1, weight_read_bytes=13714457600)
        elif stage == "dit":
            embedding = path("--embedding").read_bytes()
            path("--output").write_bytes(embedding[-1:] + path("--noise").read_bytes()[-8:])
            echo.update(weight_cache={"budget": 0}, modulation_cache="hit",
                        execution={"priority": "performance", "weight_cache_budget_bytes": 0,
                                   "weight_policy": "prefetch"})
        else:
            assert stage == "vae"
            path("--output").write_bytes(path("--latent").read_bytes())
        return SimpleNamespace(stdout=json.dumps(echo), stderr="", returncode=0)

    monkeypatch.setattr(pair.subprocess, "run", command)
    return args, stages, command


@pytest.mark.parametrize("prompts", [["a", "b"], ["b", "a"], ["a", "a"]])
def test_one_scan_distinct_positions_and_seeds(setup, prompts, monkeypatch):
    args, stages, _ = setup
    args.prompt = prompts
    monkeypatch.setenv("ONYX_Q4_LINEAR", "mlx")
    report = pair.run(args)
    assert "error" not in report
    assert stages == ["text-pair", "dit", "vae", "dit", "vae"]
    assert report["text_pair"]["q4_mpsgraph_f32"] == [350, 350]
    assert report["text_cache"] == "disabled"
    assert all(j["status"] == "completed" and "text" not in j["stage_seconds"] for j in report["jobs"])
    assert [p.read_bytes()[:1].decode() for p in args.output] == prompts
    assert args.output[0].read_bytes()[1:] != args.output[1].read_bytes()[1:]


@pytest.mark.parametrize("bad", ["empty", "alias", "case", "symlink", "directory", "weights"])
def test_bad_second_job_never_launches(setup, bad):
    args, stages, _ = setup
    if bad == "empty":
        args.prompt[1] = ""
    elif bad == "alias":
        args.output[0].touch()
        args.output[1].hardlink_to(args.output[0])
    elif bad == "case":
        args.output[1] = args.output[0].with_name("A.png")
    elif bad == "symlink":
        args.output[1].symlink_to(args.output[0])
    elif bad == "directory":
        args.output[1].mkdir()
    else:
        args.output[1] = args.models / "x.png"
    assert pair.run(args)["error"]
    assert not stages


@pytest.mark.parametrize("bad", ["interrupt", "stock", "corrupt", "echo"])
def test_refuse_missing_or_unverified_pair(setup, monkeypatch, bad):
    args, stages, command = setup

    def run(cmd, **kwargs):
        result = command(cmd, **kwargs)
        if bad == "interrupt":
            raise KeyboardInterrupt
        if bad == "stock":
            result.returncode = 1
        elif bad == "echo":
            result.stdout = result.stdout.replace("350", "0")
        else:
            (Path(cmd[cmd.index("--work") + 1]) / "1.embedding").write_bytes(b"broken")
        return result

    monkeypatch.setattr(pair.subprocess, "run", run)
    assert pair.run(args)["error"]
    assert stages == ["text-pair"]
    assert not any(p.exists() for p in args.output)


def test_second_publish_failure_preserves_first_and_previous_file(setup, monkeypatch):
    args, _, _ = setup
    args.output[1].write_bytes(b"previous")
    replace = pair.os.replace

    def fail(src, dst):
        if dst == args.output[1]:
            raise OSError("full")
        replace(src, dst)

    monkeypatch.setattr(pair.os, "replace", fail)
    report = pair.run(args)
    assert report["error"] == "full"
    assert [j["status"] for j in report["jobs"]] == ["completed", "failed"]
    assert args.output[0].read_bytes().startswith(b"a")
    assert args.output[1].read_bytes() == b"previous"


def test_prepared_text_checks_slot_and_identity(setup, tmp_path):
    args, _, _ = setup
    _, slots = pair.prepare(args, tmp_path)
    first, second = slots
    with pytest.raises(ValueError):
        first.install(second.ids, first.binary_digest, args.output[0])
    with pytest.raises(ValueError):
        first.install(first.ids, "other", args.output[0])
    first.path.write_bytes(second.path.read_bytes())
    with pytest.raises(ValueError):
        first.install(first.ids, first.binary_digest, args.output[0])


@pytest.mark.parametrize("extra", [["--seed", "-1", "--seed", "0"], ["--seed", "1"],
                                   ["--text-cache", "dir"], ["--reference", "img"], ["--width", "4096"]])
def test_reject_unsupported_invocations(extra):
    with pytest.raises(SystemExit) as exc:
        pair.main(["--models", ".", "--prompt", "one", "--prompt", "two",
                   "--output", "a.png", "--output", "b.png", *extra])
    assert exc.value.code == 2


def test_exclude_nested_outputs(setup):
    args, stages, _ = setup
    args.output[1] = args.output[0] / "b.png"
    assert pair.run(args)["error"]
    assert not stages and not args.output[0].exists()


@pytest.mark.parametrize("bad", ["component", "truncated", "group"])
def test_check_models_rejects_bad_pack(tmp_path, bad):
    for name in ("pdd_fused_heads.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    header = {
        "format": "onyx.pack.v1",
        "complete_component": True,
        "source_component": "transformer" if bad == "component" else "text_encoder",
        "quantization": {"bits": 4, "scale_dtype": "F32", "group_size": 128 if bad == "group" else 64},
        "tensors": [{"name": "model.language_model.layers.0.self_attn.q_proj.weight",
                     "dtype": "Q4S64", "shape": [8192, 5120], "data_offsets": [0, 16], "scale_offsets": [16, 32]}],
    }
    data = json.dumps(header).encode()
    (tmp_path / "text_encoder.onxpack").write_bytes(b"ONYXPK01" + len(data).to_bytes(8, "little") + data)
    with pytest.raises(ValueError, match="Invalid data_offsets|Expected a complete"):
        pair.check_models(tmp_path)
