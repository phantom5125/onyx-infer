import argparse
import json
from pathlib import Path

from onyx import __version__
from onyx.artifacts import artifact_from_path, message_digest, write_proto_json
from onyx.common.v1 import types_pb2
from onyx.model.v1 import model_pb2
from onyx.quantize import LINEAR_SUFFIXES
from onyx.w4_package import link


def link_tree(source: Path, output: Path, relative: str):
    root = source / relative
    if not root.is_dir():
        raise FileNotFoundError(f"Missing H3 component directory: {root}")
    for path in root.rglob("*"):
        if path.is_file():
            link(path, output / path.relative_to(source))


def build_h3_video_package(source: Path, original_manifest_path: Path, output: Path,
                           transformer_path: Path, text_path: Path):
    manifest = model_pb2.ModelManifest.FromString(original_manifest_path.read_bytes())
    if manifest.model_id != "minimax-h3-fl2va":
        raise ValueError(f"Expected a MiniMax H3 FL2VA manifest, got {manifest.model_id}")
    transformer_path = transformer_path.resolve()
    text_path = text_path.resolve()
    for path in (transformer_path, text_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing W4 component pack: {path}")
    output.mkdir(parents=True, exist_ok=True)
    packaged_transformer = output / "FL2VA/transformer/transformer.onxpack"
    packaged_text = output / "FL2VA/text_encoder/text_encoder.onxpack"
    link(transformer_path, packaged_transformer)
    link(text_path, packaged_text)
    packs = {
        "transformer": packaged_transformer,
        "text_encoder": packaged_text,
    }
    for component in manifest.components:
        if component.component_id in packs:
            path = packs[component.component_id]
            component.ClearField("artifacts")
            component.artifacts.append(artifact_from_path(
                path, types_pb2.ARTIFACT_KIND_WEIGHTS, "application/x-onyx-pack", path))
    manifest.source_model_semantic_digest = manifest.semantic_digest
    manifest.semantic_digest = b""
    rules = [
        model_pb2.TensorQuantization(
            tensor_pattern=suffix, bits=4, signed_values=True,
            granularity=model_pb2.QUANTIZATION_GRANULARITY_GROUP_WISE, group_size=64,
            scale_dtype=types_pb2.DTYPE_FP32, symmetric=True,
            rounding="nearest-even", clipping="[-7,7]", tensor_ndim=2,
        )
        for suffix in LINEAR_SUFFIXES
    ]
    manifest.quantization.CopyFrom(model_pb2.QuantizationProfile(
        profile_id="onyx-w4s64-linear-v1",
        algorithm="symmetric-groupwise-maxabs",
        algorithm_version="onyx-q4-v1",
        tool_identity=f"onyx-infer:{__version__}",
        tensor_rules=rules,
        high_precision_exceptions=[
            "all non-selected tensors", "embeddings", "normalization", "timestep MLP",
            "AdaLN projections", "video/audio patch projections and final heads", "VAEs",
        ],
    ))
    manifest.semantic_digest = message_digest(manifest)
    write_proto_json(manifest, output / "manifest.json")
    (output / "manifest.pb").write_bytes(manifest.SerializeToString(deterministic=True))

    for relative in ("FL2VA/tokenizer", "FL2VA/processor", "FL2VA/video_vae", "FL2VA/audio_vae"):
        if (source / relative).is_dir():
            link_tree(source, output, relative)
    for relative in ("FL2VA/transformer/config.json", "FL2VA/text_encoder/config.json", "FL2VA/model_index.json", "model_index.json"):
        if (source / relative).is_file():
            link(source / relative, output / relative)

    report = {
        "protocol": "onyx.model-package.v1",
        "model_id": manifest.model_id,
        "source_revision": manifest.source_revision,
        "source_semantic_digest": manifest.source_model_semantic_digest.hex(),
        "semantic_digest": manifest.semantic_digest.hex(),
        "quantization_profile": manifest.quantization.profile_id,
        "execution": {
            "dit_weights": "stream",
            "dit_stream_slots": 2,
            "dit_layers": 50,
            "sampler": "h3.fl2va.t2va.euler.v1",
        },
        "components": {
            name: {"path": str(path), "bytes": path.stat().st_size}
            for name, path in packs.items()
        },
        "quality_status": "pending-end-to-end-validation",
    }
    (output / "package-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog="onyx package-h3-video-w4")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--original-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transformer", type=Path)
    parser.add_argument("--text-encoder", type=Path)
    args = parser.parse_args(argv)
    build_h3_video_package(
        args.source, args.original_manifest, args.output,
        args.transformer or args.output / "FL2VA/transformer/transformer.onxpack",
        args.text_encoder or args.output / "FL2VA/text_encoder/text_encoder.onxpack",
    )


if __name__ == "__main__":
    main()
