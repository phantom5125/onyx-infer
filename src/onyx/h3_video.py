import json
from pathlib import Path

from onyx.artifacts import artifact_from_lock, message_digest
from onyx.common.v1 import types_pb2
from onyx.h3 import node, tensor_type, value
from onyx.model.v1 import model_pb2


def build_h3_video_manifest(config_root: Path, lock):
    root = config_root / "FL2VA"
    dit_config = json.loads((root / "transformer/config.json").read_text())
    text_config = json.loads((root / "text_encoder/config.json").read_text())
    video_config = json.loads((root / "video_vae/config.json").read_text())
    audio_config = json.loads((root / "audio_vae/config.json").read_text())

    text_graph = model_pb2.SemanticGraph(
        graph_id="h3.qwen3vl.text50",
        values=[
            value("input_ids", types_pb2.DTYPE_INT64, [1, "text_tokens"]),
            value("conditioning", types_pb2.DTYPE_BF16, ["text_tokens", 5120]),
        ],
        nodes=[node("qwen3vl_text50", "qwen3_vl_text", ["input_ids"], ["conditioning"], text_config, output_layer=50)],
        inputs=["input_ids"],
        outputs=["conditioning"],
        symbolic_constraints_min={"text_tokens": 1},
        symbolic_constraints_max={"text_tokens": 4096},
    )
    dit_values = [
        value("conditioning", types_pb2.DTYPE_BF16, ["text_tokens", 5120]),
        value("video_latent", types_pb2.DTYPE_FP32, [24, "latent_time", "latent_height", "latent_width"]),
        value("audio_latent", types_pb2.DTYPE_FP32, [32, 2, "audio_time"]),
        value("step_index", types_pb2.DTYPE_INT64, []),
        value("refined", types_pb2.DTYPE_BF16, ["text_tokens", 5376]),
        value("state_0", types_pb2.DTYPE_BF16, ["packed_tokens", 5376]),
        value("denoised_video", types_pb2.DTYPE_FP32, [24, "latent_time", "latent_height", "latent_width"]),
        value("denoised_audio", types_pb2.DTYPE_FP32, [32, 2, "audio_time"]),
    ]
    dit_values.extend(value(f"state_{index}", types_pb2.DTYPE_BF16, ["packed_tokens", 5376]) for index in range(1, 51))
    dit_nodes = [
        node("prepare_condition", "h3_prepare_condition", ["conditioning"], ["refined"], dit_config),
        node("pack_multimodal", "h3_pack_multimodal", ["video_latent", "audio_latent", "refined"], ["state_0"], dit_config),
    ]
    for index in range(50):
        dit_nodes.append(node(f"omni_block_{index}", "h3_omni_block", [f"state_{index}", "step_index"], [f"state_{index + 1}"], dit_config, layer_index=index))
    dit_nodes.append(node("audio_video_output", "h3_audio_video_output", ["state_50", "step_index"], ["denoised_video", "denoised_audio"], dit_config))
    dit_graph = model_pb2.SemanticGraph(
        graph_id="h3.fl2va.omni.step",
        values=dit_values,
        nodes=dit_nodes,
        inputs=["conditioning", "video_latent", "audio_latent", "step_index"],
        outputs=["denoised_video", "denoised_audio"],
        symbolic_constraints_min={"latent_time": 6, "latent_height": 1, "latent_width": 1, "audio_time": 40, "packed_tokens": 1},
        symbolic_constraints_max={"latent_time": 91, "latent_height": 48, "latent_width": 84},
    )
    video_graph = model_pb2.SemanticGraph(
        graph_id="h3.visual_vae.decode",
        values=[
            value("video_latent", types_pb2.DTYPE_FP32, [24, "latent_time", "latent_height", "latent_width"]),
            value("video", types_pb2.DTYPE_FP32, [3, "frames", "image_height", "image_width"]),
        ],
        nodes=[node("visual_vae_decode", "h3_visual_vae_decode_f16t4d24", ["video_latent"], ["video"], video_config)],
        inputs=["video_latent"],
        outputs=["video"],
    )
    audio_graph = model_pb2.SemanticGraph(
        graph_id="h3.audio_vae.decode",
        values=[
            value("audio_latent", types_pb2.DTYPE_FP32, [32, 2, "audio_time"]),
            value("pcm", types_pb2.DTYPE_FP32, [2, "audio_samples"]),
        ],
        nodes=[node("audio_vae_decode", "h3_audio_vae_decode_stereo", ["audio_latent"], ["pcm"], audio_config)],
        inputs=["audio_latent"],
        outputs=["pcm"],
    )

    components = {
        "text_encoder": model_pb2.Component(component_id="text_encoder", role=model_pb2.COMPONENT_ROLE_TEXT_ENCODER, graph_id=text_graph.graph_id),
        "transformer": model_pb2.Component(component_id="transformer", role=model_pb2.COMPONENT_ROLE_TRANSFORMER, graph_id=dit_graph.graph_id),
        "visual_vae": model_pb2.Component(component_id="visual_vae", role=model_pb2.COMPONENT_ROLE_VAE, graph_id=video_graph.graph_id),
        "audio_vae": model_pb2.Component(component_id="audio_vae", role=model_pb2.COMPONENT_ROLE_VAE, graph_id=audio_graph.graph_id),
        "tokenizer": model_pb2.Component(component_id="tokenizer", role=model_pb2.COMPONENT_ROLE_TOKENIZER),
    }
    prefixes = {
        "FL2VA/text_encoder/": "text_encoder",
        "FL2VA/transformer/": "transformer",
        "FL2VA/video_vae/": "visual_vae",
        "FL2VA/audio_vae/": "audio_vae",
        "FL2VA/tokenizer/": "tokenizer",
        "FL2VA/processor/": "tokenizer",
    }
    for item in lock["files"]:
        path = item["path"]
        for prefix, component_id in prefixes.items():
            if path.startswith(prefix):
                components[component_id].artifacts.append(artifact_from_lock(item))
                break

    numeric = model_pb2.NumericProfile(
        profile_id="h3-video-w4a16-fp32accum",
        activation_dtype=types_pb2.DTYPE_BF16,
        accumulation_dtype=types_pb2.DTYPE_FP32,
        softmax_dtype=types_pb2.DTYPE_FP32,
        normalization_dtype=types_pb2.DTYPE_FP32,
        fast_math=False,
    )
    recipe = model_pb2.Recipe(
        recipe_id="h3.fl2va.t2va.euler.v1",
        calls=[
            model_pb2.StageCall(stage_id="condition", iterations=1),
            model_pb2.StageCall(stage_id="sample", iterations=20),
            model_pb2.StageCall(stage_id="decode_video", iterations=1),
            model_pb2.StageCall(stage_id="decode_audio", iterations=1),
        ],
        rng=model_pb2.RngSpec(
            algorithm="h3.pcg32xshrr.box_muller.v1",
            algorithm_version="h3.c@8974cc055ea9c02fcd14cc27dfda3e1027c05153",
            generator_device="cpu",
            noise_type=tensor_type(types_pb2.DTYPE_FP32, [24, "latent_time", "latent_height", "latent_width"]),
            noise_layout="video [24,T,H,W] then audio [32,2,T], channel-major FP32",
        ),
        numeric_profile_id=numeric.profile_id,
    )
    for key, item in {
        "width_multiple": 32,
        "height_multiple": 32,
        "pixel_area_max": 768 * 1344,
        "frames_min": 22,
        "frames_max": 362,
        "fps": 24,
        "audio_sample_rate": 32000,
        "audio_channels": 2,
        "num_inference_steps": 20,
        "reference_images_max": 0,
    }.items():
        recipe.request_constraints[key].integer = item
    recipe.request_constraints["schedule"].text = "independent shifted Euler grids; video shift 12, audio shift 3"

    manifest = model_pb2.ModelManifest(
        protocol="onyx.model.v1",
        model_id="minimax-h3-fl2va",
        source_revision=lock["revision"],
        components=list(components.values()),
        graphs=[text_graph, dit_graph, video_graph, audio_graph],
        stages=[
            model_pb2.Stage(stage_id="condition", component_id="text_encoder", graph_id=text_graph.graph_id, inputs=["input_ids"], outputs=["conditioning"]),
            model_pb2.Stage(stage_id="sample", component_id="transformer", graph_id=dit_graph.graph_id, inputs=["conditioning", "video_latent", "audio_latent", "step_index"], outputs=["denoised_video", "denoised_audio"]),
            model_pb2.Stage(stage_id="decode_video", component_id="visual_vae", graph_id=video_graph.graph_id, inputs=["video_latent"], outputs=["video"]),
            model_pb2.Stage(stage_id="decode_audio", component_id="audio_vae", graph_id=audio_graph.graph_id, inputs=["audio_latent"], outputs=["pcm"]),
        ],
        recipes=[recipe],
        numeric_profile_id=numeric.profile_id,
        numeric_profiles=[numeric],
    )
    manifest.semantic_digest = message_digest(manifest)
    return manifest
