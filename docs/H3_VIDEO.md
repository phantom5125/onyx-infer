# MiniMax-H3 FL2VA video

## Support status

The repository contains a prompt-only FL2VA text-to-audio-video implementation with an ONYXPK01 W4S64 reader, two-slot DiT weight streaming, VisualVAE/AudioVAE decoding, MP4 output, and versioned replay records. The native H3 library is derived from `antirez/h3.c` revision `8974cc055ea9c02fcd14cc27dfda3e1027c05153`; its MIT license and third-party notices are retained under `runtime/h3/`.

**Real FL2VA generation is not yet validated.** The local contract and media tests pass, but the 36 GB reference machine does not have the FL2VA weights or enough free storage to build the package. The 1344×768 generation and h3.c performance comparison remain blocked, not passed. See [the validation record](../benchmarks/results/m5-max-36gb-h3-fl2va-validation-v1.json).

| Capability | Status |
| --- | --- |
| FL2VA prompt-only T2VA frontend | Implemented; real-model acceptance blocked |
| 50-layer exact shifted Euler sampler | Implemented; no layer thinning or denoise reuse in the Onyx frontend |
| W4S64 text and DiT projections | Reader and real-pack bit-level restore tested |
| Two-slot DiT streaming | Implemented; actual 768p memory measurement blocked |
| VisualVAE and AudioVAE | Native implementation and primitive/media tests present |
| 1344×768, 107 frames, 20 steps | Benchmark defined; generation blocked |
| First/last-frame conditioning | Not exposed by the Onyx frontend |
| Ref2VA | Not exposed by the Onyx frontend |
| H3-Context-IR and Regenerate-2K | Out of scope |

## Model package

The source lock pins `MiniMax/MiniMax-H3` at revision `824573e7e59eb2f7c69efe82081c5092a19400b0`. The selected FL2VA files total 144.05 GB. Allow additional space for temporary download assembly and the W4 package; do not start on a volume with only the source size available.

```bash
uv run python tools/modelscope_fetch.py \
  --source-lock config/sources/h3-fl2va-files.json \
  --directory artifacts/models/h3-video-source

uv run onyx import --model h3-fl2va \
  --source artifacts/models/h3-video-source \
  --lock config/sources/h3-fl2va-files.json \
  --output artifacts/models/h3-video-meta

uv run onyx quantize \
  --source artifacts/models/h3-video-source/FL2VA \
  --component text_encoder --all-linear \
  --output artifacts/models/h3-video-w4/FL2VA/text_encoder/text_encoder.onxpack
uv run onyx quantize \
  --source artifacts/models/h3-video-source/FL2VA \
  --component transformer --all-linear \
  --output artifacts/models/h3-video-w4/FL2VA/transformer/transformer.onxpack

uv run onyx package-h3-video-w4 \
  --source artifacts/models/h3-video-source \
  --original-manifest artifacts/models/h3-video-meta/manifest.pb \
  --output artifacts/models/h3-video-w4
```

The package contains W4 text and DiT components plus linked tokenizer, configuration, VisualVAE, and AudioVAE files. It does not link the original text/DiT shards. `--info` checks component discovery without generating media:

```bash
uvx --from cmake==4.4.5 cmake --build .build --target onyx-h3-native --parallel 8
uv run onyx native-generate-video \
  --models artifacts/models/h3-video-w4 --weights stream --info
```

## Generate and replay

The reference request is 1344×768, 107 frames at 24 fps, 20 denoising steps, seed 42, with 32 kHz stereo audio. FFmpeg is required for MP4 muxing. Set `--ffmpeg` and `--ffprobe` when they are not on `PATH`.

```bash
uv run onyx native-generate-video \
  --models artifacts/models/h3-video-w4 \
  --prompt "A red fox walks through fresh snow in a pine forest at sunrise. Medium tracking shot, natural winter light, realistic fur. Soft footsteps and wind, no music, no text." \
  --width 1344 --height 768 --frames 107 --steps 20 --seed 42 \
  --weights stream --output artifacts/h3-768.mp4
```

Run three generation/replay records and require identical MP4 hashes:

```bash
uv run python tools/native_validate.py \
  --suite h3-video --case h3-t2va-768 --runs 3 --label h3-fl2va-768
```

Each run records the request, model and manifest identity, native build, actual seed, stage times, process-tree memory, swap boundaries, output SHA-256, and command. MP4s and `run.json`/`run.pb` files live under `artifacts/benchmarks/onyx-native-h3-video/`.

## Compare with h3.c

Build the independent reference at the pinned revision, then run at least three ABBA rotations after warmup. Both engines receive the same prompt, seed, canvas, frames, steps, 50 layers, and exact sampler.

```bash
uv run python benchmarks/compare_h3_video.py \
  --case benchmarks/requests/h3-t2va-768.json \
  --h3c-mode stream --rotations 3 --label h3-fl2va-768-abba
```

`stream` compares compatible BF16 two-slot execution. `best` selects h3.c's default optimized resident/mixed-precision path and is a stricter performance target with a different numeric profile. Parity means the Onyx median is no more than 1.05× the selected h3.c median. Outputs must be deterministic within each engine; cross-engine bit identity is not required across numeric profiles. Peak memory and swap are reported alongside latency.
