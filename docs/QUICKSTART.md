# Generate your first image

You need an Apple Silicon Mac with macOS 26.2 or later, and [uv](https://docs.astral.sh/uv/getting-started/installation/) with Python 3.12 or later. The 1024×1024 workflow has been tested on 24 GB and 36 GB Macs. The minimum unified memory requirement is unverified.

For local conversion, allow about 200 GB of disk space for the 135 GB source checkpoint and converted files together, plus space for build tools. The W4 inference files total about 62 GB including the VAE, PDD heads, and tokenizer. The conversion symlinks several files from the source checkpoint, so keep the linked files in place.

Review the [MiniMax-H3-Image license at the pinned ModelScope revision](https://modelscope.cn/models/MiniMax/MiniMax-H3-Image/resolve/df334556f585a596a710cf4f7ce3a567c0738ee5/LICENSE) before obtaining the model. It defines geographic and use restrictions. The Onyx Infer release provides source code and does not bundle model weights.

## Build the native runtime

Building from source requires the Xcode Metal 4 toolchain. If you have a matching runtime archive, clone the repository and sync Python dependencies as below, then skip the compiler and CMake commands. See [Using a runtime archive](#using-a-runtime-archive).

```bash
git clone https://github.com/phantom5125/onyx-infer.git
cd onyx-infer
uv sync --frozen --no-dev

xcrun --find metal
xcrun --find metallib
uvx --from cmake cmake -S . -B .build -DCMAKE_BUILD_TYPE=Release -DONYX_ENABLE_MLX=OFF
uvx --from cmake cmake --build .build --target onyx-native --parallel 8
```

If either tool lookup fails, select a full Xcode installation and install its Metal toolchain. If you have a standalone Metal toolchain, pass its compiler path as `-DMETAL_COMPILER=/path/to/metal` at configure time. The matching `metallib` must be in the same directory.

### Using a runtime archive

In 0.6.0, a Release build with `ONYX_ENABLE_MLX=OFF` can package the executable, compiled Metal library and licenses. Run `uvx --from cmake cpack --config .build/CPackConfig.cmake -B .build/packages` after building the executable. This produces a tarball and a SHA-256 checksum. The archive excludes the Python launcher, optional Python MLX dependency and model files.

Verify the checksum against the producer's trusted digest. Extract the archive anywhere on the target Mac. Keep `bin/onyx-native` and `bin/onyx_q4.metallib` together. Pass `--native-bin "/path/to/extracted/bin/onyx-native"` to the matching checkout's `onyx native-generate` command. The target does not compile shaders. The archive command creates a local build and does not publish or notarize it.

The [local relocation check](../benchmarks/results/m5-max-36gb-runtime-relocation-v1.json) ran on the build host with macOS 27.2.1. A clean machine without Xcode and the 26.2 deployment floor still need separate testing.

## Prepare the model

If you have a trusted preconverted bundle, skip local conversion and [install the bundle](#install-an-existing-preconverted-bundle). Otherwise, run these commands from the repository root. The download script resumes interrupted transfers and verifies the SHA-256 values in the checked-in source lock. The two W4 conversions can take considerable time.

```bash
source_dir=artifacts/models/h3-image-source
meta_dir=artifacts/models/h3-original-meta
model_dir=artifacts/models/h3-w4

uv run --frozen --no-dev python tools/modelscope_fetch.py \
  --source-lock config/sources/h3-image-files.json --directory "$source_dir"

uv run --frozen --no-dev onyx import \
  --source "$source_dir" --lock config/sources/h3-image-files.json --output "$meta_dir"

uv run --frozen --no-dev onyx quantize --source "$source_dir" \
  --component text_encoder --all-linear --output "$model_dir/text_encoder.onxpack"
uv run --frozen --no-dev onyx quantize --source "$source_dir" \
  --component transformer --all-linear --output "$model_dir/transformer.onxpack"

uv run --frozen --no-dev onyx package-w4 --source "$source_dir" \
  --original-manifest "$meta_dir/manifest.pb" --output "$model_dir"
```

### Install an existing preconverted bundle

This repository does not host a model bundle. Use an independently trusted lock and an authorized HTTPS source with byte-range support. The example address is a placeholder. The provider must serve the actual file contents, including the targets of any local symlinks.

```bash
uv run --frozen --no-dev python -m tools.preconverted_w4 install \
  --lock /path/to/h3-w4.lock.json \
  --base-url https://example.invalid/h3-w4/version \
  --directory artifacts/models/h3-w4
```

The installer resumes partial transfers in a staging directory and activates the model only after validating every size and SHA-256 and matching the ONXPACK recipe and source identity. It checks the converter identity, compares both manifests and recomputes the semantic digest. It verifies an existing destination in place. Use a new directory for a different bundle. Reserve space for the files and a range of up to 256 MiB. To prepare and check a lock locally, run the following commands from the repository root.

```bash
uv run --frozen --no-dev python -m tools.preconverted_w4 create-lock \
  --directory artifacts/models/h3-w4 > h3-w4.lock.json
uv run --frozen --no-dev python -m tools.preconverted_w4 verify \
  --directory artifacts/models/h3-w4 --lock h3-w4.lock.json
```

In a [local loopback test](../benchmarks/results/m5-max-36gb-preconverted-install-v1.json), the installer resumed the 10-file bundle after an interruption. It transferred 61.69 GB of payload and peaked at 61.90 GB of allocated file space in the staging and destination directory. The source files and filesystem overhead are outside this figure.

## Generate a 1024×1024 image

```bash
uv run --frozen --no-dev onyx native-generate \
  --models artifacts/models/h3-w4 \
  --prompt "A yellow enamel teapot on a blue wooden table." \
  --width 1024 --height 1024 --seed 42 \
  --output artifacts/native-output.png

open artifacts/native-output.png
```

See the [hardware validation guide](VALIDATION.md) for test commands and the [native tuning guide](NATIVE_TUNING.md) for optional caches and larger images.

Use `--priority performance` to select the verified device-specific DiT path, or `--priority low-memory` to stream VAE weights and read weights serially. See the current release measurements for the peak physical memory of each path. [Execution priorities](PROFILES.md#user-priorities) · [Release benchmarks](../README.md#benchmarks)

## Generate two images together

When both prompts are ready, build Onyx 0.6.0 and run

```bash
uv run --frozen --no-dev onyx native-pair --models artifacts/models/h3-w4 \
  --prompt "A yellow teapot on a blue table." --seed 42 --output artifacts/teapot.png \
  --prompt "An engineering drawing of a moka pot." --seed 43 --output artifacts/moka.png
```

The command pairs prompts, seeds and outputs in the order supplied. Give
two seeds or omit both for seed 42 on each image. Use distinct output files
outside the model directory. The command generates two 1024×1024 images
with H3 W4 and the performance settings. Both prompts are encoded before
the first image, so use `native-generate` when the first result is urgent.

Read `jobs` in the JSON report for each output's status and timings. The
command replaces each PNG once it is ready. If the second fails, the first
stays in place and the command exits with an error. Rebuild an older native
binary if it reports an unknown `text-pair` stage. Use `native-generate`
for reference images, other sizes, low memory or persistent text reuse.
[Execution details](PROFILES.md#paired-generation)

## Reuse a prompt across seeds

In 0.6.0, pass the same `--text-cache DIR` to each text-only request. The first request encodes the prompt. Later hits copy the verified BF16 embedding and sample fresh noise. For example, run this from the project root on an installed checkout.

```bash
for seed in 42 43; do
  uv run --frozen --no-dev onyx native-generate --models artifacts/models/h3-w4 \
    --priority performance --text-cache "$HOME/Library/Caches/onyx-infer/text" \
    --prompt "A yellow enamel teapot on a blue wooden table." \
    --seed "$seed" --output "artifacts/teapot-$seed.png"
done
```

Omit the flag to disable reuse. Use a private local directory. Embeddings are derived from your prompts and persist between runs. Remove the `onyx-conditioning-v1` subdirectory to clear them. Reference images and the legacy `m5-fast` and `speed-focus` profiles bypass this cache. See [cache identity and replay](PROFILES.md#text-conditioning).

## Try block-sparse attention at 4K

Use `--width 4096 --height 4096 --priority performance --dit-attention block-sparse` for text-only H3 W4 generation on M5 Max with at least 36 GiB. The experimental option can change the image. Use the same option, build and request for replay. Dense attention is the default and handles other devices and requests. [DiT numerical paths](PROFILES.md#dit-numerical-paths) · [Measured comparison](OPTIMIZATION_CAMPAIGN.md#block-sparse-dit-attention)

## Try mixed-precision VAE decoding

Append `--vae-precision bf16-ffn` to a generation command to use BF16 for the VAE decoder's FFN input projections. The VAE uses FP32 by default. The experimental option can change a few RGB8 values, so repeat the same option when replaying an image. [Execution profiles](PROFILES.md#vae-numerical-paths) · [Measured comparison](OPTIMIZATION_CAMPAIGN.md#mixed-precision-vae-ffn)

## Edit with reference images

Build `onyx-native` from the current source and install the optional Python `reference` extra. The extra uses MLX to encode the reference pixels. Onyx runs the language encoder, DiT and VAE decoder with the existing H3 W4 package.

```bash
uv sync --frozen --no-dev --extra reference
uv run --frozen --no-dev --extra reference onyx native-generate \
  --models artifacts/models/h3-w4 \
  --reference room.png --reference chair.png \
  --prompt "Add the chair from <Picture 2> to the room in <Picture 1>." \
  --width 1024 --height 1024 --seed 42 \
  --output artifacts/native-edit.png
```

Pass `--reference` once per image, up to 16 times. `<Picture 1>` refers to the first argument. Each image must have sides between 128 and 8192 pixels and an aspect ratio of at most 4:1. Larger reference sets and output sizes increase the number of tokens and the memory required. The 16-reference path was verified with square inputs and 1024×1024 output on an M5 Max with 36 GB of unified memory. Reference edits are exposed through the CLI. [16-reference validation](../benchmarks/results/m5-max-36gb-h3-ref16-adaln-v1.json)

For 1024² output with one reference on M5 Max 36 GiB, add `--priority low-memory` to reduce memory held during preparation. The [1024² teapot edit](OPTIMIZATION_CAMPAIGN.md#single-reference-preparation) used 6.03 GiB at the sampled process-tree peak and took 0.56 s longer than the previous low-memory implementation. Larger images and later stages can raise the peak. On the same device with one 32×32 reference grid and up to 1,185 conditioning tokens, a [successful modulation cache write](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-single-reference-fills) also allows DiT to reuse projection buffers and [index the compact table](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-low-memory-fills). At 1,186–1,280 tokens, both [successful writes](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-fills) and [cache hits](OPTIMIZATION_CAMPAIGN.md#serial-buffers-on-longer-low-memory-hits) reuse the buffers. Both [cache hits](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-hits) and [successful writes](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-low-memory-fills) index the compact table. With `--no-modulation-cache`, the same low-memory single-reference path [reuses buffers](OPTIMIZATION_CAMPAIGN.md#serial-buffers-with-modulation-caching-disabled) and [indexes the in-memory table](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-with-caching-disabled-in-low-memory-mode) through 1,280 tokens. Reuse trades extra scale reads for a lower DiT peak.

In 0.6.0, `--priority performance` reuses vision features for unchanged reference images. It reconstructs image order and token positions for each request. For eligible [single-reference edits](PROFILES.md#user-priorities), this priority also pipelines two DiT blocks. Choose `--priority low-memory` for individual submissions. The local cache keeps up to 512 MiB of completed entries under `~/Library/Caches/onyx-infer/reference-vision`. Entries contain derived tensors. Remove this directory to clear them. Omit the priority or use `low-memory` to bypass this cache. By default, VAE encoding and seeded sampling run on every edit.

For repeated edits with `--priority performance`, add `--reference-vae-cache "$HOME/Library/Caches/onyx-infer/reference-vae"`. This optional second cache stores each image’s blended FP32 mean and log variance. It still samples each reference in order with the new seed. Use a trusted local directory. Remove its `onyx-conditioning-v1` subdirectory to clear these image-derived tensors. Omit the flag to disable reuse. The existing vision cache has a separate location and lifetime. See [profiles](PROFILES.md#reference-vae-conditioning) for hit reporting and limits.

On M5 Max 36 GiB, `--priority performance` selects FP32-scale NAX projections and indexed modulation on eligible 1024² modulation cache hits with up to [1,280 combined text and vision tokens](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-longer-single-reference-hits) for one reference or 2,216 for two. A [successful first write](OPTIMIZATION_CAMPAIGN.md#longer-single-reference-fills) with one reference uses NAX and gathered modulation through 1,280 tokens. From 1,186 through 1,280 tokens, [hits](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-hits) and [successful writes](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-single-reference-fills) pipeline two blocks for lower latency at a higher peak. With one 32×32 reference grid and `--no-modulation-cache`, eligible edits use FP32-scale NAX with gathered modulation. They [pipeline two blocks through 1,185 tokens](OPTIMIZATION_CAMPAIGN.md#two-block-nax-with-modulation-caching-disabled) and [also at 1,186–1,280 tokens](OPTIMIZATION_CAMPAIGN.md#two-block-submission-on-longer-lazy-nax-edits). At [1,281–1,536 combined tokens](OPTIMIZATION_CAMPAIGN.md#one-submission-per-block-on-long-lazy-nax-edits), the same single-reference path keeps NAX and submits one DiT block at a time. Above 1,536 it keeps MPSGraph Q4. Two references keep individual submissions and [index the saved table immediately](OPTIMIZATION_CAMPAIGN.md#indexed-modulation-on-two-reference-fills). See [profile limits](PROFILES.md#user-priorities) and [low-memory single-reference edits](NATIVE_TUNING.md#dit-modulation-for-reference-edits).

To try indexed modulation on other reference edits, omit `--priority` and prefix the generation command with `ONYX_DIT_INDEXED_MODULATION=1`. It uses a compact modulation table for reference edits. The reported memory figures come from the verified 16-reference case.

For a replay case, record the inputs in `request.references` in order, with each file's byte size, SHA-256 and local path. A relative path is resolved from the case file's directory. Include a standalone `{references}` argument in the generator command to pass the verified files to `onyx native-generate`.
