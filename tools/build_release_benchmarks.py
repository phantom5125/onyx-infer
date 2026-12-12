"""Render the current release benchmark into both READMEs and the homepage."""

import argparse
import hashlib
import io
import json
import runpy
import subprocess
import tarfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = "benchmarks/results/current-release.json"
DETAILS = "docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release"
GITHUB = "https://github.com/phantom5125/onyx-infer"
START = "<!-- release-benchmark:start -->"
END = "<!-- release-benchmark:end -->"
PRIORITIES = ("performance", "low-memory")
FP32_VAE = "vae.fp32.v1"
BF16_VAE = "vae.ffn-input.bf16-matmul-gate.v2"
ATTENTION_ARMS = ("dense", "block-sparse")
DENSE_ATTENTION_PATH = "dit.attention.mpsgraph.v1"
MEASUREMENT_PATHS = (
    "CMakeLists.txt", "pyproject.toml", "uv.lock", "config", "ops", "runtime", "schema", "src",
    "benchmarks/requests", "benchmarks/ab_compare.py", "benchmarks/run_release_benchmarks.py",
)


def digest_files(files):
    digest = hashlib.sha256()
    for name, content in sorted(files):
        digest.update(name + b"\0")
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def source_digest():
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *MEASUREMENT_PATHS], cwd=ROOT)
    return digest_files((name, (ROOT / name.decode()).read_bytes()) for name in files.split(b"\0") if name)


def check_source(data, version, published):
    release = f"v{version}"
    if data.get("release") != release:
        raise ValueError("Release benchmark version differs from the package")
    ref = f"refs/tags/{release}"
    tagged = published and subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", ref], cwd=ROOT,
    ).returncode == 0
    if tagged:
        # A development checkout may have moved on. Verify both the immutable
        # record and its input bytes at the release tag, never just its label.
        original = subprocess.check_output(["git", "show", f"{ref}:{EVIDENCE}"], cwd=ROOT)
        if original != (ROOT / EVIDENCE).read_bytes():
            raise ValueError(f"Published evidence differs from {release}")
        tree = subprocess.check_output(["git", "archive", ref, "--", *MEASUREMENT_PATHS], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(tree), mode="r:") as archive:
            expected = digest_files(
                (entry.name.encode(), archive.extractfile(entry).read()) for entry in archive if entry.isfile()
            )
    else:
        expected = source_digest()
    if data.get("source_sha256") != expected:
        raise ValueError("Release benchmark evidence does not match the measurement source")


def summarize(data):
    rows = []
    for size in ("1024", "4096"):
        runs = data["requests"][size]["samples"]
        counts = {len(runs[mode]) for mode in PRIORITIES}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(f"{size}² requires equal, nonzero sample counts")
        if counts != {data["sampling_plan"][size]}:
            raise ValueError(f"{size}² sample count differs from the declared sampling plan")
        for field in ("png_sha256", "latent_sha256"):
            if len({sample[field] for mode in PRIORITIES for sample in runs[mode]}) != 1:
                raise ValueError(f"{size}² {field} differs between samples")
        for mode in PRIORITIES:
            for sample in runs[mode]:
                if sample["overlapping_native_pids"] or sample["peak_physical_bytes"] <= 0 or sample["seconds"] <= 0:
                    raise ValueError(f"{size}² {mode} has an invalid sample")
                if (sample["vae_numeric_path"] != FP32_VAE or sample["vae_decode_batch"] != 25
                        or sample["dit"]["priority"] != mode or sample["dit"]["modulation_cache_status"] != "hit"):
                    raise ValueError(f"{size}² {mode} differs from the declared release configuration")
                if sample["dit"].get("attention_numeric_path", DENSE_ATTENTION_PATH) != DENSE_ATTENTION_PATH:
                    raise ValueError(f"{size}² {mode} requires dense attention in the release table")
        wall = {mode: median(sample["seconds"] for sample in runs[mode]) for mode in PRIORITIES}
        memory = {mode: median(sample["peak_physical_bytes"] for sample in runs[mode]) for mode in PRIORITIES}
        fastest = min(wall, key=wall.get)
        smallest = min(memory, key=memory.get)
        rows.append((f"{size}×{size}", f"{wall[fastest]:.1f}", fastest,
                     f"{memory[smallest] / 2**30:.2f}", smallest, counts.pop()))
    return rows


def summarize_vae(data):
    if not data["sampling_plan"]["compare_vae"]:
        return None
    summaries = {}
    for size in ("1024", "4096"):
        record = data["requests"][size]
        blocks = record["vae_abba"]
        count = data["sampling_plan"][size]
        if len(blocks) != count or count < 3:
            raise ValueError(f"{size}² requires at least three complete VAE comparison blocks")
        for index, block in enumerate(blocks):
            a, b = (FP32_VAE, BF16_VAE) if index % 2 == 0 else (BF16_VAE, FP32_VAE)
            if [sample["vae_numeric_path"] for sample in block] != [a, b, b, a]:
                raise ValueError(f"{size}² VAE block {index + 1} has the wrong order")
            if next(sample for sample in block if sample["vae_numeric_path"] == FP32_VAE) != record["samples"]["performance"][index]:
                raise ValueError(f"{size}² VAE block {index + 1} has an inconsistent FP32 reference")
        samples = [sample for block in blocks for sample in block]
        latent = record["samples"]["performance"][0]["latent_sha256"]
        for sample in samples:
            if (sample["overlapping_native_pids"] or sample["peak_physical_bytes"] <= 0
                    or sample["seconds"] <= 0 or sample["stage_seconds"]["vae"] <= 0
                    or sample["vae_decode_batch"] != 25 or sample["latent_sha256"] != latent
                    or sample["dit"]["priority"] != "performance"
                    or sample["dit"]["modulation_cache_status"] != "hit"):
                raise ValueError(f"{size}² VAE comparison has an invalid or unmatched sample")

        summary = {}
        quality = data["vae_quality"][size]
        for arm in (FP32_VAE, BF16_VAE):
            runs = [sample for sample in samples if sample["vae_numeric_path"] == arm]
            if {sample["png_sha256"] for sample in runs} != {quality["png_sha256"][arm]}:
                raise ValueError(f"{size}² {arm} did not replay the exact image used for quality validation")
            arm_summary = {"swap_delta_bytes": max(sample["swap_delta_bytes"] for sample in runs)}
            for metric, read in (("wall", lambda sample: sample["seconds"]),
                                 ("vae", lambda sample: sample["stage_seconds"]["vae"]),
                                 ("peak", lambda sample: sample["peak_physical_bytes"])):
                middle = median(map(read, runs))
                block_medians = [
                    median(read(sample) for sample in block if sample["vae_numeric_path"] == arm)
                    for block in blocks
                ]
                arm_summary[metric] = middle
                arm_summary[f"{metric}_drift_pct"] = 100 * (max(block_medians) - min(block_medians)) / middle
            summary[arm] = arm_summary
        if ((quality["psnr_db"] is not None and quality["psnr_db"] < 40)
                or quality["luminance_ssim"] < 0.99 or quality["p99_rgb8_delta"] > 3):
            raise ValueError(f"{size}² VAE image quality failed the release contract")
        summaries[size] = summary

    full = summaries["4096"]
    if any(full[arm][f"{metric}_drift_pct"] > 5 for arm in (FP32_VAE, BF16_VAE) for metric in ("vae", "wall")):
        raise ValueError("VAE 4096² comparison exceeded the 5% block drift limit")
    if any(full[BF16_VAE][metric] >= full[FP32_VAE][metric] for metric in ("vae", "wall")):
        raise ValueError("BF16 FFN must improve both 4096² decoder and launcher wall medians")
    small = summaries["1024"]
    if small[BF16_VAE]["wall"] > 1.03 * small[FP32_VAE]["wall"]:
        raise ValueError("BF16 FFN regressed median 1024² launcher wall time by more than 3%")
    return summaries


def summarize_attention(data):
    if not data["sampling_plan"].get("compare_attention"):
        return None
    metrics = {
        "wall": lambda sample: sample["seconds"],
        "dit": lambda sample: sample["stage_seconds"]["dit"],
        "peak": lambda sample: sample["peak_physical_bytes"],
        "dit_peak": lambda sample: sample["peak_dit_physical_bytes"],
    }
    for size in ("1024", "4096"):
        record = data["requests"][size]
        blocks = record["attention_abba"]
        count = data["sampling_plan"][size]
        if len(blocks) != count or count < 3:
            raise ValueError(f"{size}² requires at least three complete attention comparison blocks")
        for index, block in enumerate(blocks):
            a, b = ATTENTION_ARMS if index % 2 == 0 else ATTENTION_ARMS[::-1]
            if [sample["dit_attention_requested"] for sample in block] != [a, b, b, a]:
                raise ValueError(f"{size}² attention block {index + 1} has the wrong order")
            first_dense = next(sample for sample in block if sample["dit_attention_requested"] == "dense")
            if first_dense != record["samples"]["performance"][index]:
                raise ValueError(f"{size}² attention block {index + 1} has an inconsistent dense reference")
        samples = [sample for block in blocks for sample in block]
        if any(sample["overlapping_native_pids"] or sample["swap_delta_bytes"] > 0
               or any(read(sample) <= 0 for read in metrics.values())
               or sample["vae_numeric_path"] != FP32_VAE or sample["vae_decode_batch"] != 25
               or sample["dit"]["priority"] != "performance"
               or sample["dit"]["graph_batch_depth"] != 2
               or sample["dit"]["modulation_cache_status"] != "hit" for sample in samples):
            raise ValueError(f"{size}² attention comparison has an invalid sample")

        summary, paths = {}, {}
        for arm in ATTENTION_ARMS:
            runs = [sample for sample in samples if sample["dit_attention_requested"] == arm]
            numeric_paths = {sample["dit"]["attention_numeric_path"] for sample in runs}
            if len(numeric_paths) != 1:
                raise ValueError(f"{size}² {arm} did not keep the same numerical path")
            paths[arm] = numeric_paths.pop()
            sparse = size == "4096" and arm == "block-sparse"
            if sparse:
                if (not paths[arm].startswith("dit.attention.block-list.")
                        or any(not 0 < sample["dit"]["attention_density"] < 1
                               or not 0 < sample["dit"]["attention_sparse_calls"] <= sample["dit"]["attention_grouped_calls"]
                               for sample in runs)):
                    raise ValueError("4096² candidate requires an observed sparse attention path")
            elif paths[arm] != DENSE_ATTENTION_PATH or any(
                sample["dit"]["attention_sparse_calls"] or sample["dit"]["attention_grouped_calls"] for sample in runs
            ):
                raise ValueError(f"{size}² {arm} should have used dense attention")

            arm_summary = {}
            for field in ("png_sha256", "latent_sha256"):
                hashes = {sample[field] for sample in runs}
                if len(hashes) != 1:
                    raise ValueError(f"{size}² {arm} failed {field} replay")
                arm_summary[field] = hashes.pop()
            for metric, read in metrics.items():
                middle = median(map(read, runs))
                block_medians = [median(read(sample) for sample in block if sample["dit_attention_requested"] == arm)
                                 for block in blocks]
                arm_summary[metric] = middle
                arm_summary[f"{metric}_block_medians"] = block_medians
                arm_summary[f"{metric}_drift_pct"] = 100 * (max(block_medians) - min(block_medians)) / middle
            summary[arm] = arm_summary

        dense, candidate = (summary[arm] for arm in ATTENTION_ARMS)
        if size == "1024":
            if any(candidate[field] != dense[field] for field in ("png_sha256", "latent_sha256")):
                raise ValueError("1024² fallback differs from the default output")
            continue
        for metric in ("wall", "dit"):
            if any(summary[arm][f"{metric}_drift_pct"] > 5 for arm in ATTENTION_ARMS):
                raise ValueError(f"4096² attention comparison exceeded the 5% {metric} block drift limit")
            block_key = f"{metric}_block_medians"
            if any(new >= old for old, new in zip(dense[block_key], candidate[block_key], strict=True)):
                raise ValueError(f"4096² block-sparse attention must improve {metric} in each block")
        if any(candidate[metric] > 1.05 * dense[metric] for metric in ("peak", "dit_peak")):
            raise ValueError("4096² block-sparse attention exceeded the 5% peak footprint limit")
        for name in ("teapot", "lettering", "detail"):
            quality = data["attention_quality"][name]
            if (quality["numeric_paths"] != paths or not 0.95 <= quality["luminance_ssim"] <= 1
                    or quality["visual_review"] != "pass"):
                raise ValueError(f"4096² block-sparse attention failed the {name} quality contract")
            if name == "teapot" and any(quality[field][arm] != summary[arm][field]
                                       for field in ("png_sha256", "latent_sha256") for arm in ATTENTION_ARMS):
                raise ValueError("4096² block-sparse runs did not replay the image used for quality validation")
    return summary


def hardware_label(data):
    chip = data["device"]["chip"].removeprefix("Apple ")
    gib = data["device"]["physical_memory_bytes"] / 2**30
    return chip, f"{gib:g} GiB"


def markdown(data, rows, chinese, vae=None, attention=None):
    chip, ram = hardware_label(data)
    release = data["release"]
    release_link = f"[{release}]({GITHUB}/releases/tag/{release})"
    if chinese:
        intro = f"{release_link} · {chip}（{ram}）· {data['model']} · 单张茶壶图，6 步采样，DiT 调制缓存已预热。"
        header = "| 分辨率 | 最快端到端 | 最低峰值物理内存 | 每档运行次数 |"
        seconds = "秒"
        details = f"两种 `--priority` 均使用稠密 DiT attention 和 FP32 VAE，表中比较测量中位数。内存为生成进程树的物理内存采样峰值。[原始数据]({EVIDENCE}) · [复现方法]({DETAILS})"
    else:
        intro = f"{release_link} · {chip} ({ram}) · {data['model']} · one teapot image, six steps, warm DiT modulation cache."
        header = "| Resolution | Fastest end to end | Lowest peak physical memory | Runs per priority |"
        seconds = "s"
        details = f"Results are the best medians across the two `--priority` settings with dense DiT attention and FP32 VAE decoding. Peak physical memory is sampled across the generation process tree. [Raw measurements]({EVIDENCE}) · [Reproduce]({DETAILS})"
    records = [
        f"| {size} | **{wall} {seconds}** (`{speed_mode}`) | **{memory} GiB** (`{memory_mode}`) | {runs} |"
        for size, wall, speed_mode, memory, memory_mode, runs in rows
    ]
    paragraphs = [intro, "", header, "| --- | ---: | ---: | ---: |", *records, "", details]
    if vae is not None:
        stock, candidate = vae["4096"][FP32_VAE], vae["4096"][BF16_VAE]
        count = data["sampling_plan"]["4096"] * 2
        if chinese:
            paragraphs += ["", f"在同一构建上，4096×4096 的实验选项 `--vae-precision bf16-ffn` "
                           f"将 VAE 中位耗时从 **{stock['vae']:.2f} 秒降到 {candidate['vae']:.2f} 秒**，"
                           f"整图从 **{stock['wall']:.1f} 秒降到 {candidate['wall']:.1f} 秒**。"
                           f"使用 `performance`，每种精度 {count} 次交替测量。[验证与复现]({DETAILS})"]
        else:
            paragraphs += ["", f"The experimental `--vae-precision bf16-ffn` option reduced median 4096×4096 "
                           f"decoder time from **{stock['vae']:.2f} to {candidate['vae']:.2f} s** and median "
                           f"end-to-end time from **{stock['wall']:.1f} to {candidate['wall']:.1f} s**. Both arms "
                           f"used `performance` on the same build, with {count} interleaved runs per precision. "
                           f"[Validation and reproduction]({DETAILS})"]
    if attention is not None:
        dense, sparse = (attention[arm] for arm in ATTENTION_ARMS)
        count = data["sampling_plan"]["4096"] * 2
        if chinese:
            paragraphs += ["", f"在同一构建上，4096×4096 的实验选项 `--dit-attention block-sparse` "
                           f"将 DiT 中位耗时从 **{dense['dit']:.1f} 秒降到 {sparse['dit']:.1f} 秒**，"
                           f"整图从 **{dense['wall']:.1f} 秒降到 {sparse['wall']:.1f} 秒**。"
                           f"使用 `performance` 和 FP32 VAE，每种 attention 路径 {count} 次交替测量。"
                           f"[画质验证与复现]({DETAILS})"]
        else:
            paragraphs += ["", f"The experimental `--dit-attention block-sparse` option reduced median 4096×4096 "
                           f"DiT time from **{dense['dit']:.1f} to {sparse['dit']:.1f} s** and median end-to-end time "
                           f"from **{dense['wall']:.1f} to {sparse['wall']:.1f} s**. Both arms used `performance` "
                           f"and FP32 VAE on the same build, with {count} interleaved runs per attention path. "
                           f"[Quality validation and reproduction]({DETAILS})"]
    return "\n".join(paragraphs)


def homepage(data, rows, vae=None, attention=None):
    chip, ram = hardware_label(data)
    release = data["release"]
    records = [
        f"        <tr><th scope=\"row\">{size}</th><td><strong>{wall} s</strong><br><code>{speed_mode}</code></td>"
        f"<td><strong>{memory} GiB</strong><br><code>{memory_mode}</code></td><td>{runs}</td></tr>"
        for size, wall, speed_mode, memory, memory_mode, runs in rows
    ]
    body = "\n".join(records)
    comparison = ""
    if attention is not None:
        dense, sparse = (attention[arm] for arm in ATTENTION_ARMS)
        comparison = (
            f"\n  <p>The experimental <code>--dit-attention block-sparse</code> option reduced median 4096×4096 DiT "
            f"time from <strong>{dense['dit']:.1f} to {sparse['dit']:.1f} s</strong> and median end-to-end time from "
            f"<strong>{dense['wall']:.1f} to {sparse['wall']:.1f} s</strong>. Both arms used <code>performance</code> "
            f"and FP32 VAE on the same build, with {data['sampling_plan']['4096'] * 2} interleaved runs per attention path. "
            f'<a href="{GITHUB}/blob/{release}/{DETAILS}">Quality validation and reproduction</a></p>'
        )
    return f"""  <div class="section-head">
    <h2>Performance in <a href="{GITHUB}/releases/tag/{release}">{release}</a></h2>
    <p class="lede">{chip} ({ram}) · {data["model"]} · one teapot image, six steps, warm DiT modulation cache.</p>
  </div>
  <div class="tbl-card">
    <table>
      <thead><tr><th scope="col">Resolution</th><th scope="col">Fastest end to end</th><th scope="col">Lowest peak physical memory</th><th scope="col">Runs per priority</th></tr></thead>
      <tbody>
{body}
      </tbody>
    </table>
  </div>
  <p>Results are the best medians across the two <code>--priority</code> settings with dense DiT attention and FP32 VAE decoding. Peak physical memory is sampled across the generation process tree.
    <a href="{GITHUB}/blob/{release}/{EVIDENCE}">Raw measurements</a> ·
    <a href="{GITHUB}/blob/{release}/{DETAILS}">Reproduce</a></p>""" + (
        f"\n  <p>The experimental <code>--vae-precision bf16-ffn</code> option reduced median 4096×4096 decoder "
        f"time from <strong>{vae['4096'][FP32_VAE]['vae']:.2f} to {vae['4096'][BF16_VAE]['vae']:.2f} s</strong> "
        f"and median end-to-end time from <strong>{vae['4096'][FP32_VAE]['wall']:.1f} to "
        f"{vae['4096'][BF16_VAE]['wall']:.1f} s</strong>. Both arms used <code>performance</code> on the same "
        f"build, with {data['sampling_plan']['4096'] * 2} interleaved runs per precision. "
        f'<a href="{GITHUB}/blob/{release}/{DETAILS}">Validation and reproduction</a></p>'
        if vae is not None else ""
    ) + comparison


def render(path, text, check):
    source = path.read_text()
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError(f"Expected exactly one release benchmark block in {path.relative_to(ROOT)}")
    before, remainder = source.split(START, 1)
    _, after = remainder.split(END, 1)
    updated = f"{before}{START}\n\n{text}\n\n{END}{after}"
    if updated == source:
        return True
    if check:
        print(f"Regenerate the release benchmark in {path.relative_to(ROOT)}")
        return False
    path.write_text(updated)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check that the published tables match the evidence.")
    parser.add_argument("--published", action="store_true",
                        help="With --check, verify a published release against its tag when available.")
    parser.add_argument("--source-digest", action="store_true", help="Print the measured build and benchmark input hash.")
    args = parser.parse_args()
    if args.published and not args.check:
        parser.error("--published requires --check")
    if args.source_digest:
        print(source_digest())
        return
    data = json.loads((ROOT / EVIDENCE).read_text())
    version = runpy.run_path(str(ROOT / "src/onyx/__init__.py"))["__version__"]
    check_source(data, version, args.published)
    rows = summarize(data)
    vae = summarize_vae(data)
    attention = summarize_attention(data)
    checks = [
        render(ROOT / "README.md", markdown(data, rows, chinese=False, vae=vae, attention=attention), args.check),
        render(ROOT / "README.zh-CN.md", markdown(data, rows, chinese=True, vae=vae, attention=attention), args.check),
        render(ROOT / "site/index.html", homepage(data, rows, vae=vae, attention=attention), args.check),
    ]
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
