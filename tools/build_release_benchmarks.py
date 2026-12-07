"""Render the current release benchmark into both READMEs and the homepage."""

import argparse
import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = "benchmarks/results/current-release.json"
DETAILS = "docs/OPTIMIZATION_CAMPAIGN.md#reproduce-the-current-release"
GITHUB = "https://github.com/phantom5125/onyx-infer"
START = "<!-- release-benchmark:start -->"
END = "<!-- release-benchmark:end -->"
PRIORITIES = ("performance", "low-memory")
MEASUREMENT_PATHS = (
    "CMakeLists.txt", "pyproject.toml", "uv.lock", "config", "ops", "runtime", "schema", "src",
    "benchmarks/requests", "benchmarks/ab_compare.py", "benchmarks/run_release_benchmarks.py",
)


def source_digest():
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *MEASUREMENT_PATHS], cwd=ROOT)
    digest = hashlib.sha256()
    for name in sorted(filter(None, files.split(b"\0"))):
        digest.update(name + b"\0")
        digest.update(hashlib.sha256((ROOT / name.decode()).read_bytes()).digest())
    return digest.hexdigest()


def summarize(data):
    rows = []
    for size in ("1024", "4096"):
        runs = data["requests"][size]["samples"]
        counts = {len(runs[mode]) for mode in PRIORITIES}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(f"{size}² requires equal, nonzero sample counts")
        for field in ("png_sha256", "latent_sha256"):
            if len({sample[field] for mode in PRIORITIES for sample in runs[mode]}) != 1:
                raise ValueError(f"{size}² {field} differs between samples")
        for mode in PRIORITIES:
            for sample in runs[mode]:
                if sample["overlapping_native_pids"] or sample["peak_physical_bytes"] <= 0 or sample["seconds"] <= 0:
                    raise ValueError(f"{size}² {mode} has an invalid sample")
        wall = {mode: median(sample["seconds"] for sample in runs[mode]) for mode in PRIORITIES}
        memory = {mode: median(sample["peak_physical_bytes"] for sample in runs[mode]) for mode in PRIORITIES}
        fastest = min(wall, key=wall.get)
        smallest = min(memory, key=memory.get)
        rows.append((f"{size}×{size}", f"{wall[fastest]:.1f}", fastest,
                     f"{memory[smallest] / 2**30:.2f}", smallest, counts.pop()))
    return rows


def hardware_label(data):
    chip = data["device"]["chip"].removeprefix("Apple ")
    gib = data["device"]["physical_memory_bytes"] / 2**30
    return chip, f"{gib:g} GiB"


def markdown(data, rows, chinese):
    chip, ram = hardware_label(data)
    release = data["release"]
    release_link = f"[{release}]({GITHUB}/releases/tag/{release})"
    if chinese:
        intro = f"{release_link} · {chip}（{ram}）· {data['model']} · 单张茶壶图，6 步采样，DiT 调制缓存已预热。"
        header = "| 分辨率 | 最快端到端 | 最低峰值物理内存 | 每档运行次数 |"
        seconds = "秒"
        details = f"比较两种 `--priority` 的测量中位数。内存为生成进程树的物理内存采样峰值。[原始数据]({EVIDENCE}) · [复现方法]({DETAILS})"
    else:
        intro = f"{release_link} · {chip} ({ram}) · {data['model']} · one teapot image, six steps, warm DiT modulation cache."
        header = "| Resolution | Fastest end to end | Lowest peak physical memory | Runs per priority |"
        seconds = "s"
        details = f"Results are the best medians across the two `--priority` settings. Peak physical memory is sampled across the generation process tree. [Raw measurements]({EVIDENCE}) · [Reproduce]({DETAILS})"
    records = [
        f"| {size} | **{wall} {seconds}** (`{speed_mode}`) | **{memory} GiB** (`{memory_mode}`) | {runs} |"
        for size, wall, speed_mode, memory, memory_mode, runs in rows
    ]
    return "\n".join([intro, "", header, "| --- | ---: | ---: | ---: |", *records, "", details])


def homepage(data, rows):
    chip, ram = hardware_label(data)
    release = data["release"]
    records = [
        f"        <tr><th scope=\"row\">{size}</th><td><strong>{wall} s</strong><br><code>{speed_mode}</code></td>"
        f"<td><strong>{memory} GiB</strong><br><code>{memory_mode}</code></td><td>{runs}</td></tr>"
        for size, wall, speed_mode, memory, memory_mode, runs in rows
    ]
    body = "\n".join(records)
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
  <p>Results are the best medians across the two <code>--priority</code> settings. Peak physical memory is sampled across the generation process tree.
    <a href="{GITHUB}/blob/main/{EVIDENCE}">Raw measurements</a> ·
    <a href="{GITHUB}/blob/main/{DETAILS}">Reproduce</a></p>"""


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
    parser.add_argument("--source-digest", action="store_true", help="Print the measured build and benchmark input hash.")
    args = parser.parse_args()
    if args.source_digest:
        print(source_digest())
        return
    data = json.loads((ROOT / EVIDENCE).read_text())
    version = runpy.run_path(str(ROOT / "src/onyx/__init__.py"))["__version__"]
    if data.get("release") != f"v{version}" or data.get("source_sha256") != source_digest():
        raise SystemExit("Release benchmark evidence does not match this version and measurement source")
    rows = summarize(data)
    checks = [
        render(ROOT / "README.md", markdown(data, rows, chinese=False), args.check),
        render(ROOT / "README.zh-CN.md", markdown(data, rows, chinese=True), args.check),
        render(ROOT / "site/index.html", homepage(data, rows), args.check),
    ]
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
