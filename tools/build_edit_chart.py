"""Plot three paired 1,280-token edit experiments from their accepted samples."""

import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = (
    ("hit-nax", "FP32-scale NAX", "FP32 缩放 NAX"),
    ("hit-indexed", "Indexed modulation", "索引调制"),
    ("depth", "Two blocks in flight", "双块流水线"),
)


def measurements():
    identity = None
    for name, en, zh in EXPERIMENTS:
        path = ROOT / "benchmarks/results" / f"m5-max-36gb-long-reference-{name}-v1.json"
        record = json.loads(path.read_text())
        episode, = record["episodes"].values()
        key = (record["machine"], episode["pack_report_sha256"], record["prompts"]["1280"],
               record["identities"]["1280"])
        if identity is not None and key != identity:
            raise ValueError(f"{path} has a different device, model, prompt or output")
        identity = key
        attempt = episode["full"]["1280"]["attempts"][-1]
        runs = attempt["samples"]
        if not attempt["valid"] or "".join(r["arm"] for r in runs) != "ABBABAABABBA":
            raise ValueError(f"Invalid edit comparison in {path}")
        for run in runs:
            if (run["seed"] != 777 or run["token_count"] != 1280 or run["foreign_count"]
                    or run["swap_delta_bytes"] > 0 or run["reference_vae_cache"] != ["hit"]
                    or run["vision_cache"] != "Reference vision cache: 1/1 hits"
                    or run["dit"]["modulation_cache_status"] != "hit"
                    or run["dit"]["priority"] != "performance"):
                raise ValueError(f"Unexpected run conditions in {path}")

        def paired_medians(metric):
            return [median(median(r[metric] for r in runs[i:i+4] if r["arm"] == arm)
                           for i in (0, 4, 8)) for arm in "AB"]

        yield en, zh, paired_medians("seconds"), [v / 2**30 for v in paired_medians("peak_physical_bytes")]


def chart(rows, chinese):
    title = "单参考图编辑 · 1,280 个图文 token" if chinese else "One reference · 1,280 combined tokens"
    caption = ("实线连接同一轮对照，虚线表示下一轮重新测量基线。" if chinese else
               "Solid segments compare each pair. Dotted lines lead to a new baseline.")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 506" role="img">',
        f'<title>{title}</title><desc>{caption}</desc>',
        '<rect width="840" height="506" rx="18" fill="#10141c"/>',
        '<g font-family="system-ui, sans-serif" fill="#edf2fa">',
    ]

    def label(x, y, value, size=17, color="#edf2fa", anchor="middle", weight=500):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{weight}" fill="{color}">{value}</text>')

    label(28, 39, title, 23, anchor="start", weight=700)
    label(810, 39, "M5 Max  ·  36 GiB", 17, "#b4c0d1", "end")
    for i, (en, zh, times, _) in enumerate(rows):
        x = 189 + i * 249
        label(x, 88, zh if chinese else en, 18, weight=650)
        label(x, 116, f"−{100 * (1 - times[1]/times[0]):.1f}%", 21, "#ff9385", weight=700)
    for column, heading, color, top, ticks in (
        (2, "端到端耗时 (s)" if chinese else "End to end (s)", "#ff9385", 171, (36, 30, 24)),
        (3, "峰值物理内存 (GiB)" if chinese else "Peak physical memory (GiB)", "#63d9ae", 352, (8, 6, 4)),
    ):
        label(810, top-23, heading, 16, color, "end", 650)
        for j, tick in enumerate(ticks):
            y = top + 52*j
            label(48, y+5, tick, 15, "#b4c0d1", "end")
            parts.append(f'<path d="M65 {y}H810" stroke="#2b3547"/>')
        previous = None
        paths_at = len(parts)
        for i, row in enumerate(rows):
            for side, value in enumerate(row[column]):
                x = 111 + 249*i + 156*side
                y = round(top + (ticks[0]-value)*104/(ticks[0]-ticks[-1]), 2)
                if previous:
                    stroke = (f'stroke="{color}" stroke-width="4"' if side else
                              'stroke="#8493a8" stroke-width="2" stroke-dasharray="3 6"')
                    parts.insert(paths_at, f'<path d="M{previous}L{x} {y}" {stroke}/>')
                fill = color if side else "#10141c"
                parts.append(f'<circle cx="{x}" cy="{y}" r="6" stroke="{color}" stroke-width="3" fill="{fill}"/>')
                label(x, y-14, f"{value:.2f}", 18, weight=650)
                previous = f"{x} {y}"
    label(420, 486, caption, 16, "#b4c0d1")
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = list(measurements())
    for lang in ("en", "zh-CN"):
        path = ROOT / "site/assets" / f"edit-progress-{lang}.svg"
        svg = chart(rows, lang == "zh-CN")
        if args.check:
            if path.read_text() != svg:
                raise SystemExit(f"Regenerate {path} with python3 tools/build_edit_chart.py")
        else:
            path.write_text(svg)
