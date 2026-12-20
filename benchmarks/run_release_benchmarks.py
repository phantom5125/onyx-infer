"""Measure the two release priorities on the same H3 W4 replay requests."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from ab_compare import case_request, macos_device, native_stage_pids, wait_for_idle
from onyx import __version__
from onyx.artifacts import sha256_file
from onyx.native import VAE_NUMERIC_PATHS, stage_details
from onyx.replay import ProcessMonitor

ROOT = Path(__file__).resolve().parents[1]
PRIORITIES = ("performance", "low-memory")
VAE_ARMS = ("fp32", "bf16-ffn")
ATTENTION_ARMS = ("dense", "block-sparse")
DENSE_ATTENTION_PATH = "dit.attention.mpsgraph.v1"


class RUsage(ctypes.Structure):
    """macOS sys/resource.h rusage_info_v0."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint",
            "proc_start_abstime", "proc_exit_abstime",
        )
    ]


class FootprintMonitor(ProcessMonitor):
    def __init__(self, process):
        # Preserve the release series’ best-effort sums on failed rusage reads.
        super().__init__(process, require_complete_footprint=False)
        self.foreign = set()
        self.last_contention_check = 0.0
        self.error = None

    @staticmethod
    def memory_bytes(process):
        usage = RUsage()
        if proc_pid_rusage(process.pid, 0, ctypes.byref(usage)) != 0:
            return 0, 0
        return usage.resident_size, usage.phys_footprint

    def sample(self):
        super().sample()
        now = time.monotonic()
        if not self.stop.is_set() and now - self.last_contention_check >= 0.4:
            self.last_contention_check = now
            self.foreign.update(native_stage_pids(exclude=(self.process.pid,), root=self.process.pid))

    def run(self):
        try:
            super().run()
        except Exception as error:
            self.error = error


def measure(request, priority, args, png, vae_precision="fp32", dit_attention="dense"):
    command = [
        sys.executable, "-m", "onyx.native", "--priority", priority,
        "--models", str(args.models), "--native-bin", str(args.native_bin), "--output", str(png),
        "--width", str(request["size"]["width"]), "--height", str(request["size"]["height"]),
        "--prompt", request["prompt"], "--seed", str(request["seed"]), "--measure-dit",
        "--modulation-cache", str(args.output.with_suffix(".cache")),
    ]
    if vae_precision != "fp32":
        command.extend(["--vae-precision", vae_precision])
    if dit_attention != "dense":
        command.extend(["--dit-attention", dit_attention])
    environment = {key: value for key, value in os.environ.items() if not key.startswith("ONYX_")}
    wait_for_idle(60)
    if native_stage_pids():
        raise RuntimeError("Another Onyx GPU job is running")
    swap_before = psutil.swap_memory().used
    began = time.monotonic()
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment) as child:
        with FootprintMonitor(psutil.Process(child.pid)) as monitor:
            stdout, stderr = child.communicate()
        elapsed = time.monotonic() - began
        if child.returncode:
            raise RuntimeError(stderr)
    result = json.loads(stdout)
    dit = result["dit_measurements"]
    vae = stage_details("vae", result["stage_logs"]["vae"]["stdout"])
    if monitor.error is not None:
        raise RuntimeError("The process-tree monitor failed during the measurement") from monitor.error
    if not monitor.samples or monitor.peak_footprint <= 0:
        raise RuntimeError("No physical footprints were captured")
    return {
        "seconds": elapsed,
        "peak_physical_bytes": monitor.peak_footprint,
        "peak_dit_physical_bytes": dit["peak_footprint_bytes"],
        "swap_delta_bytes": psutil.swap_memory().used - swap_before,
        "overlapping_native_pids": sorted(monitor.foreign),
        "png_sha256": sha256_file(png),
        "latent_sha256": dit["latent_sha256"],
        "stage_seconds": result["stage_seconds"],
        "dit": result["dit_execution"],
        "dit_attention_requested": dit_attention,
        "vae_numeric_path": vae.get("numeric_path"),
        "vae_decode_batch": vae.get("decode_batch"),
    }


def sample(request, size, priority, args, data, vae_precision="fp32", dit_attention="dense"):
    mode = vae_precision if dit_attention == "dense" else dit_attention
    png = args.output.with_suffix(f".{size}.{priority}.{mode}.png")
    for _ in range(3):
        result = measure(request, priority, args, png, vae_precision, dit_attention)
        if not result["overlapping_native_pids"]:
            break
        data["excluded"].append({"size": size, "priority": priority, **result})
        print(f"Retrying sample overlapped by native processes {result['overlapping_native_pids']}", flush=True)
    else:
        raise RuntimeError("Could not record an uncontended sample after three attempts")
    if not result["peak_dit_physical_bytes"] or result["dit"]["modulation_cache_status"] != "hit":
        raise RuntimeError("Expected DiT memory evidence and a warm modulation cache")
    if result["vae_numeric_path"] != VAE_NUMERIC_PATHS[vae_precision] or result["vae_decode_batch"] != 25:
        raise RuntimeError("VAE arithmetic or tile batch does not match the requested release measurement")
    observed_path = result["dit"]["attention_numeric_path"]
    sparse_calls = result["dit"]["attention_sparse_calls"]
    grouped_calls = result["dit"]["attention_grouped_calls"]
    if size == 4096 and dit_attention == "block-sparse":
        if not observed_path.startswith("dit.attention.block-list.") or not 0 < sparse_calls <= grouped_calls:
            raise RuntimeError("The 4K sample did not use block-sparse attention")
    elif observed_path != DENSE_ATTENTION_PATH or sparse_calls or grouped_calls:
        raise RuntimeError("The sample did not use dense attention")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def record_size(size, count, args, data):
    case = Path(f"benchmarks/requests/teapot-{size}.json")
    request = case_request(ROOT / case)
    record = data["requests"].setdefault(str(size), {
        "case": str(case), "samples": {priority: [] for priority in PRIORITIES},
    })
    samples = record["samples"]
    if not samples["performance"]:
        warm = [(priority, "fp32", "dense") for priority in PRIORITIES] if size == 1024 else []
        if args.compare_vae:
            if size == 4096:
                warm.append(("performance", "fp32", "dense"))
            warm.append(("performance", "bf16-ffn", "dense"))
        if args.compare_attention:
            if size == 4096:
                warm.append(("performance", "fp32", "dense"))
            warm.append(("performance", "fp32", "block-sparse"))
        for priority, precision, attention in warm:
            print(f"Warming {size}² {priority} {precision} {attention}", flush=True)
            measure(request, priority, args, args.output.with_suffix(".warm.png"), precision, attention)
    for repeat in range(len(samples["performance"]), count):
        order = PRIORITIES if repeat % 2 == 0 else PRIORITIES[::-1]
        for priority in order:
            print(f"{size}² {priority} {repeat + 1}/{count}", flush=True)
            if priority == "performance" and args.compare_vae:
                first, second = VAE_ARMS if repeat % 2 == 0 else VAE_ARMS[::-1]
                block = [
                    sample(request, size, priority, args, data, precision)
                    for precision in (first, second, second, first)
                ]
                record.setdefault("vae_abba", []).append(block)
                # Use one preselected FP32 sample per block for the comparison between priorities.
                result = next(run for run in block if run["vae_numeric_path"] == VAE_NUMERIC_PATHS["fp32"])
            elif priority == "performance" and args.compare_attention:
                first, second = ATTENTION_ARMS if repeat % 2 == 0 else ATTENTION_ARMS[::-1]
                block = [
                    sample(request, size, priority, args, data, dit_attention=mode)
                    for mode in (first, second, second, first)
                ]
                record.setdefault("attention_abba", []).append(block)
                result = next(run for run in block if run["dit_attention_requested"] == "dense")
            else:
                result = sample(request, size, priority, args, data)
            samples[priority].append(result)
        partial = args.output.with_suffix(".part")
        partial.write_text(json.dumps(data, indent=2) + "\n")
        partial.replace(args.output)
    for field in ("png_sha256", "latent_sha256"):
        if len({result[field] for arm in samples.values() for result in arm}) != 1:
            raise RuntimeError(f"{size}² {field} differs across FP32 priorities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=Path(".build/onyx-native"))
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-1k", type=int, default=3)
    parser.add_argument("--runs-4k", type=int, default=1)
    parser.add_argument("--candidate", action="store_true", help="Measure a clean release candidate before its tag exists")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-vae", action="store_true", help="Use rotated FP32/BF16 FFN blocks at performance priority")
    comparison.add_argument("--compare-attention", action="store_true",
                            help="Use rotated dense/block-sparse attention blocks at performance priority")
    parser.add_argument("--resume", action="store_true", help="Resume after the last completed block of this exact campaign")
    args = parser.parse_args()
    if sys.platform != "darwin" or min(args.runs_1k, args.runs_4k) < 1:
        parser.error("Run on macOS with at least one sample per priority at each resolution")
    for name in ("models", "native_bin", "target", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.compare_vae or args.compare_attention) and min(args.runs_1k, args.runs_4k) < 3:
        parser.error("An interleaved comparison requires at least three blocks at each resolution")
    if args.output.exists() and not args.resume:
        parser.error("Output already exists. Choose a new result file to preserve the existing evidence.")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Run from a clean checkout of the release")
    release = f"v{__version__}"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not args.candidate:
        tag = subprocess.run(["git", "rev-parse", "--verify", f"refs/tags/{release}^{{commit}}"],
                             capture_output=True, text=True)
        if tag.returncode or tag.stdout.strip() != commit:
            parser.error(f"Check out release tag {release} or use --candidate before benchmarking")
    if subprocess.check_output([args.native_bin, "--version"], text=True).strip() != f"onyx-native {__version__}":
        parser.error(f"Rebuild the native executable for {release}")
    device = macos_device()
    target = json.loads(args.target.read_text())
    for key in ("chip", "physical_memory_bytes", "model_identifier"):
        if device[key] != target[key]:
            parser.error(f"{key} does not match the requested target")
    identity = {
        "release": release,
        "commit": commit,
        "source_sha256": subprocess.check_output(
            [sys.executable, ROOT / "tools/build_release_benchmarks.py", "--source-digest"], text=True,
        ).strip(),
        "device": device,
        "model": "MiniMax-H3-Image W4",
        "model_manifest_digest": json.loads((args.models / "package-report.json").read_text())["semantic_digest"],
        "native_sha256": sha256_file(args.native_bin),
        "metallib_sha256": sha256_file(args.native_bin.with_name("onyx_q4.metallib")),
        "sampling_plan": {"1024": args.runs_1k, "4096": args.runs_4k, "compare_vae": args.compare_vae,
                          "compare_attention": args.compare_attention},
    }
    data = dict(identity, requests={}, excluded=[])
    data["method"] = (
        "Warm both priorities at 1024² and rotate priority order. "
        "Measure launcher process wall time and sample the sum of macOS physical footprints of the launcher "
        "and descendants every 20 ms. Report medians."
    )
    if args.compare_vae:
        data["method"] += (
            " Warm FP32 and BF16 FFN at performance priority for each size, then rotate ABBA/BAAB blocks. "
            "The first FP32 sample of each block enters the release-priority comparison."
        )
    if args.compare_attention:
        data["method"] += (
            " Warm dense and block-sparse attention at performance priority for each size, then rotate "
            "ABBA/BAAB blocks. Use the first dense sample of each block in the release-priority comparison. "
            "Report 1024² block-sparse requests as dense fallback coverage."
        )
    if args.output.exists():
        saved = json.loads(args.output.read_text())
        if any(saved.get(key) != value for key, value in identity.items()):
            parser.error("Saved results do not match the source, build, model, hardware or sampling plan")
        data = saved
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for size, count in ((1024, args.runs_1k), (4096, args.runs_4k)):
        record_size(size, count, args, data)


if __name__ == "__main__":
    if sys.platform == "darwin":
        proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(RUsage)]
        proc_pid_rusage.restype = ctypes.c_int
    main()
