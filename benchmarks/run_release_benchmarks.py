"""Measure the two release priorities on the same H3 W4 replay requests."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import psutil

from ab_compare import case_request, macos_device, native_stage_pids, wait_for_idle
from onyx import __version__
from onyx.artifacts import sha256_file
from onyx.replay import ProcessMonitor

PRIORITIES = ("performance", "low-memory")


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
        super().__init__(process)
        self.foreign = set()
        self.last_contention_check = 0.0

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


def measure(request, priority, args, png):
    command = [
        sys.executable, "-m", "onyx.native", "--priority", priority,
        "--models", str(args.models), "--native-bin", str(args.native_bin), "--output", str(png),
        "--width", str(request["size"]["width"]), "--height", str(request["size"]["height"]),
        "--prompt", request["prompt"], "--seed", str(request["seed"]), "--measure-dit",
        "--modulation-cache", str(args.output.with_suffix(".cache")),
    ]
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
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--native-bin", type=Path, default=Path(".build/onyx-native"))
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-1k", type=int, default=3)
    parser.add_argument("--runs-4k", type=int, default=1)
    args = parser.parse_args()
    if sys.platform != "darwin" or min(args.runs_1k, args.runs_4k) < 1:
        parser.error("Run on macOS with at least one sample per priority at each resolution")
    for name in ("models", "native_bin", "target", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        parser.error("Output already exists. Choose a new result file to preserve the existing evidence.")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Run from a clean checkout of the release")
    release = f"v{__version__}"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tag = subprocess.run(["git", "rev-parse", "--verify", f"refs/tags/{release}^{{commit}}"],
                         capture_output=True, text=True)
    if tag.returncode or tag.stdout.strip() != commit:
        parser.error(f"Check out release tag {release} before benchmarking")
    device = macos_device()
    target = json.loads(args.target.read_text())
    for key in ("chip", "physical_memory_bytes", "model_identifier"):
        if device[key] != target[key]:
            parser.error(f"{key} does not match the requested target")
    data = {
        "release": release,
        "commit": commit,
        "device": device,
        "model": "MiniMax-H3-Image W4",
        "model_manifest_digest": json.loads((args.models / "package-report.json").read_text())["semantic_digest"],
        "native_sha256": sha256_file(args.native_bin),
        "metallib_sha256": sha256_file(args.native_bin.with_name("onyx_q4.metallib")),
        "method": "One warm-up at 1024² per priority, then rotate the priority order. Measure launcher process wall time and sample the sum of macOS physical footprints of the launcher and descendants every 20 ms. Report medians of per-run measurements.",
        "requests": {},
        "excluded": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    png = args.output.with_suffix(".png")
    for size, count in ((1024, args.runs_1k), (4096, args.runs_4k)):
        case = Path(f"benchmarks/requests/teapot-{size}.json")
        request = case_request(case)
        if size == 1024:
            for priority in PRIORITIES:
                print(f"Warming {priority}", flush=True)
                measure(request, priority, args, png)
        samples = defaultdict(list)
        for repeat in range(count):
            order = PRIORITIES if repeat % 2 == 0 else PRIORITIES[::-1]
            for priority in order:
                print(f"{size}² {priority} {repeat + 1}/{count}", flush=True)
                for _ in range(3):
                    sample = measure(request, priority, args, png)
                    if not sample["overlapping_native_pids"]:
                        break
                    data["excluded"].append({"size": size, "priority": priority, **sample})
                    print(f"Retrying sample overlapped by native processes {sample['overlapping_native_pids']}", flush=True)
                else:
                    raise RuntimeError("Could not record an uncontended sample after three attempts")
                if not sample["peak_dit_physical_bytes"] or sample["dit"]["modulation_cache_status"] != "hit":
                    raise RuntimeError("Expected DiT memory evidence and a warm modulation cache")
                print(json.dumps(sample, ensure_ascii=False), flush=True)
                samples[priority].append(sample)
        for field in ("png_sha256", "latent_sha256"):
            if len({sample[field] for arm in samples.values() for sample in arm}) != 1:
                raise RuntimeError(f"{size}² {field} differs across priorities")
        data["requests"][str(size)] = {"case": str(case), "samples": samples}
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    if sys.platform == "darwin":
        proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(RUsage)]
        proc_pid_rusage.restype = ctypes.c_int
    main()
