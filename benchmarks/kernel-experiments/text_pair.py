"""Reproduce #69 in a checkout with the archived text pair patch applied."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil
from safetensors.numpy import save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_release_benchmarks as bench


def prepare(work, models):
    tokenizer = Tokenizer.from_file(str(models / "tokenizer/tokenizer.json"))
    teapot = bench.case_request("benchmarks/requests/teapot-1024.json")["prompt"]
    moka = bench.case_request("benchmarks/requests/text-baseline-moka-pot.json")["prompt"]
    jobs = {}
    for name, prompt, seed in (("tea", teapot, 42), ("moka", moka, 43), ("long", " ".join([teapot] * 8), 44)):
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        jobs[name] = {"tokens": len(ids), "seed": seed}
        (work / f"{name}.json").write_text(json.dumps({"ids": ids, "count": len(ids)}))
        noise = np.random.default_rng(seed).standard_normal((24, 64, 64), dtype=np.float32)
        save_file({"latent": noise}, str(work / f"{name}.noise"))
    return jobs


def run(args, work):
    binary, models = args.native, args.models
    jobs = prepare(work, models)
    gold = json.loads(Path("benchmarks/results/current-release.json").read_text())["requests"]["1024"]["samples"]["performance"][0]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONYX_")}
    env.update(ONYX_TEXT_GRAPH_BATCH="1", ONYX_TEXT_PREFETCH_DEPTH="1")
    report = dict(device=bench.macos_device(), jobs=jobs, binary_sha256=bench.sha256_file(binary),
                  metallib_sha256=bench.sha256_file(binary.with_name("onyx_q4.metallib")),
                  warmups=[], excluded=[], samples=[])
    controls = {}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def text_command(name, other=None):
        cmd = [binary, "text", "--tokens", work / f"{name}.json", "--output", work / f"{name}.embedding",
               "--model", models / "text_encoder.onxpack", "--profile", "performance", "--weights", "stream",
               "--prefetch-weights"]
        if other:
            cmd.extend(["--pair-tokens", work / f"{other}.json", "--pair-output", work / f"{other}.embedding"])
        return cmd

    def idle():
        bench.wait_for_idle(240)
        if bench.native_stage_pids():
            raise RuntimeError("GPU busy")

    # A stock binary ignores the pair flags. Fail before collecting any timings.
    idle()
    (work / "bad.json").write_text('{"ids":[-1],"count":1}')
    bad = subprocess.run(text_command("tea", "bad"), env=env, capture_output=True, text=True)
    assert bad.returncode and "Invalid token ID" in bad.stderr and not list(work.glob("*.embedding"))
    idle()
    with subprocess.Popen(text_command("tea", "moka"), env=env, stderr=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stderr:
            if "native text layer 10/50" in line:
                proc.terminate()
                break
        proc.communicate(timeout=60)
        assert proc.returncode == -15 and not list(work.glob("*.embedding"))
    report["checks"] = ["invalid second token rejected", "SIGTERM after layer 10 left no embeddings"]
    save()

    def sample(arm, block, names):
        for name in names:
            for ext in ("embedding", "latent", "png"):
                (work / f"{name}.{ext}").unlink(missing_ok=True)
        idle()
        swap = psutil.swap_memory().used
        stages = []
        start = time.monotonic()

        def stage(name, cmd):
            t = time.monotonic()
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
                with bench.FootprintMonitor(psutil.Process(proc.pid)) as mon:
                    stdout, stderr = proc.communicate()
                elapsed = time.monotonic() - t
                if proc.returncode:
                    raise RuntimeError(stderr)
            assert not mon.error and mon.peak_footprint > 0
            row = dict(name=name, stage=cmd[1], wall_s=elapsed, peak_bytes=mon.peak_footprint, foreign=sorted(mon.foreign))
            info = bench.stage_details(cmd[1], stdout)
            if cmd[1] == "text":
                scan = re.search(r"scan (\d+) (\d+) (\d+) (\d+)", stderr)
                size, first, second, count = map(int, scan.groups())
                assert (size, first, second) == (13714457600, 350, 350 if arm == "B" else 0)
                assert count == (jobs[names[1]]["tokens"] if arm == "B" else 0)
                assert info["tokens"] == jobs[name]["tokens"] and info["graph_batch"] and info["prefetch_depth"] == 1
                row.update(weight_bytes=size, q4_mpsgraph_f32=first + second, prefetch_wait_s=info["prefetch_wait_seconds"])
            elif cmd[1] == "dit":
                path = info["execution"]
                assert path["q4_dispatches"] == gold["dit"]["q4_dispatches"]
                assert path["attention_numeric_path"] == "dit.attention.mpsgraph.v1"
                if block:
                    assert path["modulation_cache_status"] == "hit" and path["weight_read_bytes"] == 59514797120
                row.update(weight_bytes=path["weight_read_bytes"], q4=path["q4_dispatches"],
                           modulation=path["modulation_cache_status"], prefetch_wait_s=path["prefetch_wait_ns"] / 1e9)
            else:
                assert info["numeric_path"] == "vae.fp32.v1" and info["decode_batch"] == 25
            stages.append(row)

        # A encodes just in time. B and C finish both embeddings before the first DiT.
        if arm == "B":
            stage(names[0], text_command(*names))
        if arm == "C":
            for name in names:
                stage(name, text_command(name))
        for i, name in enumerate(names):
            if arm == "A":
                stage(name, text_command(name))
            stage(name, [binary, "dit", "--model", models / "transformer.onxpack", "--embedding",
                         work / f"{name}.embedding", "--noise", work / f"{name}.noise", "--pdd",
                         models / "pdd_fused_heads.safetensors", "--output", work / f"{name}.latent",
                         "--width", "1024", "--height", "1024", "--profile", "performance", "--weights",
                         "stream", "--cache-bytes", "0", "--prefetch-weights", "--modulation-cache", work / "cache"])
            stage(name, [binary, "vae", "--model", models / "vae/diffusion_pytorch_model.safetensors",
                         "--latent", work / f"{name}.latent", "--config", models / "vae/config.json",
                         "--output", work / f"{name}.png", "--profile", "performance", "--weights", "resident"])
            if not i:
                first = time.monotonic() - start
        total = time.monotonic() - start
        delta = psutil.swap_memory().used - swap
        digests = {}
        for name in names:
            digest = {ext: bench.sha256_file(work / f"{name}.{ext}") for ext in ("embedding", "latent", "png")}
            if arm == "A":
                controls.setdefault(name, digest)
            assert controls[name] == digest, (name, controls[name], digest)
            if name == "tea":
                assert digest["latent"] == gold["latent_sha256"] and digest["png"] == gold["png_sha256"]
            digests[name] = digest
        row = dict(arm=arm, block=block, order=names, first_s=first, pair_s=total, swap_delta=delta,
                   text_s=sum(s["wall_s"] for s in stages if s["stage"] == "text"),
                   peak_bytes=max(s["peak_bytes"] for s in stages), stages=stages, sha256=digests)
        print(block, arm, names, round(first, 3), round(total, 3), round(row["text_s"], 3), delta, flush=True)
        return row

    def contaminated(r):
        return r["swap_delta"] > 0 or any(s["foreign"] for s in r["stages"])

    for names, order in ((["tea", "moka"], "ABC"), (["long", "tea"], "AB")):
        for arm in order:
            r = sample(arm, 0, names)
            report["warmups"].append(r)
            save()
            if contaminated(r):
                raise RuntimeError("Contaminated warmup")
    for attempt in range(3):
        series = []
        for block, order in enumerate(("ABCCBA", "BCAACB", "CABBAC"), 1):
            names = ["moka", "tea"] if block == 2 else ["tea", "moka"]
            for arm in order:
                row = sample(arm, block, names)
                series.append(row)
                if contaminated(row):
                    break
            if contaminated(row):
                break
        if len(series) == 18 and not any(map(contaminated, series)):
            stats = {}
            for arm in "ABC":
                values = {}
                for key in ("first_s", "pair_s", "text_s", "peak_bytes"):
                    blocks = [median(r[key] for r in series if r["arm"] == arm and r["block"] == i) for i in (1, 2, 3)]
                    values[key] = dict(blocks=blocks, median=median(blocks), spread=max(blocks) / min(blocks) - 1)
                stats[arm] = values
            if all(x["pair_s"]["spread"] <= 0.05 for x in stats.values()):
                report.update(summary=stats, samples=series)
                save()
                return
        report["excluded"].append(series)
        save()
    raise RuntimeError("No stable series")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("artifacts/models/h3-w4"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with Python checks enabled")
    if args.output.exists():
        parser.error("Choose a new output file")
    if not args.native.is_file():
        parser.error("Pass the patched onyx-native executable")
    args.native = args.native.resolve()
    bench.proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
    bench.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(bench.RUsage)]
    bench.proc_pid_rusage.restype = ctypes.c_int
    with tempfile.TemporaryDirectory() as tmp:
        run(args, Path(tmp))
