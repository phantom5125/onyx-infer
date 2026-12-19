import argparse
import datetime
import json
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = ROOT / "config/targets/m5-max-36gb.json"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def iso_timestamp(value):
    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an ISO 8601 timestamp") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("timestamp must include a timezone")
    return parsed.astimezone(datetime.timezone.utc).isoformat()


def seconds_between(started_at, finished_at):
    start = datetime.datetime.fromisoformat(started_at)
    finish = datetime.datetime.fromisoformat(finished_at)
    return (finish - start).total_seconds()


def source_revision():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    return revision, dirty


def case_file(value):
    if value == "metal-only":
        return None
    if value in ("teapot-1024", "teapot-4096"):
        return ROOT / f"benchmarks/requests/{value}.json"
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _stack_tail(path):
    # The worker may finish and remove a diagnostic file during a live snapshot.
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
            return stream.read(65536).decode(errors="replace").rsplit("Timeout (", 1)[-1]
    except FileNotFoundError:
        return ""


def _locations(dump, limit):
    matches = re.findall(r'File "([^"]+)", line (\d+) in ([\w.<>]+)', dump)
    return [f"  {Path(path).name}:{number} in {name}" for path, number, name in matches[:limit]]


def _pytest_snapshot(directory):
    phase = directory / "phase"
    progress = phase.read_text(errors="replace").strip() if phase.exists() else "waiting for Python startup"
    lines = ["[python-tests] " + progress]
    # One active replay per serial worker. A blocked monitor and its joining
    # main thread can both be relevant, so reserve frames for each.
    active = next(directory.glob("replay-*"), None)
    if active:
        for role in ("replay", "generator"):
            dump = _stack_tail(active / role)
            state = "atexit" if dump.endswith("atexit\n") else "started" if dump else "no startup marker"
            lines.append(f"[{role}] {state}")
            threads = re.split(r"(?m)^(?:Current thread|Thread) 0x", dump)
            for thread in threads[-2:]:
                frames = _locations(thread, 7)
                if frames:
                    lines.append("  thread")
                    lines.extend(frames)
        lines.append("[pytest]")
    lines.extend(_locations(_stack_tail(directory / "stacks"), 8 if active else 23))
    return "\n".join(lines)[:2000]


def _read_test_output(proc, selector, tail, deadline):
    while (remaining := deadline - time.monotonic()) > 0:
        if not selector.get_map():
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pass
            break
        if not selector.select(remaining):
            break
        data = os.read(proc.stdout.fileno(), 65536)
        if not data:
            selector.unregister(proc.stdout)
        tail = (tail + data)[-4000:]
    return tail


def run_contract_pytest(command, timeout):
    """Keep a bounded tail even when a test floods stdout or leaves an open pipe."""
    with tempfile.TemporaryDirectory() as tmp, selectors.DefaultSelector() as selector:
        directory = Path(tmp)
        args = [*command, tmp, str(timeout / 5)]
        with subprocess.Popen(args, cwd=ROOT, start_new_session=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as proc:
            try:
                selector.register(proc.stdout, selectors.EVENT_READ)
                start = time.monotonic()
                tail = b""
                for fraction in (0.25, 1):
                    tail = _read_test_output(proc, selector, tail, start + fraction * timeout)
                    if proc.returncode is not None:
                        return subprocess.CompletedProcess(command, proc.returncode, tail.decode(errors="replace"), "")
                    if fraction < 1:
                        print(_pytest_snapshot(directory), flush=True)
            finally:
                # Do not poll/reap the leader before EOF. A descendant may hold the pipe.
                if proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            message = f"pytest timed out after {timeout}s\n{_pytest_snapshot(directory)}"
            return subprocess.CompletedProcess(command, 124, "", message)


class Reporter:
    def __init__(self, suite, label, variant, target=DEFAULT_TARGET, candidate_ready_at=None):
        self.suite = suite
        self.label = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-.") or "validation"
        self.variant = variant
        self.target = target
        self.started_at = utc_now()
        self.started_ns = time.monotonic_ns()
        self.candidate_ready_at = candidate_ready_at or self.started_at
        self.checks = []
        self.details = {}
        self.status = "pass"
        self.reason = None

    def block(self, reason):
        self.status = "blocked"
        self.reason = reason
        self.details["blocked_reason"] = reason

    def run(self, name, command, timeout=7200, *, runner=None):
        started_at = utc_now()
        started = time.monotonic_ns()
        print(f"[{name}] {' '.join(map(str, command))}", flush=True)
        try:
            if runner is not None:
                result = runner(command, timeout)
            else:
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
            stdout = result.stdout
            log = stdout + result.stderr
            returncode = result.returncode
        except (OSError, subprocess.TimeoutExpired) as error:
            log = str(error)
            returncode = 127
        duration = time.monotonic_ns() - started
        self.checks.append({
            "name": name,
            "command": [str(part) for part in command],
            "status": "pass" if returncode == 0 else "fail",
            "returncode": returncode,
            "started_at": started_at,
            "finished_at": utc_now(),
            "duration_ns": duration,
            "log_tail": log[-4000:],
        })
        if returncode:
            print(log[-4000:], file=sys.stderr, flush=True)
            self.status = "fail"
            self.reason = f"{name} exited {returncode}"
            if returncode == 124 and log.startswith("pytest timed out after "):
                self.reason = " ".join(log.splitlines()[:2])
            raise RuntimeError(self.reason)
        return stdout

    def write(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        revision, dirty = source_revision()
        target = json.loads(self.target.read_text())
        finished_at = utc_now()
        first_result_at = self.checks[0]["finished_at"] if self.checks else None
        report = {
            "protocol": "onyx.ci.v1",
            "suite": self.suite,
            "label": self.label,
            "status": self.status,
            "reason": self.reason,
            "started_at": self.started_at,
            "finished_at": finished_at,
            "duration_ns": time.monotonic_ns() - self.started_ns,
            "timing": {
                "candidate_ready_at": self.candidate_ready_at,
                "first_result_at": first_result_at,
                "decision_at": finished_at,
                "candidate_ready_to_first_result_seconds": (
                    seconds_between(self.candidate_ready_at, first_result_at) if first_result_at else None
                ),
                "candidate_ready_to_decision_seconds": seconds_between(self.candidate_ready_at, finished_at),
            },
            "git": {"revision": revision, "dirty": dirty},
            "target": {
                "target_id": target["target_id"],
                "chip": target["chip"],
                "physical_memory_bytes": target["physical_memory_bytes"],
                "metal": target["metal"],
                "metal_compiler_version": target.get("metal_compiler_version"),
            },
            "checks": self.checks,
            "details": self.details,
        }
        json_path = directory / f"{self.label}.json"
        markdown_path = directory / f"{self.label}.md"
        json_path.write_text(json.dumps(report, indent=2) + "\n")
        markdown_path.write_text(self.markdown(report))
        print(f"Report: {json_path}")
        print(f"Summary: {markdown_path}")
        return json_path, markdown_path

    @staticmethod
    def markdown(report):
        lines = [
            f"# Onyx validation: `{report['label']}`",
            "",
            f"- Protocol: `{report['protocol']}`",
            f"- Suite: `{report['suite']}`",
            f"- Status: **{report['status'].upper()}**",
            f"- Git revision: `{report['git']['revision']}` (dirty={report['git']['dirty']})",
            f"- Target: {report['target']['chip']}, {report['target']['metal']}",
            f"- Duration: {report['duration_ns'] / 1e9:.3f} s",
        ]
        if report["reason"]:
            lines.append(f"- Reason: {report['reason']}")
        timing = report.get("timing")
        if timing:
            first_result = timing["candidate_ready_to_first_result_seconds"]
            lines += [
                "",
                "## Candidate turnaround",
                "",
                f"- Candidate ready: `{timing['candidate_ready_at']}`",
                f"- Decision: `{timing['decision_at']}`",
                f"- Ready to first result: **{first_result:.3f} s**" if first_result is not None else "- Ready to first result: **n/a**",
                f"- Ready to decision: **{timing['candidate_ready_to_decision_seconds']:.3f} s**",
            ]
        native = report["details"].get("native")
        if native:
            lines += [
                "",
                "## Native generation",
                "",
                f"- Plan: `{native.get('plan_id', '')}`",
                f"- Median seconds: **{native.get('seconds_median', 'n/a')}**",
                f"- Peak bytes: **{native.get('peak_bytes_max', 'n/a')}**",
                f"- Outputs identical: **{native.get('all_outputs_identical', 'n/a')}**",
            ]
        for key, title in (("replay", "1024 replay"), ("acceptance", "Acceptance replay")):
            native = report["details"].get(key)
            if native:
                lines += [
                    "",
                    f"## {title}",
                    "",
                    f"- Plan: `{native.get('plan_id', '')}`",
                    f"- Median seconds: **{native.get('seconds_median', 'n/a')}**",
                    f"- Peak bytes: **{native.get('peak_bytes_max', 'n/a')}**",
                    f"- Outputs identical: **{native.get('all_outputs_identical', 'n/a')}**",
                ]
        kernel = report["details"].get("kernel")
        if kernel:
            lines += [
                "",
                "## Kernel",
                "",
                f"- Operator: `{kernel.get('operator', '')}`",
                f"- Variant: `{kernel.get('variant', 'tile16')}`",
                f"- Shape: `{kernel.get('shape', {})}`",
                f"- Wall median: **{kernel.get('wall_median_ms', 'n/a')} ms**",
                f"- GPU median: **{kernel.get('gpu_median_ms', 'n/a')} ms**",
                f"- Numerical check: **{kernel.get('correct', False)}**",
            ]
        gates = report["details"].get("profile_gates")
        if gates:
            lines += ["", "## Profile gates", "", "| Matrix | Status | Comparative |", "| --- | --- | --- |"]
            for name, verdict in gates.items():
                lines.append(f"| {name} | {verdict['status']} | {verdict.get('comparative') or 'n/a'} |")
        lines += ["", "## Checks", "", "| Check | Status | Seconds | Exit |", "| --- | --- | ---: | ---: |"]
        for check in report["checks"]:
            lines.append(f"| {check['name']} | {check['status']} | {check['duration_ns'] / 1e9:.3f} | {check['returncode']} |")
        return "\n".join(lines) + "\n"


def build_commands(skip_build):
    configure = ["uvx", "--from", "cmake==4.4.5", "cmake", "-S", ".", "-B", ".build", "-DCMAKE_BUILD_TYPE=Release"]
    build = ["uvx", "--from", "cmake==4.4.5", "cmake", "--build", ".build", "-j", "8"]
    return [] if skip_build else [("cmake-configure", configure), ("cmake-build", build)]


def ensure_target(reporter, target, skip_build):
    executable = ROOT / ".build" / target
    if skip_build and executable.exists():
        return
    configure_command, build_command = build_commands(False)
    if not (ROOT / ".build/CMakeCache.txt").exists():
        reporter.run(*configure_command)
    name, command = build_command
    reporter.run(f"{name}-{target}", [*command, "--target", target])


def adaln_step(reporter, rows):
    output = reporter.run("screen-adaln", [
        str(ROOT / ".build/onyx-dit-gate-probe"), str(rows), "--verify-only",
    ])
    result = json.loads(output)
    if not result.get("bitwise_equal") or not result.get("cpu_bitwise_equal"):
        raise RuntimeError("AdaLN numerical check failed")
    reporter.details["adaln"] = result


def contract_steps(reporter, skip_build):
    reporter.run("uv-sync", ["uv", "sync", "--locked", "--extra", "reference"])
    reporter.run("schema-compile", ["uv", "run", "python", "tools/compile_schema.py"])
    reporter.run("schema-compatibility", ["uv", "run", "python", "tools/check_schema.py"])
    reporter.run("python-tests", ["uv", "run", "python", "tools/contract_pytest.py"],
                 timeout=300, runner=run_contract_pytest)
    reporter.run("python-compileall", ["uv", "run", "python", "-m", "compileall", "-q", "src", "tools", "benchmarks"])
    reporter.run("git-diff-check", ["git", "diff", "--check"])
    for name, command in build_commands(skip_build):
        reporter.run(name, command)
    reporter.run("metal-ctest", ["uvx", "--from", "cmake==4.4.5", "ctest", "--test-dir", ".build", "--output-on-failure"])


def kernel_step(reporter, variant, shape):
    if not (ROOT / ".build/onyx-metal-bench").exists():
        for name, command in build_commands(False):
            reporter.run(name, command)
    output = ROOT / "artifacts/ci/kernel-result.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ROOT / ".build/onyx-metal-bench"),
        "--m", str(shape["m"]), "--n", str(shape["n"]), "--k", str(shape["k"]),
        "--group", str(shape["group"]), "--iterations", str(shape["iterations"]),
        "--variant", variant, "--output", str(output),
    ]
    reporter.run(f"kernel-{variant}", command)
    result = json.loads(output.read_text())
    if not result.get("correct"):
        raise RuntimeError("Kernel numerical check failed")
    reporter.details["kernel"] = result


def require_h3_package():
    required = [
        "manifest.pb", "transformer.onxpack", "text_encoder.onxpack",
        "pdd_fused_heads.safetensors", "pdd_config.json",
        "vae/diffusion_pytorch_model.safetensors", "vae/config.json",
        "tokenizer/tokenizer.json",
    ]
    missing = [name for name in required if not (ROOT / "artifacts/models/h3-w4" / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing H3 package files: " + ", ".join(missing))


def native_steps(reporter, label, runs, case, compare, detail_key="native", check_name="native-generation"):
    require_h3_package()
    reporter.run(check_name, [
        "uv", "run", "python", "benchmarks/run_native.py",
        "--label", label, "--runs", str(runs), "--case", str(case), "--plan-id", label,
        "--target", str(reporter.target.resolve()),
    ], timeout=7200 * max(1, runs))
    summary_path = ROOT / "artifacts/benchmarks/onyx-native-h3" / f"{label}.json"
    reporter.details[detail_key] = json.loads(summary_path.read_text())
    if not reporter.details[detail_key].get("all_outputs_identical", False):
        raise RuntimeError("Native outputs are not deterministic across runs")
    if compare:
        reporter.run("community-comparison", ["uv", "run", "python", "benchmarks/compare_generation.py"])
    return reporter.details[detail_key]


def candidate_steps(reporter, args, case, acceptance_case):
    if case is None:
        raise ValueError("Candidate validation requires a benchmark case")
    for path, side, option in ((case, 1024, "--case"), (acceptance_case, 4096, "--acceptance-case")):
        if path is None:
            continue
        size = json.loads(path.read_text())["request"]["size"]
        if (size["width"], size["height"]) != (side, side):
            raise ValueError(f"Candidate {option} requires a {side}x{side} request")
    target = "onyx-dit-gate-probe" if args.screen == "adaln" else "onyx-metal-bench"
    reporter.details["candidate"] = {
        "screen": args.screen,
        "replay_case": str(case),
        "acceptance_case": str(acceptance_case) if acceptance_case else None,
    }
    ensure_target(reporter, target, args.skip_build)
    if args.screen == "adaln":
        adaln_step(reporter, args.adaln_rows)
    else:
        kernel_step(reporter, args.variant, vars(args))
    ensure_target(reporter, "onyx-native", args.skip_build)
    native_steps(
        reporter, f"{reporter.label}-1024", args.runs, case, False,
        detail_key="replay", check_name="native-replay-1024",
    )
    if args.expect_replay_sha256:
        runs = reporter.details["replay"]["runs"]
        if not runs or any(run["output_sha256"] != args.expect_replay_sha256 for run in runs):
            raise RuntimeError("1024 replay PNG differs from the expected SHA-256")
    if acceptance_case is not None:
        native_steps(
            reporter, f"{reporter.label}-acceptance", args.runs, acceptance_case, False,
            detail_key="acceptance", check_name="native-acceptance",
        )


def profiles_step(reporter):
    """Validate the profile registry and check committed measurements without Metal or model weights.
    """
    checker = ROOT / "tools/check_profile_gates.py"
    reporter.run("profile-registry", [sys.executable, str(checker), "--check-registry"])
    matrices = sorted((ROOT / "benchmarks/results").glob("profile-*-matrix*.json"))
    if not matrices:
        raise FileNotFoundError("No committed profile matrix under benchmarks/results (profile-*-matrix*.json)")
    verdicts = {}
    for path in matrices:
        matrix = json.loads(path.read_text())
        if (path.name == "profile-stage-matrix-v1.json" and
                matrix.get("registry_sha256") == "d78e589b50a5877bab4bff969bc03fab9277125d005dbe838370830bf4441d79"):
            print(f"[profile-gates] Historical matrix: {path.name} (registry SHA differs)", flush=True)
            verdicts[path.name] = {"status": "historical", "comparative": None}
            continue
        command = [sys.executable, str(checker), str(path)]
        report = json.loads(reporter.run(f"profile-gates:{path.name}", command))
        verdicts[path.name] = {
            "status": report["status"],
            "comparative": report["results"][0].get("comparative", {}).get("verdict"),
        }
    reporter.details["profile_gates"] = verdicts


def main(argv=None):
    parser = argparse.ArgumentParser(prog="onyx-native-validate")
    parser.add_argument("--suite", choices=("contract", "metal", "kernel", "h3", "h3-e2e", "candidate", "profiles", "all"), default="all")
    parser.add_argument("--label", default="local-validation")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--case", default="teapot-1024")
    parser.add_argument("--acceptance-case", help="Optional end-to-end case, such as teapot-4096, run only after replay passes")
    parser.add_argument("--expect-replay-sha256", help="Require the candidate 1024 PNG to match this SHA-256")
    parser.add_argument("--screen", choices=("kernel", "adaln"), default="kernel")
    parser.add_argument("--adaln-rows", type=int, default=1093)
    parser.add_argument("--candidate-ready-at", type=iso_timestamp, help="Timezone-aware ISO 8601 candidate-ready timestamp")
    parser.add_argument("--variant", choices=("tile16", "tile32"), default="tile16")
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--n", type=int, default=21504)
    parser.add_argument("--k", type=int, default=5376)
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help="Device capabilities JSON used in validation reports")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/ci")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.suite != "candidate" and (args.acceptance_case or args.expect_replay_sha256):
        parser.error("--acceptance-case and --expect-replay-sha256 require --suite candidate")
    if args.acceptance_case == "metal-only":
        parser.error("--acceptance-case requires a 4096x4096 request")
    if args.expect_replay_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", args.expect_replay_sha256):
        parser.error("--expect-replay-sha256 requires 64 lowercase hexadecimal digits")
    if args.candidate_ready_at and seconds_between(args.candidate_ready_at, utc_now()) < 0:
        parser.error("--candidate-ready-at cannot be in the future")
    if args.adaln_rows < 1:
        parser.error("--adaln-rows must be positive")
    reporter = Reporter(
        args.suite, args.label, args.variant, args.target.resolve(),
        candidate_ready_at=args.candidate_ready_at,
    )
    case = case_file(args.case)
    acceptance_case = case_file(args.acceptance_case) if args.acceptance_case else None
    try:
        if args.suite in ("h3", "h3-e2e") and case is None:
            raise ValueError("H3 validation requires a benchmark case")
        if args.suite in ("contract", "all"):
            contract_steps(reporter, args.skip_build)
        if args.suite in ("metal", "all"):
            for name, command in build_commands(args.skip_build):
                reporter.run(name, command)
            reporter.run("metal-ctest", ["uvx", "--from", "cmake==4.4.5", "ctest", "--test-dir", ".build", "--output-on-failure"])
            kernel_step(reporter, args.variant, vars(args))
        if args.suite == "kernel":
            kernel_step(reporter, args.variant, vars(args))
        if args.suite in ("h3", "h3-e2e", "all"):
            native_steps(reporter, args.label, args.runs, case, args.suite == "h3-e2e")
        if args.suite == "candidate":
            candidate_steps(reporter, args, case, acceptance_case)
        if args.suite == "profiles":
            profiles_step(reporter)
    except FileNotFoundError as error:
        reporter.block(str(error))
    except Exception as error:
        if reporter.status != "fail":
            reporter.status = "fail"
            reporter.reason = str(error)
        reporter.details["exception"] = traceback.format_exc(limit=4)
    json_path, _ = reporter.write(args.output_dir)
    return 0 if reporter.status == "pass" else 2 if reporter.status == "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
