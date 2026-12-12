import subprocess
from types import SimpleNamespace

import psutil

from benchmarks import ab_compare


def test_gpu_contention_excludes_only_the_launcher_tree(tmp_path):
    executable = tmp_path / "onyx-dit-block-profile"
    executable.symlink_to("/bin/sleep")
    launcher = subprocess.Popen(["/bin/sh", "-c", f'"{executable}" 30 & child=$!; echo $child; wait'],
                                stdout=subprocess.PIPE, text=True)
    child_pid = int(launcher.stdout.readline())
    other = subprocess.Popen([str(executable), "30"])
    try:
        pids = ab_compare.native_stage_pids(root=launcher.pid)
        assert child_pid not in pids
        assert other.pid in pids
    finally:
        psutil.Process(child_pid).terminate()
        other.terminate()
        launcher.wait(timeout=5)
        other.wait(timeout=5)


def test_native_stage_discovery_survives_a_macos_exit_race(monkeypatch):
    def exited_during_cmdline():
        raise SystemError("proc_cmdline failed")

    exiting = SimpleNamespace(pid=5, cmdline=exited_during_cmdline)
    owned = SimpleNamespace(pid=8, cmdline=lambda: ["/usr/local/onyx-native", "dit"],
                            parents=lambda: [SimpleNamespace(pid=7)])
    foreign = SimpleNamespace(pid=9, cmdline=lambda: ["/usr/local/onyx-native", "vae"],
                              parents=lambda: [])
    monkeypatch.setattr(ab_compare.psutil, "process_iter", lambda: iter([exiting, owned, foreign]))

    assert ab_compare.native_stage_pids(root=7) == [9]


def test_custom_stage_detection_requires_the_native_cli(monkeypatch):
    flags = ["--model", "pack", "--profile", "performance", "--output", "result", "--weights", "stream"]

    def worker(pid, stage, args, parent=1):
        return SimpleNamespace(pid=pid, cmdline=lambda: ["/tmp/custom-build", stage, *args],
                               parents=lambda: [SimpleNamespace(pid=parent)])

    processes = [
        worker(10, "dit", flags + ["--prefetch-weights"]),
        worker(11, "text", flags),
        worker(12, "vae", flags),
        worker(13, "dit", flags, parent=7),
        worker(14, "text", flags[:-2]),
        worker(15, "convert", flags),
        worker(16, "vae", flags),
    ]
    monkeypatch.setattr(ab_compare.psutil, "process_iter", lambda: iter(processes))
    assert ab_compare.native_stage_pids(root=7, exclude=(16,)) == [10, 11, 12]
