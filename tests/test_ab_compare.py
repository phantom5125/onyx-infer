import subprocess

import psutil

from benchmarks.ab_compare import native_stage_pids


def test_gpu_contention_excludes_only_the_launcher_tree(tmp_path):
    executable = tmp_path / "onyx-dit-block-profile"
    executable.symlink_to("/bin/sleep")
    launcher = subprocess.Popen(["/bin/sh", "-c", f'"{executable}" 30 & child=$!; echo $child; wait'],
                                stdout=subprocess.PIPE, text=True)
    child_pid = int(launcher.stdout.readline())
    other = subprocess.Popen([str(executable), "30"])
    try:
        pids = native_stage_pids(root=launcher.pid)
        assert child_pid not in pids
        assert other.pid in pids
    finally:
        psutil.Process(child_pid).terminate()
        other.terminate()
        launcher.wait(timeout=5)
        other.wait(timeout=5)
