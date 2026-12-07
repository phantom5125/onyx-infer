from types import SimpleNamespace

from benchmarks import ab_compare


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
