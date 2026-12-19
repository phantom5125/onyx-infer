"""Run the contract tests with progress independent of pytest's output capture."""

import atexit
import faulthandler
import os
import sys
from pathlib import Path


def main():
    directory = Path(sys.argv[1])
    # Keep the watchdog alive through interpreter shutdown, including atexit.
    stacks = (directory / "stacks").open("w")
    atexit.register(stacks.close)
    atexit.register(faulthandler.cancel_dump_traceback_later)
    faulthandler.dump_traceback_later(float(sys.argv[2]), repeat=True, file=stacks)

    # One fixed-size write per update so a concurrent snapshot never sees a truncated file.
    progress = (directory / "phase").open("wb")

    def mark(phase, node=None):
        # Parameter IDs can contain user data. Never copy them to the report.
        name = Path(node.nodeid.partition("[")[0]).name if node is not None else ""
        record = f"{phase} {name}".encode()[:240]
        os.pwrite(progress.fileno(), record.ljust(240), 0)

    mark("importing pytest")
    import pytest

    class Progress:
        def pytest_collectstart(self, collector):
            mark("collecting", collector)

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_setup(self, item):
            mark("setup", item)

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_call(self, item):
            mark("call", item)

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_teardown(self, item):
            mark("teardown", item)

        @pytest.hookimpl(tryfirst=True)
        def pytest_sessionfinish(self):
            mark("session finish")

    # Nested replay diagnostics share the outer deadline and process group.
    os.environ["ONYX_CONTRACT_WATCH"] = str(directory)
    os.environ["ONYX_CONTRACT_SAMPLE_SECONDS"] = sys.argv[2]
    mark("configuring pytest")
    code = pytest.main(sys.argv[3:], plugins=[Progress()])
    mark("interpreter exit")
    progress.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
