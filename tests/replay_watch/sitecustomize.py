"""Only on the replay fixture's private PYTHONPATH during contract validation."""

import atexit
import faulthandler
import os


def arm(directory, role):
    # Start before imports in both "python -m onyx.replay" and its Python generator.
    stream = open(os.path.join(directory, role), "xb", buffering=0)
    stream.write(b"started\n")

    @atexit.register
    def finish():
        faulthandler.cancel_dump_traceback_later()
        stream.write(b"atexit\n")
        stream.close()

    # The inner interpreters start later than the outer pytest sampler.
    interval = float(os.environ["ONYX_CONTRACT_SAMPLE_SECONDS"]) / 2
    faulthandler.dump_traceback_later(interval, repeat=True, file=stream)


directory = os.environ.pop("ONYX_REPLAY_WATCH", None)
if directory:
    os.environ["ONYX_GENERATOR_WATCH"] = directory
    arm(directory, "replay")
else:
    directory = os.environ.pop("ONYX_GENERATOR_WATCH", None)
    if directory and "ONYX_OUTPUT" in os.environ:
        arm(directory, "generator")
