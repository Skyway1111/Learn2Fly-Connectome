"""Drive both host-fallback consumers without repeating a learning history."""
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

from learn2fly.core import parallel
from learn2fly.learning import baseline, benchmark, teacher
from learn2fly.mushroom_body import kenyon


class ReachedLaunch(Exception):
    pass


def checked(*args, **kwargs):
    assert parallel.RULE_ON_DEVICE is False
    assert benchmark.LAUNCH_MS == benchmark.LAUNCH[0][1] == 2.
    raise ReachedLaunch


with ExitStack() as stack:
    for module, name, value in (
        (parallel, "RULE_ON_DEVICE", True), (benchmark, "LAUNCH_MS", 7.),
        (teacher, "load_ns", lambda: {"host": True}),
        (teacher, "arms", lambda ns: [object()]), (teacher, "stream_arm", checked),
        (baseline, "stage", lambda *a, **kw: nullcontext((None, None, None))),
        (baseline.conditioning, "circuit", lambda *a, **kw: None),
        (benchmark, "codes", lambda *a: None), (kenyon, "glomeruli", lambda c: set()),
        (baseline, "load_light", lambda *a: {"host": True, "ns": {"inhibitory": {}}}),
    ):
        stack.enter_context(patch.object(module, name, value))
    for call in (
        lambda: teacher.stream_block(None, None, None, 1, None, set(), {}),
        lambda: baseline.stream(None, "offset-class", 1, ("pins",)),
    ):
        try:
            call()
        except ReachedLaunch:
            assert parallel.RULE_ON_DEVICE is True and benchmark.LAUNCH_MS == 7.
        else:
            raise AssertionError("fallback did not reach the stream")
print("Both fallback consumers use the 2 ms reference and restore caller settings.")
