"""Waveform and propagation must reduce completed batches before retaining the next."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd

from learn2fly.core import lif
from learn2fly.validation import propagation
from learn2fly.vision import waveform

refs = []
c = SimpleNamespace(n=2, neurons=pd.DataFrame({"class": ["CX", "boundary"]}),
                    select=lambda types: np.array([0]))
p = lif.Params(.0565)


def wave_jobs(jobs):
    assert len(jobs) <= 2, "all waveform conditions retained together"
    assert all(ref() is None for ref in refs), "previous waveform records remain alive"
    got = [lif.Spikes(np.array([]), np.array([], np.int32), 2,
                     v=np.full((1, p.steps(j.duration_ms)), p.v_rest+j.seed)) for j in jobs]
    refs.extend(weakref.ref(s) for s in got)
    return got


with ExitStack() as stack:
    for obj, name, value in (
        (waveform, "SPEEDS", (40,)), (waveform, "CONDITIONS", {k: ["x"] for k in ("a", "b", "c")}),
        (waveform.encoders, "LOOM_TYPES", ("x",)), (waveform.encoders, "gf", lambda c: 0),
        (waveform.encoders, "stimuli", lambda *a: [lif.Stimulus(np.array([0]), 0, 0, 1)]),
        (waveform.encoders, "direct_drive_mv", lambda *a: np.zeros(1)),
        (waveform.parallel, "run_many", wave_jobs),
    ):
        stack.enter_context(patch.object(obj, name, value))
    traces = waveform.predict(c, p, seeds=2)
assert len(traces) == 3 and all(ref() is None for ref in refs)
for trace in traces.values():
    assert np.all(trace.sim[0] == 0) and np.isclose(trace.sim[1, trace.sim.shape[1]//2], 1)
print("Waveform retains reduced traces only; all six raw records released.")
refs.clear()


def propagation_jobs(jobs):
    assert all(ref() is None for ref in refs), "previous propagation records remain alive"
    got = [lif.Spikes(np.array([j.duration_ms-100, j.duration_ms-50]), np.zeros(2, np.int32), 2)
           for j in jobs]
    refs.extend(weakref.ref(s) for s in got)
    return got


with patch.object(propagation, "BATCH", 2), \
     patch.object(propagation, "TYPES", {"x": (["x"], "high")}), \
     patch.object(propagation.model_identity, "print_identity"), \
     patch.object(propagation.parallel, "run_many", propagation_jobs):
    got = propagation.predict(c, p, ["x"], (1,), list(range(6)))
assert got.seed.tolist() == list(range(6)) and got.net_hz.eq(4).all()
assert all(ref() is None for ref in refs)
print("Propagation retains scalar rows only; all six raw records released in seed order.")
