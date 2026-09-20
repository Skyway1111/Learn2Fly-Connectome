"""The real held-out planner must create and release silenced graphs individually."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd

from learn2fly.core import lif
from learn2fly.validation import heldout

refs = []


class Graph:
    quiet = False

    def select(self, types):
        return np.array([0])

    def silenced(self, cells):
        assert all(ref() is None for ref in refs), "silenced graphs overlap in lifetime"
        graph = Graph()
        graph.quiet = True
        refs.append(weakref.ref(graph))
        return graph


def measured(jobs):
    return [SimpleNamespace(censored=False, rate=lambda *a, value=.5 if j.c.quiet else 1.: value)
            for j in jobs]


truth = pd.DataFrame([{"assay": "required", "condition": f"r{k}", "types": ["x"],
                       "readout": ["MN9"], "expected": True} for k in range(3)])
with ExitStack() as stack:
    stack.enter_context(patch.object(heldout, "load", lambda: truth))
    stack.enter_context(patch.object(heldout.parallel, "run_many", measured))
    stack.enter_context(patch.object(heldout.parallel, "release_gpu_cache", lambda: None))
    got = heldout.score(Graph(), lif.Params(.0565), 7)
assert got.value.eq(.5).all() and got.predicted.all()
assert len(refs) == 3 and all(ref() is None for ref in refs)
print("Three silenced graphs scored separately; all ratios preserved and graphs released.")
