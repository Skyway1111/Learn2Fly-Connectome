"""Each null's cached arrays must be releasable before evaluating the next graph."""
from contextlib import ExitStack
from unittest.mock import patch
import weakref

import numpy as np

from learn2fly.core import lif
from learn2fly.validation import reflexes

refs, seen, released = [], [], []


class Graph:
    def rewired(self, seed, within=None):
        child = Graph()
        child.seed = seed
        refs.append(weakref.ref(child))
        return child

    def in_strength(self):
        return np.ones(1), np.zeros(1)


def measured(graph, p, seed):
    assert graph.seed == seed
    assert len(refs) == seed + 1, "future null graphs were allocated before they were needed"
    assert all(ref() is None for ref in refs[:seed]), "a measured null remains alive"
    seen.append(seed)
    return {}


with ExitStack() as stack:
    for obj, name, value in (
        (reflexes, "PATHS", ()), (reflexes, "measure", measured),
        (reflexes, "checks", lambda m: []), (reflexes, "print_table", lambda *a: None),
        (reflexes, "print_measured", lambda *a: None),
        (reflexes.model_identity, "print_identity", lambda *a: None),
        (reflexes.parallel, "release_gpu_cache", lambda: released.append(True)),
        (reflexes.connectome, "null_report", lambda *a: dict.fromkeys(
            ("overlap", "exc_dev_p99", "inh_dev_p99", "duplicates", "self_loops"), 0)),
    ):
        stack.enter_context(patch.object(obj, name, value))
    reflexes.print_null("test", None, Graph(), lif.Params(.0565), 6)
assert seen == list(range(6)) and len(released) >= 6 and all(ref() is None for ref in refs)
print("All six nulls measured in seed order and released before the next measurement.")
