from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome, gpu, lif

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
TEST_R = 0.075  # GOhm, a test cell's resistance under the rule at the declared anatomy
TEST_SYNAPSES = lif.R_X_N / TEST_R


@pytest.fixture(scope="module", autouse=True)
def release_idle_device_memory() -> Iterator[None]:
    """Independent test modules must not retain each other's unused CUDA allocations."""
    yield
    gc.collect()
    if gpu.torch.cuda.is_initialized():
        gpu.torch.cuda.empty_cache()


@pytest.fixture(scope="session")
def full() -> connectome.Connectome:
    return connectome.load()


@pytest.fixture(scope="session")
def sub5k(full: connectome.Connectome) -> connectome.Connectome:
    """Sugar GRNs plus the 5,000 neurons they and their strongest targets synapse onto most."""

    def received(src: np.ndarray) -> np.ndarray:
        total = np.zeros(full.n)
        for i in src:
            e = slice(full.ptr[i], full.ptr[i + 1])
            np.add.at(total, full.post[e], np.abs(full.weight[e]))
        return total

    sugar = full.select(SUGAR)
    first = received(sugar)
    second = received(np.argsort(-first)[:1500])
    score = first + second / second.max()
    score[sugar] = np.inf
    return full.subgraph(np.argsort(-score)[:5000])


def _fan_in(weights: list[float], nt: list[str] | None = None) -> connectome.Connectome:
    """Neurons 0..k-1 with one edge each onto neuron k; a negative weight makes its source GABA."""
    k = len(weights)
    nt = nt or ["gaba" if w < 0 else "acetylcholine" for w in weights] + ["acetylcholine"]
    neurons = pd.DataFrame({"bodyId": range(k + 1), "type": list("abcdef")[: k + 1], "nt": nt})
    ptr, post, weight = np.arange(k + 2).clip(max=k), np.full(k, k, np.int32), np.array(weights)
    # Every cell declares TEST_SYNAPSES of anatomy, so the rule puts it at 75 MOhm with no family
    # rule attached and a chain's numbers stay readable; the sources are forced anyway.
    anatomy = np.full(k + 1, TEST_SYNAPSES)
    return connectome.Connectome(ptr, post, weight.astype(np.float32), neurons, anatomy)


@pytest.fixture
def fan_in() -> Callable[[list[float]], connectome.Connectome]:
    return _fan_in
