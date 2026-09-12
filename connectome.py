"""Traced MaleCNS v1.0 graph as a signed CSR over graph.parquet and neurons.parquet."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/malecns-v1.0/"
# Shiu convention. Everything else (dopamine, octopamine, serotonin, unclear, missing) is +1.
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}


@dataclass(frozen=True)
class Connectome:
    ptr: np.ndarray  # int64 [n+1], out-edge offsets by presynaptic index
    post: np.ndarray  # int32 [m], postsynaptic index per edge
    weight: np.ndarray  # float32 [m], synapse count signed by the presynaptic transmitter
    neurons: pd.DataFrame  # one row per index: bodyId, type, instance, ..., consensus_nt

    @property
    def n(self) -> int:
        return len(self.neurons)

    @property
    def pre(self) -> np.ndarray:
        """Presynaptic index per edge (int32 [m])."""
        return np.repeat(np.arange(self.n, dtype=np.int32), np.diff(self.ptr))

    def select(self, types: list[str]) -> np.ndarray:
        return np.flatnonzero(self.neurons.type.isin(types)).astype(np.int32)

    def synapses(self, src: np.ndarray, dst: np.ndarray) -> int:
        """Total synapse count from neurons `src` onto neurons `dst`."""
        in_dst = np.zeros(self.n, bool)
        in_dst[dst] = True
        total = 0
        for i in src:
            e = slice(self.ptr[i], self.ptr[i + 1])
            total += int(np.abs(self.weight[e][in_dst[self.post[e]]]).sum())
        return total

    def rewired(self, seed: int) -> Connectome:
        """Degree-preserving null: `post` permuted, every weight stays with its edge."""
        perm = np.random.default_rng(seed).permutation(self.post.size)
        return replace(self, post=self.post[perm])

    def subgraph(self, idx: np.ndarray) -> Connectome:
        """Induced subgraph on `idx`, reindexed in ascending order of `idx`."""
        idx = np.unique(idx)
        new = np.full(self.n, -1, np.int64)
        new[idx] = np.arange(idx.size)
        pre = self.pre
        keep = (new[pre] >= 0) & (new[self.post] >= 0)
        pre_new = new[pre[keep]]
        ptr = np.concatenate(([0], np.cumsum(np.bincount(pre_new, minlength=idx.size))))
        return Connectome(
            ptr,
            new[self.post[keep]].astype(np.int32),
            self.weight[keep],
            self.neurons.iloc[idx].reset_index(drop=True),
        )


def load(min_weight: int = 1) -> Connectome:
    neurons = pd.read_parquet(D + "neurons.parquet")
    g = pd.read_parquet(D + "graph.parquet")
    if min_weight > 1:
        g = g[g.weight >= min_weight]
    index = pd.Index(neurons.bodyId)
    pre = index.get_indexer(g.pre)
    post = index.get_indexer(g.post).astype(np.int32)
    order = np.lexsort((post, pre))
    pre, post = pre[order], post[order]
    sign = neurons.consensus_nt.map(SIGN).fillna(1).to_numpy(np.float32)
    weight = g.weight.to_numpy(np.float32)[order] * sign[pre]
    ptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=len(neurons)))))
    return Connectome(ptr, post, weight, neurons)
