"""Traced MaleCNS v1.0 graph as a signed CSR over graph.parquet and neurons.parquet."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/malecns-v1.0/"
# Shiu convention. Everything else (dopamine, octopamine, serotonin, unclear, missing) is +1.
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}
# rewired() rank-block size: the largest power of ten whose strength-weighted 99th-percentile
# change in per-neuron excitatory and inhibitory in-strength (`null_report`) is under 5% on the
# full graph. 100 gives 0.6% and 1.6%, 1,000 gives 3.0% and 10.2%. research/shiu-on-malecns.md
BLOCK = 100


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

    def rewired(self, seed: int, within: np.ndarray | pd.Series | None = None) -> Connectome:
        """Strength-preserving null: `post` shuffled within rank blocks of BLOCK edges.

        Edges are sorted by (pre label, post label, sign, weight, random key) and `post` is
        permuted within consecutive blocks that never cross a label pair or a sign. `ptr` and
        `weight` are shared, so out-degree, out-weights and in-degree are exact and each
        neuron's excitatory and inhibitory in-strength move by at most a block's weight spread.
        `within` is one label per neuron; each edge keeps its (pre label, post label) pair. A
        stratum smaller than BLOCK is one block, so the strength bound holds for the mixed null
        and a stratified null reports its own deviation through `null_report`.
        """
        rng = np.random.default_rng(seed)
        m = self.post.size
        w = self.weight.astype(np.int64)
        # Unlabelled neurons (factorize gives -1) form one stratum of their own.
        label = np.zeros(self.n, np.int64) if within is None else pd.factorize(within)[0] + 1
        group = (label[self.pre] * (label.max() + 1) + label[self.post]) * 2 + (w > 0)
        # Dense rank of (group, weight), the sort key. np.unique(return_inverse=True) takes 12 s.
        rank = pd.factorize(group * (w.max() - w.min() + 1) + (w - w.min()), sort=True)[0]
        order = _argsort_random_ties(rank, rng)
        g = group[order]
        boundary = np.ones(m, bool)
        boundary[1:] = g[1:] != g[:-1]
        at = np.arange(m)
        boundary |= (at - np.maximum.accumulate(np.where(boundary, at, 0))) % BLOCK == 0
        shuffle = _argsort_random_ties(np.cumsum(boundary), rng)
        post = self.post.copy()
        post[order] = self.post[order[shuffle]]
        return replace(self, post=post)

    def in_strength(self) -> tuple[np.ndarray, np.ndarray]:
        """Excitatory and inhibitory input synapses per neuron (float64 [n] each, absolute)."""
        exc = np.bincount(self.post, np.maximum(self.weight, 0), self.n)
        inh = np.bincount(self.post, np.maximum(-self.weight, 0), self.n)
        return exc, inh

    def edges(self) -> np.ndarray:
        """Sorted int64 key `pre * n + post` per edge."""
        return np.sort(self.pre.astype(np.int64) * self.n + self.post)

    def edge_overlap(self, other: Connectome) -> float:
        """Fraction of `other`'s edges whose (pre, post) pair is an edge of this graph."""
        mine, theirs = self.edges(), other.edges()
        at = np.minimum(np.searchsorted(mine, theirs), mine.size - 1)
        return float((mine[at] == theirs).mean())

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


def _argsort_random_ties(key: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """argsort by `key`, ties in uniformly random order."""
    if key.max() >= 1 << 25:
        msg = "key must leave 38 bits for the tie-break"
        raise ValueError(msg)
    return np.argsort(key.astype(np.int64) << 38 | rng.integers(1 << 38, size=key.size))


def _weighted_p99(dev: np.ndarray, weight: np.ndarray) -> float:
    """Deviation below which 99% of `weight` lies, so 99% of synapses land on neurons under it."""
    order = np.argsort(dev)
    cum = np.cumsum(weight[order])
    return float(dev[order][np.searchsorted(cum, 0.99 * cum[-1])])


def null_report(c: Connectome, null: Connectome) -> dict[str, float]:
    """What `null` changed: edge overlap with `c`, in-strength change, duplicates, self-loops.

    `exc_dev_p99` and `inh_dev_p99` are per-neuron relative changes in excitatory and
    inhibitory in-strength, weighted by the neuron's real in-strength of that sign, at the 99th
    percentile. An unweighted percentile is dominated by the 88% of neurons whose blocks swap a
    weight-1 edge for another and cannot move.
    """
    devs = {}
    for name, r, n in zip(("exc", "inh"), c.in_strength(), null.in_strength(), strict=True):
        has = r > 0
        devs[f"{name}_dev_p99"] = _weighted_p99(np.abs(n[has] - r[has]) / r[has], r[has])
    return {
        "overlap": c.edge_overlap(null),
        **devs,
        "duplicates": int((np.diff(null.edges()) == 0).sum()),
        "self_loops": int((null.pre == null.post).sum()),
    }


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
