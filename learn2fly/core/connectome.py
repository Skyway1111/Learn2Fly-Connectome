"""Traced MaleCNS v1.0 graph as a signed CSR over graph.parquet and neurons.parquet."""

from __future__ import annotations

import functools
import hashlib
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from learn2fly import DATA

D = f"{DATA}/malecns-v1.0/"
_keys: dict[int, str] = {}  # graph identity -> its wiring key, hashed once
_pre: dict[int, np.ndarray] = {}  # ptr identity -> each edge's sender
_by_type: dict[int, dict] = {}  # neurons identity -> type -> its sorted rows
# Shiu convention over `neurons.nt` (consensus_nt, else FlyWire's per-type call; build_graph.py).
# Everything else (dopamine, octopamine, serotonin, the 2,221 still without a call) is +1.
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}
# Spikes from these neurons are scaled by `lif.Params.modulatory`; the rest are synapses.
MODULATORY = {"dopamine", "octopamine", "serotonin"}
VALID_NT = frozenset(SIGN) | MODULATORY
# rewired() rank-block size: largest power of ten whose weighted p99 in-strength change per sign
# (`null_report`) is under 5% on the full graph: 100 gives 0.6% and 1.6%, 1,000 gives 3% and 10%.
BLOCK = 100


@dataclass(frozen=True)
class Connectome:
    ptr: np.ndarray  # int64 [n+1], out-edge offsets by presynaptic index
    post: np.ndarray  # int32 [m], postsynaptic index per edge
    weight: np.ndarray  # float32 [m], synapse count signed by the presynaptic transmitter
    neurons: pd.DataFrame  # one row per index: bodyId, type, instance, ..., consensus_nt, nt
    # Derived once per graph, read by both kernels. `in_synapses` is anatomy from the full
    # graph: `silenced` and `subgraph` keep their parent's, `rewired` computes its own.
    in_synapses: np.ndarray = field(default=None, repr=False)  # float64 [n], sum |weight| onto j
    modulatory: np.ndarray = field(default=None, repr=False)  # bool [n], nt in MODULATORY
    # Intrinsic properties belong to the reference cell; interventions keep these row indices.
    reference: Connectome | None = field(default=None, repr=False, compare=False)
    reference_rows: np.ndarray | None = field(default=None, repr=False, compare=False)
    # float32 [m] or None: a fast edge's release factor, fixed where >= 0, the sender's second
    # resource (x2) at -2, its own (x) at -1. A declared intervention; GPU only.
    edge_x: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.in_synapses is None:
            syn = np.bincount(self.post, np.abs(self.weight), self.n)
            object.__setattr__(self, "in_synapses", syn)
        if self.modulatory is None:
            mask = self.neurons.nt.isin(MODULATORY).to_numpy(copy=True)
            object.__setattr__(self, "modulatory", mask)
        if self.reference is None:
            object.__setattr__(self, "reference", self)
            object.__setattr__(self, "reference_rows", np.arange(self.n, dtype=np.int32))

    @property
    def n(self) -> int:
        return len(self.neurons)

    @property
    def key(self) -> str:
        """Sixteen hex digits naming this wiring: the hash of ptr, post and weight."""
        if id(self) not in _keys:
            h = hashlib.blake2b(digest_size=8)
            for a in (self.ptr, self.post, self.weight) + (() if self.edge_x is None else (self.edge_x,)):
                h.update(np.ascontiguousarray(a).tobytes())
            _keys[id(self)] = h.hexdigest()
            weakref.finalize(self, _keys.pop, id(self), None)
        return _keys[id(self)]

    @property
    def pre(self) -> np.ndarray:
        """Presynaptic index per edge (int32 [m]), built once per CSR."""
        if id(self.ptr) not in _pre:
            _pre[id(self.ptr)] = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(self.ptr))
            _pre[id(self.ptr)].setflags(write=False)
            weakref.finalize(self.ptr, _pre.pop, id(self.ptr), None)
        return _pre[id(self.ptr)]

    def select(self, types: list[str]) -> np.ndarray:
        """The cells of `types`, sorted (int32)."""
        key = id(self.neurons)
        if key not in _by_type:
            t = self.neurons.type.to_numpy(object)
            known = np.flatnonzero(pd.notna(t))
            order = known[np.argsort(t[known].astype(str), kind="stable")]
            names, first = np.unique(t[order].astype(str), return_index=True)
            _by_type[key] = dict(zip(names, np.split(order.astype(np.int32), first[1:]), strict=True))
            weakref.finalize(self.neurons, _by_type.pop, key, None)
        hits = [_by_type[key][t] for t in set(types) if t in _by_type[key]]
        return np.sort(np.concatenate(hits)) if hits else np.zeros(0, np.int32)

    def out_edges(self, rows: np.ndarray) -> np.ndarray:
        """The edges leaving `rows`, concatenated in row order (int64)."""
        start, count = self.ptr[rows], np.diff(self.ptr)[rows]
        return np.repeat(start - np.cumsum(count) + count, count) + np.arange(count.sum())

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
        """Strength-preserving null: `post` shuffled within rank blocks of BLOCK edges."""
        # Sorted by (pre label, post label, sign, weight, random key); blocks never cross a label
        # pair or a sign, so degrees and per-sign in-edge counts are exact.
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
        return replace(self, post=post, in_synapses=None)

    def silenced(self, idx: np.ndarray) -> Connectome:
        """The graph with the out-weights of `idx` zeroed; `ptr` and `post` shared."""
        quiet = np.zeros(self.n, bool)
        quiet[idx] = True
        return replace(self, weight=self.weight * ~quiet[self.pre])

    def scaled(self, src: np.ndarray, dst: np.ndarray, factor: float) -> Connectome:
        """The graph with the edges from `src` onto `dst` scaled by `factor` and every other
        edge kept: one pathway's strength as a declared intervention, `cut` at 0."""
        from_src, onto_dst = np.zeros(self.n, bool), np.zeros(self.n, bool)
        from_src[src], onto_dst[dst] = True, True
        own = from_src[self.pre] & onto_dst[self.post]
        return replace(self, weight=np.where(own, self.weight * factor, self.weight)
                       .astype(np.float32))

    def cut(self, src: np.ndarray, dst: np.ndarray) -> Connectome:
        """The graph with the edges from `src` onto `dst` zeroed: one pathway's release blocked,
        where `silenced` blocks a cell's every output."""
        return self.scaled(src, dst, 0.0)

    def blocked(self, fractions: dict[str, float]) -> Connectome:
        """A receptor blocker: each transmitter's out-weights scaled to its fraction kept."""
        factor = np.ones(self.n, np.float32)
        for nt, kept in fractions.items():
            factor[(self.neurons.nt == nt).to_numpy()] = kept
        return replace(self, weight=self.weight * factor[self.pre])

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
        """Induced subgraph on `idx`, reindexed in ascending order of `idx`; anatomy kept."""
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
            self.in_synapses[idx],
            self.modulatory[idx],
            self.reference,
            self.reference_rows[idx],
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
    """What `null` changed: edge overlap with `c`, in-strength change, duplicates, self-loops."""
    # Deviations weighted by real in-strength: an unweighted percentile is dominated by the 88%
    # of neurons whose blocks swap a weight-1 edge for another and cannot move.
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
    """The traced graph; its CSR is cached beside the parquets, rebuilt when either is newer."""
    neurons = pd.read_parquet(D + "neurons.parquet")
    src = [Path(D + f) for f in ("neurons.parquet", "graph.parquet")]
    cache = Path(D + f"csr-{min_weight}.npz")
    if cache.exists() and cache.stat().st_mtime > max(f.stat().st_mtime for f in src):
        with np.load(cache) as z:
            return Connectome(z["ptr"], z["post"], z["weight"], neurons)
    c = _build(neurons, min_weight)
    np.savez(cache, ptr=c.ptr, post=c.post, weight=c.weight)
    return c


def _build(neurons: pd.DataFrame, min_weight: int) -> Connectome:
    g = pd.read_parquet(D + "graph.parquet")
    if min_weight > 1:
        g = g[g.weight >= min_weight]
    index = pd.Index(neurons.bodyId)
    pre = index.get_indexer(g.pre)
    post = index.get_indexer(g.post).astype(np.int32)
    order = np.lexsort((post, pre))
    pre, post = pre[order], post[order]
    sign = neurons.nt.map(SIGN).fillna(1).to_numpy(np.float32)
    weight = g.weight.to_numpy(np.float32)[order] * sign[pre]
    ptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=len(neurons)))))
    return Connectome(ptr, post, weight, neurons)


@functools.cache
def _malecns_annotations(data_dir: str) -> pd.DataFrame | None:
    """Cached hemilineage and sexual-dimorphism columns from MaleCNS body annotations."""
    path = Path(data_dir) / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
    if not path.exists():
        return None
    cols = ["bodyId", "itoleeHl", "trumanHl", "dimorphism", "fruDsx"]
    return pd.read_feather(path, columns=cols).drop_duplicates("bodyId").set_index("bodyId")


@functools.cache
def _malecns_nt_predictions(data_dir: str) -> pd.DataFrame | None:
    """Cached synapse-level transmitter predictions from MaleCNS neurotransmitter table."""
    path = Path(data_dir) / "body-neurotransmitters-male-cns-v1.0.feather"
    if not path.exists():
        return None
    cols = ["body", "predicted_nt", "celltype_predicted_nt"]
    df = pd.read_feather(path, columns=cols)
    keep = df.predicted_nt.isin(VALID_NT) | df.celltype_predicted_nt.isin(VALID_NT)
    return df.loc[keep].drop_duplicates("body").set_index("body")


def malecns_metadata(neurons: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    """Return `cols` aligned to `neurons`, reading existing columns first then MaleCNS feathers."""
    out = pd.DataFrame(index=neurons.index)
    need_ann, need_nt = [], []
    for col in cols:
        if col in neurons.columns:
            out[col] = neurons[col]
        elif col in ("itoleeHl", "trumanHl", "dimorphism", "fruDsx"):
            need_ann.append(col)
        elif col in ("predicted_nt", "celltype_predicted_nt"):
            need_nt.append(col)
        else:
            out[col] = pd.NA
    if need_ann and "bodyId" in neurons.columns:
        ann = _malecns_annotations(D)
        if ann is not None:
            aligned = ann[need_ann].reindex(neurons.bodyId.to_numpy()).set_axis(neurons.index)
            for col in need_ann:
                out[col] = aligned[col]
        else:
            for col in need_ann:
                out[col] = pd.NA
    if need_nt and "bodyId" in neurons.columns:
        ntf = _malecns_nt_predictions(D)
        if ntf is not None:
            aligned = ntf[need_nt].reindex(neurons.bodyId.to_numpy()).set_axis(neurons.index)
            for col in need_nt:
                out[col] = aligned[col]
        else:
            for col in need_nt:
                out[col] = pd.NA
    return out


def _majority(frame: pd.DataFrame, cols: str | list[str]) -> pd.Series:
    """Most frequent `nt` per non-null key in `cols`, deterministic tie-break by sorted name."""
    key_cols = [cols] if isinstance(cols, str) else list(cols)
    sub = frame.dropna(subset=key_cols)
    if sub.empty:
        return pd.Series(dtype="object")
    counts = sub.groupby([*key_cols, "nt"], sort=True).size().reset_index(name="n")
    counts = counts.sort_values([*key_cols, "n", "nt"], ascending=[*([True] * len(key_cols)), False, True])
    top = counts.drop_duplicates(subset=key_cols, keep="first")
    if len(key_cols) == 1:
        return top.set_index(key_cols[0])["nt"]
    return top.set_index(key_cols)["nt"]


def infer_nt(neurons: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    """Infer missing neurotransmitter calls on `neurons` by biological hierarchy:
    (0) valid `consensus_nt` if `nt` missing, (a) exact `type` / `flywireType` sibling majority,
    (b) hemilineage (`hemilineage`, `itoleeHl`, `trumanHl`) + `class` majority (Lacin 2019),
    (c) MaleCNS synapse-classifier `predicted_nt` / `celltype_predicted_nt`, and
    (d) `(class, superclass)` / `class` / `superclass` majority fallback.
    Returns `(new_nt_series, inferred_counts_by_nt)`."""
    nt = neurons["nt"].copy()
    called = nt.isin(VALID_NT)
    if called.all():
        return nt, {}
    extra = malecns_metadata(
        neurons, ("itoleeHl", "trumanHl", "predicted_nt", "celltype_predicted_nt"),
    )
    work = pd.concat([neurons, extra.drop(columns=[c for c in extra if c in neurons])], axis=1)
    known = work.loc[called]
    unc = work.loc[~called]
    inferred = pd.Series(pd.NA, index=unc.index, dtype="object")

    def apply(cand: pd.Series) -> None:
        nonlocal inferred
        s = pd.Series(cand, index=unc.index)
        s = s.where(s.isin(VALID_NT))
        hit = inferred.isna() & s.notna()
        if hit.any():
            inferred = inferred.where(~hit, s)

    if "consensus_nt" in unc.columns:
        apply(unc["consensus_nt"])
    for col in ("type", "flywireType"):
        if col in unc.columns:
            apply(unc[col].map(_majority(known, col)))
    for hl in ("hemilineage", "itoleeHl", "trumanHl"):
        if hl not in unc.columns:
            continue
        if "class" in unc.columns:
            maj_hl_cls = _majority(known, [hl, "class"])
            if len(maj_hl_cls):
                apply(pd.MultiIndex.from_frame(unc[[hl, "class"]]).map(maj_hl_cls))
        apply(unc[hl].map(_majority(known, hl)))
    for col in ("predicted_nt", "celltype_predicted_nt"):
        if col in unc.columns:
            apply(unc[col])
    if "class" in unc.columns and "superclass" in unc.columns:
        maj_cs = _majority(known, ["class", "superclass"])
        if len(maj_cs):
            apply(pd.MultiIndex.from_frame(unc[["class", "superclass"]]).map(maj_cs))
    for col in ("class", "superclass"):
        if col in unc.columns:
            apply(unc[col].map(_majority(known, col)))

    resolved = inferred.notna()
    new_nt = nt.copy()
    new_nt.loc[unc.index[resolved]] = inferred.loc[resolved]
    counts = {k: int((inferred == k).sum()) for k in sorted(VALID_NT) if (inferred == k).any()}
    counts["unresolved"] = int((~resolved).sum())
    return new_nt, counts


def infer_uncalled_nt(c: Connectome, *, update_modulatory: bool = True) -> Connectome:
    """`c` with uncalled neurons' neurotransmitters inferred (`infer_nt`) and signed via `SIGN`.
    Preserves `reference`, `reference_rows`, `in_synapses` and `edge_x`."""
    new_nt, counts = infer_nt(c.neurons)
    if not counts or sum(v for k, v in counts.items() if k != "unresolved") == 0:
        return c
    old_sign = c.neurons.nt.map(SIGN).fillna(1.0).to_numpy(np.float32)
    new_sign = new_nt.map(SIGN).fillna(1.0).to_numpy(np.float32)
    flip = new_sign / old_sign
    weight = (c.weight * flip[c.pre]).astype(np.float32)
    neurons = c.neurons.assign(nt=new_nt)
    modulatory = new_nt.isin(MODULATORY).to_numpy(copy=True) if update_modulatory else c.modulatory
    return replace(c, weight=weight, neurons=neurons, modulatory=modulatory)
