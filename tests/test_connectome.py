"""Exact invariants of `rewired` and `subgraph` on a real 20,000-neuron subgraph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from learn2fly.core import connectome


@pytest.fixture(scope="module")
def sub(full: connectome.Connectome) -> connectome.Connectome:
    return full.subgraph(np.random.default_rng(0).choice(full.n, 20_000, replace=False))


def in_degree(c: connectome.Connectome, sign: int) -> np.ndarray:
    return np.bincount(c.post[np.sign(c.weight) == sign], minlength=c.n)


def test_rewired_keeps_ptr_weight_and_signed_in_degree(sub: connectome.Connectome) -> None:
    null = sub.rewired(0)
    assert null.ptr is sub.ptr
    assert null.weight is sub.weight
    assert null.neurons is sub.neurons
    for sign in (1, -1):
        assert (in_degree(null, sign) == in_degree(sub, sign)).all()
    assert (null.post != sub.post).mean() > 0.9


def test_rewired_is_seeded(sub: connectome.Connectome) -> None:
    assert (sub.rewired(1).post == sub.rewired(1).post).all()
    assert (sub.rewired(1).post != sub.rewired(2).post).any()


def test_rewired_within_keeps_every_label_pair(sub: connectome.Connectome) -> None:
    label = sub.neurons.type  # has NaN; unlabelled neurons form one stratum
    null = sub.rewired(0, within=label)
    code = label.factorize()[0]
    assert null.ptr is sub.ptr  # so every edge keeps its pre label
    assert (code[sub.post] == code[null.post]).all()
    assert (null.post != sub.post).any()


def test_silenced_zeroes_the_out_weights_of_idx_only(sub: connectome.Connectome) -> None:
    idx = np.random.default_rng(2).choice(sub.n, 50, replace=False)
    quiet = sub.silenced(idx)
    assert quiet.ptr is sub.ptr
    assert quiet.post is sub.post
    silenced = np.isin(sub.pre, idx)
    assert silenced.sum() > 0
    assert (quiet.weight[silenced] == 0).all()
    assert (quiet.weight[~silenced] == sub.weight[~silenced]).all()


def test_scaled_moves_one_pathway_and_cut_zeroes_it(sub: connectome.Connectome) -> None:
    """`scaled` multiplies the edges from `src` onto `dst` alone; `cut` is the factor 0."""
    rng = np.random.default_rng(3)
    src, dst = rng.choice(sub.n, 400, replace=False), rng.choice(sub.n, 400, replace=False)
    own = np.isin(sub.pre, src) & np.isin(sub.post, dst)
    assert own.sum() > 0
    tripled, cut = sub.scaled(src, dst, 3.0), sub.cut(src, dst)
    for got in (tripled, cut):
        assert got.ptr is sub.ptr
        assert got.post is sub.post
        assert got.weight.dtype == np.float32
        assert got.reference is sub.reference
        assert (got.weight[~own] == sub.weight[~own]).all()
    assert np.allclose(tripled.weight[own], 3.0 * sub.weight[own])
    assert (cut.weight[own] == 0).all()
    # the source's other edges and the target's other inputs are kept
    assert (cut.weight[np.isin(sub.pre, src) & ~own] == sub.weight[np.isin(sub.pre, src) & ~own]).all()


def test_blocked_scales_exactly_each_transmitters_out_weights(sub: connectome.Connectome) -> None:
    quiet = sub.blocked({"gaba": 0.25, "glutamate": 0.0})
    assert quiet.ptr is sub.ptr
    assert quiet.post is sub.post
    assert quiet.in_synapses is sub.in_synapses
    nt = sub.neurons.nt.to_numpy()[sub.pre]
    gaba, glut = nt == "gaba", nt == "glutamate"
    assert 0 < gaba.sum() < gaba.size
    assert (quiet.weight[glut] == 0).all()
    assert np.allclose(quiet.weight[gaba], sub.weight[gaba] * 0.25)
    assert (quiet.weight[~(gaba | glut)] == sub.weight[~(gaba | glut)]).all()
    assert quiet.weight.dtype == sub.weight.dtype


def test_in_synapses_is_anatomy_kept_by_silenced_and_subgraph_and_recomputed_by_rewired(
    full: connectome.Connectome, sub: connectome.Connectome
) -> None:
    exc, inh = full.in_strength()
    assert (full.in_synapses == exc + inh).all()
    assert full.in_synapses.dtype == np.float64
    idx = np.unique(np.random.default_rng(0).choice(full.n, 20_000, replace=False))  # sub's
    assert (sub.in_synapses == full.in_synapses[idx]).all()  # the full graph's, not the induced
    assert (sub.in_synapses > sum(sub.in_strength())).any()
    assert (sub.modulatory == full.modulatory[idx]).all()
    quiet = sub.silenced(np.random.default_rng(2).choice(sub.n, 50, replace=False))
    assert quiet.in_synapses is sub.in_synapses
    null = sub.rewired(0)
    assert null.in_synapses is not sub.in_synapses
    assert (null.in_synapses == sum(null.in_strength())).all()
    assert (null.in_synapses != sub.in_synapses).any()


def test_modulatory_marks_the_three_modulator_transmitters(sub: connectome.Connectome) -> None:
    nt = sub.neurons.nt
    assert (sub.modulatory == nt.isin(["dopamine", "octopamine", "serotonin"]).to_numpy()).all()
    assert 0 < sub.modulatory.sum() < sub.n
    assert sub.rewired(0).modulatory is sub.modulatory


def test_sign_follows_nt_with_flywire_filling_the_missing_calls(
    full: connectome.Connectome,
) -> None:
    """No-call neurons with a FlyWire GABA or glutamate call are inhibitory, the rest excitatory."""
    n = full.neurons
    no_call = n.consensus_nt.isna() | (n.consensus_nt == "unclear")
    assert no_call.sum() == 3602
    filled = no_call & n.nt.notna()
    assert filled.sum() == 1381
    inhibitory = np.flatnonzero((filled & n.nt.isin(["gaba", "glutamate"])).to_numpy())
    assert inhibitory.size == 833
    still_exc = no_call & ~n.nt.isin(["gaba", "glutamate", "histamine"])
    excitatory = np.flatnonzero(still_exc.to_numpy())
    for idx, sign in ((inhibitory, -1), (excitatory, 1)):
        edges = np.concatenate([np.arange(full.ptr[i], full.ptr[i + 1]) for i in idx])
        assert (np.sign(full.weight[edges]) == sign).all()


def test_subgraph_is_the_induced_edge_set(full: connectome.Connectome) -> None:
    idx = np.sort(np.random.default_rng(1).choice(full.n, 20_000, replace=False))
    sub = full.subgraph(idx)
    assert sub.n == idx.size
    assert (sub.neurons.bodyId.to_numpy() == full.neurons.bodyId.to_numpy()[idx]).all()
    keep = np.zeros(full.n, bool)
    keep[idx] = True
    pre = full.pre
    induced = keep[pre] & keep[full.post]  # CSR order, which subgraph preserves
    assert (idx[sub.pre] == pre[induced]).all()
    assert (idx[sub.post] == full.post[induced]).all()
    assert (sub.weight == full.weight[induced]).all()
