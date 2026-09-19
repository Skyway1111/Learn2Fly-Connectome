"""9R's instruments: mAChR-B's EC50, the route shares, the one-KC bench, the fork of M2's state."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome
from learn2fly.learning import causal, learning, plasticity, selection


def test_ec50_passes_through_manoim_wolkovitz_s_two_points() -> None:
    got = selection.ec50(np.array(selection.MACHR_MV))
    assert got == pytest.approx(np.array(selection.MACHR_EC50), rel=1e-12)


def test_routes_read_direct_and_one_intermediate_input_shares() -> None:
    """A -> B -> C with B's and C's other inputs: each share is a fraction of the target's."""
    # edges: A->B 2, X->B 2, B->C 3, Y->C 1, A->C 0; indices A0 B1 C2 X3 Y4
    ptr = np.array([0, 1, 2, 2, 3, 4])
    post = np.array([1, 2, 1, 2], np.int32)
    weight = np.array([2.0, 3.0, 2.0, 1.0], np.float32)
    neurons = pd.DataFrame({"type": ["A", "B", "C", "X", "Y"], "bodyId": np.arange(5),
                            "nt": "acetylcholine"})  # fmt: skip
    g = connectome.Connectome(ptr, post, weight, neurons)
    got = selection.routes(g, "A", ("B", "C")).set_index("target")
    assert got.direct["B"] == pytest.approx(0.5)
    assert got.direct["C"] == 0.0
    assert got.two_hop["C"] == pytest.approx(0.5 * 3 / 4)


def test_the_bench_shares_a_draw_s_background_and_swaps_state() -> None:
    """Two conditions with the same events hold one strength; `swap` trades M2's state."""
    rule = {**selection.M1, **selection.M2_LATENT}
    bench = selection.Bench(rule, 2, 2, 2, 1.0)
    got = bench.run(20000.0, [bench.pairing(1000.0)] * 2)
    assert (got[0] == got[1]).all()
    assert not (got[:, 0] == got[:, 1]).all()  # two draws, two backgrounds
    bench.rule.latent.reshape(2, 2, -1)[0] = 7.0
    bench.swap(0, 1)
    assert (bench.rule.latent.reshape(2, 2, -1)[1] == 7.0).all()


def test_a_fork_keeps_the_per_row_edge_map() -> None:
    rule = plasticity.Rule.new(learning.one_kc(2, learning.PULSE_SPIKES), 2, "wt",
                               {**selection.M1, **selection.M2_LATENT})  # fmt: skip
    first = rule.pairs().shape
    forked = rule.tile(3)
    assert isinstance(forked, causal.CausalRule)
    assert forked.pairs().shape == (6, *first[1:])


def test_matching_reuses_the_solved_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def measured(_c: object, _net: object, rule: dict, _level: float) -> pd.DataFrame:
        calls.append((rule["eta_a"], rule["eta_e"]))
        return pd.DataFrame({"group": ["called"], "output": ["MBON05"], "write": [rule["eta_a"]]})

    monkeypatch.setattr(selection, "episode", measured)
    scale, got = selection.matched(None, None, {"eta_a": 1.0, "eta_e": 2.0}, 1.0, 2.0)
    assert scale == pytest.approx(2.0, rel=selection.MATCH_TOL)
    assert selection.cued(got) == scale
    assert len(calls) == len(set(calls))
