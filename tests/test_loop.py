"""Step 13A's instruments: the level's scope, the receptor arm, the two-hop share, Hige's read."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome, lif, session
from learn2fly.learning import conditioning, learning, loop, teaching
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.olfaction import operating

if TYPE_CHECKING:
    from collections.abc import Callable

P = lif.Params(0.0565)


def test_the_level_is_one_row_on_every_kc_to_mbon_edge(full: connectome.Connectome) -> None:
    """The fast route triples on KC-to-MBON edges and nowhere else; the slow route stays empty."""
    base = [w.copy() for w in lif.routed(full)]
    with operating.routes(loop.level_table(3.0)):
        fast, slow = lif.routed(full)
    hit = lif.family(full, loop.KC)[full.pre] & lif.family(full, loop.MBON)[full.post]
    assert hit.sum() > 0
    np.testing.assert_array_equal(fast[hit], 3 * base[0][hit])
    np.testing.assert_array_equal(fast[~hit], base[0][~hit])
    np.testing.assert_array_equal(slow, base[1])


def test_the_receptor_arm_flips_mbon05_s_dan_edges_alone(full: connectome.Connectome) -> None:
    arm = loop.receptor_graph(full, loop.RECEPTORS["excitatory"])
    dans = lif.family(full, ("class", "DAN"))
    hit = np.isin(full.pre, full.select([conditioning.PRIMARY])) & dans[full.post]
    assert (full.weight[hit] < 0).all()  # glutamate under connectome.SIGN
    np.testing.assert_array_equal(arm.weight[hit], -full.weight[hit])
    np.testing.assert_array_equal(arm.weight[~hit], full.weight[~hit])
    np.testing.assert_array_equal(arm.in_synapses, full.in_synapses)  # the anatomy's resistance
    assert loop.receptor_graph(full, loop.RECEPTORS["inhibitory"]) is full


def toy() -> connectome.Connectome:
    """M (glutamate) onto X (GABA) and D, X onto D: M -4 to X, M -1 to D, X -3 to D."""
    neurons = pd.DataFrame({"bodyId": [0, 1, 2], "type": ["M", "X", "D"],
                            "nt": ["glutamate", "gaba", "dopamine"]})  # fmt: skip
    ptr = np.array([0, 2, 3, 3])
    post = np.array([1, 2, 2], np.int32)
    weight = np.array([-4.0, -1.0, -3.0], np.float32)
    return connectome.Connectome(ptr, post, weight, neurons, np.array([0.0, 4.0, 4.0]))


def test_two_inhibitory_hops_carry_a_positive_share() -> None:
    """Direct -1/4 of D's input; through X, (-4/4) x (-3/4) = +3/4, the disinhibition."""
    direct, via = loop.two_hop(toy(), np.array([0]), np.array([2]))
    assert direct == pytest.approx(-0.25)
    assert via["X"] == pytest.approx(0.75)
    assert via.sum() == pytest.approx(0.75)  # M's own row contributes nothing: nothing reaches M


def test_a_sign_is_called_only_past_its_standard_errors() -> None:
    assert loop.call(1.0, 0.4) == 1
    assert loop.call(-1.0, 0.1) == -1
    assert loop.call(1.0, 0.6) == 0  # 2 SE is 1.2: not called


def test_hige_s_charge_is_the_window_less_the_pre_window_at_each_pipette() -> None:
    """A 1 nS ge step over the window reads 1 nS x 60 mV x 1.4 s; a flat gi cancels in the pre."""
    a, w = P.steps(conditioning.CUE_AT_MS), P.steps(conditioning.WINDOW_MS)
    g = np.zeros((4, a + w + 10))
    g[0, a : a + w] = 1.0
    g[1] = 2.0
    out = loop.charges(g, P)
    assert out[f"{loop.PIPETTE['4H']} at -60"] == pytest.approx(84.0, rel=1e-9)
    assert out[f"{loop.PIPETTE['3D']} at -70"] == pytest.approx(98.0, rel=1e-9)
    g[1, a : a + w] += 1.0  # one more nS of GABA over the window: outward at every stated pipette
    gap = 1.4 * (loop.reversal_of(loop.PIPETTE["3D"]) - (-60.0))
    assert loop.charges(g, P)[f"{loop.PIPETTE['3D']} at -60"] == pytest.approx(84.0 + gap)
    assert gap < 0


def test_hige_s_bars_carry_both_pipettes_and_their_sems() -> None:
    want = loop.targets()
    assert set(want.index) == {(panel, cue) for panel in loop.PIPETTE for cue in loop.HIGE_CUES}
    assert (want["sem"] > 0).all()
    assert want.loc[("4H", "cs+"), "value"] == pytest.approx(244.8, abs=0.1)  # step 4's read
    assert want.loc[("4E", "cs+"), "value"] == pytest.approx(115.1, abs=0.1)
    assert 200 < want.loc[("3D", "cs+"), "value"] < 300


def test_hige_s_protocol_dilutes_his_two_odours_and_leaves_the_bank_at_turner_s() -> None:
    d = representation.protocol("hige")
    at = np.log10(0.02) + kenyon.HALLEM_FLOW
    for key in loop.HIGE_CUES.values():
        assert d[key] == d[kenyon.ODOURS[key]] == pytest.approx(at)
    assert d[kenyon.ODOURS["PA"]] == pytest.approx(representation.TURNER_DELIVERED
                                                   + kenyon.HALLEM_FLOW)  # fmt: skip


def test_the_resistance_row_names_its_family_and_restores(full: connectome.Connectome) -> None:
    kept = lif.R_IN
    cell = full.select([loop.HIGE_OUTPUT])
    with conditioning.resistance(("type", loop.HIGE_OUTPUT), 926.0):
        np.testing.assert_allclose(lif.resistance(full)[cell], 0.926)
    assert lif.R_IN is kept
    with conditioning.apl_resistance(15.0):
        assert lif.R_IN["APL"] == (("type", "APL"), 15.0)
        assert list(lif.R_IN) == list(kept)  # the APL row replaced in place, the identity's order
    assert lif.R_IN is kept


def test_a_named_stream_gives_two_trials_one_raster(
    fan_in: Callable[[list[float]], connectome.Connectome], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two trials under one stream draw the same cue spikes a full interval apart; None does not."""
    g = fan_in([1.0, 1.0, 1.0])  # cue 0 and DAN 1 onto the output 3; 2 is the probed control
    table = pd.DataFrame({"edge": [0], "pre": [0], "post": [3], "role": ["output"],
                          "weight": [1.0], "synapses": [1], "gl": [0], "g4": [0]})  # fmt: skip
    circ = conditioning.Circuit(g, np.array([0]), {"MBON05": 3}, {"MBON05": 2}, np.array([1]),
                                table)  # fmt: skip
    keys, heads = [], []
    run = session.Session.run

    def spy(self: session.Session, *args: object, **kw: object) -> list[lif.Spikes]:
        keys.append(kw.get("key"))
        got = run(self, *args, **kw)
        if kw.get("probe") is not None and len(kw["probe"]):
            at = got[0].t_ms[got[0].neuron == 0] - self.t_ms + args[0]  # from the segment's start
            heads.append(np.rint(at / P.dt).astype(int))  # steps: session time rounds in the ulp
        return got

    monkeypatch.setattr(session.Session, "run", spy)
    runner = learning.Runner(circ, P, 1, None, np.array([0]), np.array([1]), learning.RECORD, "t")
    for _ in range(2):
        runner.trial("a", "pre", stream="probe")
    runner.trial("a", "pre")
    assert keys == ["probe/1", "probe/2", "probe/1", "probe/2", None, None]
    assert heads[0].size > 0
    np.testing.assert_array_equal(heads[0], heads[1])
    assert not np.array_equal(heads[0], heads[2])


def test_teaching_arm_keeps_its_default_route_table() -> None:
    """`table=None` is step 8's route table, so the step-8 blocks run unchanged."""
    assert teaching.route_table(1.0) == lif.ROUTES | {
        (("class", "Kenyon_Cell"), ("type", t)): (1.0, 0.0) for t in conditioning.OUTPUTS
    }
