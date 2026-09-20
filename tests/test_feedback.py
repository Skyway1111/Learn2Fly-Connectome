"""Step 14R's instruments: the forks, the probed head, the four stages and their arithmetic."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome, lif
from learn2fly.learning import benchmark, conditioning, feedback, interference, learning, teaching
from learn2fly.learning.conditioning import CUE_AT_MS, FORWARD_MS, TAIL_MS
from learn2fly.validation import reflexes

P = lif.Params(0.0565)
LIGHT = {"PAM08": 0.5, "PAM07": 0.4, "PPL101": 3.0}


def toy() -> conditioning.Circuit:
    """KC 0 onto the output 3; PAM08 1 and PAM07 4 the reward's types; 2 the control."""
    # 5 is a boundary cell. MBON05's output reaches PAM07, the KC and, from the control, PAM08.
    neurons = pd.DataFrame({
        "bodyId": range(6),
        "type": ["KC", "PAM08", "MBON05", "MBON05", "PAM07", "boundary_PAM07"],
        "nt": ["acetylcholine", "dopamine", "glutamate", "glutamate", "dopamine", "acetylcholine"],
        "class": ["Kenyon_Cell", "DAN", "MBON", "MBON", "DAN", "boundary"],
    })  # fmt: skip
    # edges in CSR order: 0->3, 2->1, 3->0, 3->4, 5->4
    ptr = np.array([0, 1, 1, 2, 4, 4, 5])
    post = np.array([3, 1, 0, 4, 4], np.int32)
    weight = np.array([2.0, -3.0, -5.0, -7.0, 11.0], np.float32)
    g = connectome.Connectome(ptr, post, weight, neurons, np.full(6, 4.0))
    table = pd.DataFrame({"edge": [0], "pre": [0], "post": [3], "role": ["output"],
                          "weight": [2.0], "synapses": [2], "gl": [0], "g4": [2]})  # fmt: skip
    return conditioning.Circuit(g, np.array([0]), {"MBON05": 3}, {"MBON05": 2},
                                np.array([1, 4]), table)  # fmt: skip


def probe() -> feedback.Probe:
    circ = toy()
    cue = interference.commanded("a", np.array([0]), benchmark.GEOMETRY)
    out = feedback.Probe(circ, P, 1, None, np.array([0]), np.array([1, 4]), benchmark.GEOMETRY,
                         "feedback", cues=[cue], teacher=LIGHT)  # fmt: skip
    out.tonic = False
    return out


def test_the_forks_cut_one_pathway_block_one_cell_and_scale_the_pathway() -> None:
    circ = toy()
    got = feedback.forks(circ)
    assert list(got) == list(feedback.FORKS)
    assert got["intact"] is circ.sub
    w = circ.sub.weight
    # the cut zeroes MBON05's edges onto the teacher DANs alone: 2->1 and 3->4, not 3->0
    assert got["cut"].weight.tolist() == [w[0], 0.0, w[2], 0.0, w[4]]
    # the block zeroes every MBON05 output, the KC's input among them
    assert got["blocked"].weight.tolist() == [w[0], 0.0, 0.0, 0.0, w[4]]
    assert got["x3"].weight.tolist() == pytest.approx([w[0], 3 * w[1], w[2], 3 * w[3], w[4]])
    assert got["x10"].weight.tolist() == pytest.approx([w[0], 10 * w[1], w[2], 10 * w[3], w[4]])
    for fork in got.values():
        assert fork.ptr is circ.sub.ptr
        assert fork.post is circ.sub.post
        assert fork.reference is circ.sub.reference


def test_the_probed_head_covers_the_reward_s_window_for_a_test_and_a_pairing_alike() -> None:
    lit = probe()
    want = CUE_AT_MS + benchmark.OMISSION[1] + TAIL_MS
    assert lit.head(None, benchmark.GEOMETRY.cue_ms) == want
    assert lit.head(FORWARD_MS, benchmark.GEOMETRY.cue_ms) == want
    assert learning.head_ms(benchmark.GEOMETRY, None, benchmark.GEOMETRY.cue_ms) < want
    assert learning.head_ms(benchmark.GEOMETRY, FORWARD_MS, benchmark.GEOMETRY.cue_ms) < want
    # the outputs and the control first, as conditioning.read indexes them, then the teacher DANs
    assert lit.probe() == [3, 2, 1, 4]
    assert lit.probed.tolist() == [1, 4]
    assert lit.boundary.tolist() == [5]


def test_the_dan_reads_integrate_each_type_s_conductance_per_window() -> None:
    lit = probe()
    cue, dt = CUE_AT_MS, P.dt
    steps = round((CUE_AT_MS + benchmark.OMISSION[1] + TAIL_MS) / dt)
    g = np.zeros((4, 4, steps))
    g[2, 0] = 1.0  # PAM08: 1 nS of ge throughout
    g[3, 1] = 2.0  # PAM07: 2 nS of gi throughout
    g[3, 0, round((cue + 300.0) / dt) : round((cue + 400.0) / dt)] = 4.0  # 100 ms of ge in pulse 1
    at = cue + np.array([50.0, 1000.0])
    record = [lif.Spikes(at, np.array([5, 1], np.int32), 6, v=np.zeros((4, steps)), g=g)]
    onsets = cue + FORWARD_MS + np.array(benchmark.GEOMETRY.pulses)
    lit.dan_reads(record, 0, cue, onsets, learning.BURST_MS, label="t", seed=0)
    got = lit.input_frame().set_index(["type", "window"])
    windows = {"cue", "pulse1", "pulse2", "pulse3", "pulse4", "omission", "read"}
    assert set(got.index.get_level_values("window")) == windows
    assert got.loc[("PAM08", "cue"), "ge"] == pytest.approx(conditioning.WINDOW_MS)
    assert got.loc[("PAM07", "cue"), "gi"] == pytest.approx(2 * conditioning.WINDOW_MS)
    assert got.loc[("PAM07", "cue"), "ge"] == pytest.approx(400.0)  # 4 nS over 100 ms
    assert got.loc[("PAM07", "pulse1"), "ge"] == pytest.approx(400.0)  # 200 to 440 ms holds it
    assert got.loc[("PAM07", "pulse2"), "ge"] == 0.0
    span = benchmark.OMISSION[1] - benchmark.OMISSION[0]
    assert got.loc[("PAM08", "omission"), "ge"] == pytest.approx(span)
    assert got.loc[("PAM07", "read"), "gi"] == pytest.approx(2 * benchmark.OMISSION[1])
    assert (got.raster == 1).all()  # the boundary cell's one spike, the raster's fingerprint
    assert "PPL101" not in got.index.get_level_values("type")  # no cell of the type here
    short = [lif.Spikes(at, np.array([5, 1], np.int32), 6, v=None, g=g[:, :, : steps // 2])]
    with pytest.raises(ValueError, match="ends past the probed head"):
        lit.dan_reads(short, 0, cue, onsets, learning.BURST_MS, label="t", seed=0)


def test_grafting_and_the_light_factor_restore_the_runner() -> None:
    lit = probe()
    circ, graph = lit.circ, lit.circ.sub.silenced(np.array([3]))
    with feedback.grafted(lit, circ, graph):
        assert lit.circ.sub is graph
        assert lit.brain.c is graph
        assert lit.circ.plastic is circ.plastic
    assert lit.circ is circ
    assert lit.brain.c is circ.sub
    with feedback.lit(lit, 1.1):
        assert lit.teacher == {t: pytest.approx(1.1 * v) for t, v in LIGHT.items()}
    assert lit.teacher is LIGHT


def test_the_coincidence_is_weighted_by_the_cued_gamma4_synapses() -> None:
    """Two cued rows with three and one gamma-4 synapses: the rows' coincidence, weighted."""
    circ = toy()._replace(plastic=pd.DataFrame({
        "edge": [0, 1], "pre": [0, 1], "post": [3, 3], "role": ["output"] * 2,
        "weight": [1.0, 1.0], "synapses": [3, 1], "gl": [0, 0], "g4": [3, 1]}))  # fmt: skip
    col = learning.plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
    coin = np.zeros((2, 2, len(learning.plasticity.COMPARTMENTS)))
    coin[:, 0, col], coin[:, 1, col] = [1.0, 2.0], [5.0, 6.0]
    rule = SimpleNamespace(coin=coin, comp=SimpleNamespace(kc_row=np.array([0, 1])))
    got = feedback.coincidence(rule, circ, np.array([0, 1]))
    np.testing.assert_allclose(got, [(3 * 1.0 + 1 * 5.0) / 4, (3 * 2.0 + 1 * 6.0) / 4])
    np.testing.assert_allclose(feedback.coincidence(rule, circ, np.array([0])), [1.0, 2.0])


def synthetic() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two states, five forks, two reads and the range on one configuration, one seed."""
    dans, inputs, writes = [], [], []
    keys = {"route": "inhibitory", "physiology": "native", "engine": "kernel"}
    for state, depth in (("naive", 1.0), ("acquired", 0.8)):
        for fork in feedback.FORKS:
            gain = {"intact": 1.0, "cut": 0.0, "blocked": 0.0, "x3": 3.0, "x10": 10.0}[fork]
            for label in feedback.READS:
                ranged = fork == "intact" and label == "A reward"
                for factor in feedback.RANGE if ranged else (1.0,):
                    tags = {**keys, "state": state, "fork": fork, "label": label, "factor": factor}
                    reward = label == "A reward"
                    pulse = (16.0 * factor - gain * depth) if reward else 0.0
                    omission = 1.5 - 0.05 * gain * depth
                    for t, cells in (("PAM08", 50), ("PAM07", 14)):
                        dans.append({**tags, "seed": 0, "type": t, "cells": cells, "cell": -1,
                                     "cue": omission, "omission": omission,
                                     "read": omission + 4 * pulse,
                                     **{f"pulse{k + 1}": pulse for k in range(4)}})  # fmt: skip
                        inputs.append({**tags, "seed": 0, "type": t, "window": "read", "raster": 7,
                                       "ge": 40.0, "gi": 10.0 + 3.0 * gain * depth, "gs": 0.0,
                                       "gb": 0.0})  # fmt: skip
                    dose = pulse * 64 * 4 / 512
                    writes.append({**tags, "censored": False, "bounded": True,
                                   "MBON05 write": -0.006 * dose if reward else 0.0001,
                                   "MBON11 write": 0.0, "coin": 100 * dose,
                                   "dose g4": dose, "mbon05 spikes": 10 * depth,
                                   "mbon05 charge": 170.0, "kc_hz": 2.5,
                                   "light": 1000.0 * factor if reward else 0.0})  # fmt: skip
    return pd.DataFrame(dans), pd.DataFrame(inputs), pd.DataFrame(writes)


def test_the_stage_tables_read_the_forks_the_states_and_the_range() -> None:
    dans, inputs, writes = synthetic()
    table = feedback.stages(dans, inputs, writes)
    assert len(table) == len(writes)
    intact = table.xs(("naive", "intact", "A reward", 1.0),
                      level=("state", "fork", "label", "factor"))  # fmt: skip
    assert intact["spikes pulse"].iloc[0] == pytest.approx(15.0)  # the gain 1 at depth 1
    assert intact["input inh"].iloc[0] == pytest.approx(13.0)
    moved = feedback.moves(table)
    feed = moved.xs(("naive", "A reward", "cut"), level=("state", "label", "against")).iloc[0]
    assert feed["spikes pulse"] == pytest.approx(-1.0)  # MBON05's inhibition costs a spike
    assert feed["input inh"] == pytest.approx(3.0)
    assert feed["dose g4"] == pytest.approx(-0.5)
    assert feed["write"] == pytest.approx(0.003)
    gone = feedback.omission(table)
    # the trained cue's MBON05 output is 0.8 of the naive one, so its inhibition lifts by 0.01
    assert gone.xs("intact", level="fork")["spikes omission"].iloc[0] == pytest.approx(0.01)
    assert gone.xs("cut", level="fork")["spikes omission"].iloc[0] == pytest.approx(0.0)
    assert gone.xs("x10", level="fork")["spikes omission"].iloc[0] == pytest.approx(0.1)
    gained = feedback.gains(table)
    x3 = gained.xs(("naive", "A reward", "x3"), level=("state", "label", "gain")).iloc[0]
    assert x3["spikes pulse"] == pytest.approx(-2.0)
    slopes = feedback.chain(table)
    row = slopes.xs("naive", level="state").iloc[0]
    assert row["spikes per light"] == pytest.approx(16.0 / 1000.0)
    assert row["write per dose"] == pytest.approx(-0.006)
    assert row["spikes low"] < row["spikes high"]
    guess = feedback.predicted(moved, slopes)
    assert guess["ratio"].iloc[0] == pytest.approx(1.0)  # a linear chain predicts itself
    assert feedback.resolution(dans, 1) == pytest.approx(1 / 64)
    types = feedback.by_type(dans, inputs)
    pam07 = types.xs(("naive", "PAM07"), level=("state", "type"))
    assert pam07["inh"].iloc[0] == pytest.approx(3.0)
    rows = feedback.rows_of(("inhibitory", "native", "kernel"), table, moved, gone, slopes, guess,
                            inputs, 1 / 64)  # fmt: skip
    assert len({name for name, _ in rows}) == len(rows)  # every row its own name
    assert any("share their raster" in name and ok for name, ok in rows)
    assert any("omission signal" in name and ok for name, ok in rows)  # positive on this route
    assert any("teacher decreases" in name and ok for name, ok in rows)
    assert any("light range" in name and ok for name, ok in rows)


def test_the_fine_launch_is_one_delay_block_and_the_launch_reference() -> None:
    """The host's fine launch is the kernel's block, `learning.FINE_MS`."""
    assert learning.FINE_MS == reflexes.PARAMS.delay
    assert benchmark.LAUNCH[0][1] == learning.FINE_MS
    assert benchmark.LAUNCH[0][2] is False
    assert benchmark.LAUNCH[-1][2] is None
    assert teaching.LAUNCH_ARMS[0][1] == learning.FINE_MS
    assert teaching.LAUNCH_ARMS[-1][2] is True
    assert feedback.ENGINES["host"] == (False, learning.FINE_MS)
