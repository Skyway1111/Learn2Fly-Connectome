"""Step 14's instruments: the light, its delivered count, the solve, the hops, the arms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import connectome, lif
from learn2fly.learning import (
    benchmark,
    conditioning,
    interference,
    learning,
    loop,
    plasticity,
    teacher,
)

if TYPE_CHECKING:
    from pathlib import Path

P = lif.Params(0.0565)
LIGHT = {"PAM08": 0.5}


def toy() -> conditioning.Circuit:
    """KC 0 onto the output 3; DAN 1 of the reward's type; 2 the probed control."""
    neurons = pd.DataFrame({"bodyId": range(4), "type": ["KC", "PAM08", "MBON05", "MBON05"],
                            "nt": ["acetylcholine", "dopamine", "glutamate",
                                   "glutamate"]})  # fmt: skip
    ptr, post = np.array([0, 1, 1, 1, 1]), np.array([3], np.int32)
    g = connectome.Connectome(ptr, post, np.array([1.0], np.float32), neurons,
                              np.array([4.0, 4.0, 4.0, 4.0]))  # fmt: skip
    table = pd.DataFrame({"edge": [0], "pre": [0], "post": [3], "role": ["output"],
                          "weight": [1.0], "synapses": [1], "gl": [0], "g4": [1]})  # fmt: skip
    return conditioning.Circuit(g, np.array([0]), {"MBON05": 3}, {"MBON05": 2}, np.array([1]),
                                table)  # fmt: skip


def runner(teacher: dict[str, float] | None) -> benchmark.Runner:
    circ = toy()
    cue = interference.commanded("a", np.array([0]), benchmark.GEOMETRY)
    out = benchmark.Runner(circ, P, 1, None, np.array([0]), np.array([1]), benchmark.GEOMETRY,
                           "t", cues=[cue], teacher=teacher)  # fmt: skip
    out.tonic = False  # no rule, so no tonic background to draw
    return out


def test_the_light_replaces_the_bursts_on_the_outcome_s_cells() -> None:
    """Under a teacher the DANs get one conductance per pulse over the burst and no forced spike."""
    # Without one the stimuli are 19A's, `learning.stimuli`'s forced bursts.
    lit = runner(LIGHT)
    got = lit.cue_stimuli(np.array([0]), np.array([1]), benchmark.GEOMETRY, 2000.0, 200.0, P)
    assert len(got) == 1 + conditioning.PULSES
    assert not any(s.driven for s in got)
    lights = got[1:]
    assert [s.t0_ms for s in lights] == [2200.0, 2700.0, 3200.0, 3700.0]
    assert all(s.t1_ms - s.t0_ms == learning.BURST_MS for s in lights)
    assert all(s.conductance_ns == LIGHT["PAM08"] and s.neurons.tolist() == [1] for s in lights)
    assert lit.pulse_window() == learning.BURST_MS
    clamp = runner(None)
    want = learning.stimuli(np.array([0]), np.array([1]), benchmark.GEOMETRY, 2000.0, 200.0, P)
    got = clamp.cue_stimuli(np.array([0]), np.array([1]), benchmark.GEOMETRY, 2000.0, 200.0, P)
    assert [(s.t0_ms, s.t1_ms, s.driven) for s in got[1:]] == [
        (s.t0_ms, s.t1_ms, s.driven) for s in want[1:]]  # fmt: skip
    assert len(want) == 1 + conditioning.PULSES * learning.PULSE_SPIKES
    burst = learning.burst(benchmark.GEOMETRY)[-1]
    assert clamp.pulse_window() == burst + conditioning.PULSE_WINDOW_MS
    with pytest.raises(ValueError, match="no light solved"):
        runner({"PAM07": 1.0}).cue_stimuli(np.array([0]), np.array([1]), benchmark.GEOMETRY,
                                          2000.0, 200.0, P)  # fmt: skip


def test_the_delivered_count_is_read_over_the_light_and_the_clamp_delivers_sixteen() -> None:
    """A strong light fires the naive DAN past sixteen; the clamp still delivers sixteen."""
    # The runner's per-pulse read and its DAN table agree.
    lit = runner({"PAM08": 20.0})
    lit.per_cell = True
    lit.trial("a", "pairing", conditioning.FORWARD_MS, label="x")
    frame, dans = lit.frame(), lit.dan_frame()
    assert frame.pulse1.iloc[0] > learning.PULSE_SPIKES
    assert frame.pulse1.iloc[0] <= learning.BURST_MS / P.refractory + 1
    by = dans.set_index("cell")
    assert by.loc[-1, "pulse1"] == frame.pulse1.iloc[0] == by.loc[1, "pulse1"]
    assert by.loc[-1, "type"] == "PAM08"
    assert frame.per_pulse.iloc[0] == pytest.approx(dans[dans.cell < 0][
        [f"pulse{k + 1}" for k in range(conditioning.PULSES)]].to_numpy().mean())  # fmt: skip
    clamp = runner(None)
    clamp.trial("a", "pairing", conditioning.FORWARD_MS, label="x")
    assert clamp.frame().pulse1.iloc[0] == learning.PULSE_SPIKES
    assert clamp.dan_frame().pulse1.iloc[0] == learning.PULSE_SPIKES


def test_the_solve_bisects_to_the_target_and_names_the_cue_at_zero() -> None:
    calls = []

    def count(x: np.ndarray) -> np.ndarray:
        calls.append(x.copy())
        return np.array([3.0 + 40.0 * x[0], 20.0 + x[1]])

    ns, got = teacher.solve_ns(count, 2)
    assert ns[0] == pytest.approx((teacher.TARGET - 3.0) / 40.0, abs=1e-5)
    assert abs(got[0] - teacher.TARGET) < 1e-3
    assert ns[1] == 0.0  # the cue alone already delivers it
    assert got[1] == 20.0
    assert len(calls) == 2 + teacher.BISECTIONS
    low = np.array([0.0, 0.0])
    ns, got = teacher.solve_ns(lambda x: 0.1 * x, 2, bracket=(0.0, 1.0))
    np.testing.assert_array_equal(ns, 1.0)  # unreachable: the bracket's top and its count
    np.testing.assert_allclose(got, 0.1)
    assert (low <= ns).all()


def test_hops_iterate_the_two_hop_share() -> None:
    """test_loop's toy: -1/4 direct, +3/4 through X, nothing three on; a unit chain carries one."""
    neurons = pd.DataFrame({"bodyId": [0, 1, 2], "type": ["M", "X", "D"],
                            "nt": ["glutamate", "gaba", "dopamine"]})  # fmt: skip
    g = connectome.Connectome(np.array([0, 2, 3, 3]), np.array([1, 2, 2], np.int32),
                              np.array([-4.0, -1.0, -3.0], np.float32), neurons,
                              np.array([0.0, 4.0, 4.0]))  # fmt: skip
    got = teacher.hops(g, np.array([0]), np.array([2]))
    direct, via = loop.two_hop(g, np.array([0]), np.array([2]))
    assert got == pytest.approx([direct, via.sum(), 0.0])
    chain = connectome.Connectome(np.array([0, 1, 2, 3, 3]), np.array([1, 2, 3], np.int32),
                                  np.ones(3, np.float32),
                                  pd.DataFrame({"bodyId": range(4), "type": list("abcd"),
                                                "nt": ["acetylcholine"] * 4}),
                                  np.array([0.0, 1.0, 1.0, 1.0]))  # fmt: skip
    assert teacher.hops(chain, np.array([0]), np.array([3])) == pytest.approx([0.0, 0.0, 1.0])
    assert teacher.hops(chain, np.array([0]), np.array([], np.int32)) == [0.0, 0.0, 0.0]


def test_the_omission_window_and_the_dan_reads_count_each_window() -> None:
    """The reward's window is the first pulse to the last burst's end, 200 to 1,940 ms."""
    # The DAN reads count each cell's spikes per window: cue, each pulse, omission and the read.
    assert benchmark.OMISSION == (conditioning.FORWARD_MS, 200.0 + 1500.0 + learning.BURST_MS)
    assert benchmark.OMISSION == (200.0, 1940.0)
    lit = runner(LIGHT)
    lit.per_cell = True
    cue = 5000.0
    at = cue + np.array([100.0, 500.0, 710.0, 1935.0, 1945.0])
    record = lif.Spikes(at, np.ones(at.size, np.int32), 4)
    onsets = cue + conditioning.FORWARD_MS + np.array(benchmark.GEOMETRY.pulses)
    lit.dan_reads([record], 0, cue, onsets, learning.BURST_MS, label="t", seed=0)
    got = lit.dan_frame().set_index("cell")
    assert got.index.tolist() == [-1, 1]
    for cell in (-1, 1):
        row = got.loc[cell]
        assert (row.cue, row.omission, row.read) == (3, 3, 4)
        assert (row.pulse1, row.pulse2, row.pulse3, row.pulse4) == (0, 1, 0, 1)
    assert got.loc[-1, "cells"] == 1


def test_the_arms_are_the_declared_eight() -> None:
    ns = {"inhibitory": {"PAM08": 0.1, "PAM07": 0.2, "PPL101": 0.3},
          "excitatory": {"PAM08": 0.0, "PAM07": 0.1, "PPL101": 0.3}}  # fmt: skip
    arms = teacher.arms(ns)
    assert [a.name for a in arms] == [
        "clamped, inhibitory", "autonomous, inhibitory", "clamped, excitatory",
        "autonomous, excitatory", "autonomous, inhibitory, M2", "autonomous, excitatory, M2",
        "autonomous, inhibitory, bracket", "autonomous, excitatory, bracket",
    ]  # fmt: skip
    by = {a.name: a for a in arms}
    assert by["clamped, inhibitory"]._replace(name="candidate", route="inhibitory") == (
        benchmark.CANDIDATE
    )  # 19A's arm, the history check
    for route in loop.RECEPTORS:
        assert by[f"clamped, {route}"].teacher is None
        assert by[f"autonomous, {route}"].teacher == ns[route]
        assert by[f"autonomous, {route}, M2"].level == teacher.M2_LEVEL
        assert plasticity.rule_hash(by[f"autonomous, {route}, M2"].rule) == teacher.M2_HASH
        assert by[f"autonomous, {route}, bracket"].level == loop.LEVEL
        assert all(a.route == route for a in arms if route in a.name)
    assert all(a.sections == benchmark.BOTH for a in arms)
    assert teacher.M2_LEVEL == pytest.approx(1.7888, abs=5e-5)
    assert teacher.M2_BOTH["eta_a"] / 0.887278 == pytest.approx(0.003003, abs=2e-6)  # 9R's protect


def test_doses_sum_each_cell_s_spikes_by_compartment() -> None:
    comp = learning.one_kc(2, learning.PULSE_SPIKES)
    got = teacher.doses(comp, pd.Series({1: 16.0, 2: 32.0, 0: 5.0}))  # cell 0 doses nothing
    assert got[conditioning.GAMMA4] == pytest.approx(1.5)
    assert all(v == 0.0 for k, v in got.items() if k != conditioning.GAMMA4)


def test_the_solved_light_is_kept_beside_its_level_and_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(teacher, "NS_FILE", str(tmp_path / "ns.json"))
    assert teacher.load_ns(missing_ok=True) is None
    with pytest.raises(ValueError, match="missing"):
        teacher.load_ns()
    ns = {"inhibitory": {"PAM08": 0.5}}
    teacher.save_ns(ns)
    assert teacher.load_ns()["ns"] == ns
    assert "host" not in teacher.load_ns()
    teacher.save_ns(ns, host=True)
    assert teacher.load_ns()["host"] is True
    monkeypatch.setattr(teacher, "REST_LEVEL", 1.0)
    with pytest.raises(ValueError, match="stale"):
        teacher.load_ns()
