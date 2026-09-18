"""The learning circuit's selection, the two DAN modalities and the charge readout."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from learn2fly.core import lif
from learn2fly.learning import conditioning
from tests.test_lif import DELIVERED, FORCE_EVERY_STEP, P, steps_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from learn2fly.core import connectome


def test_the_circuit_names_one_output_per_type_and_the_gamma4_dans(
    full: connectome.Connectome,
) -> None:
    circ = conditioning.circuit(full)
    n = circ.sub.neurons
    assert circ.sub.n == 16157
    assert (n.somaSide.iloc[circ.kcs] == conditioning.SIDE).all()
    assert 700 < circ.kcs.size < 800  # the right gamma KCs, each once, in a fixed order
    assert np.unique(circ.kcs).size == circ.kcs.size
    assert list(circ.outputs) == list(conditioning.OUTPUTS)
    for t, cell in circ.outputs.items():
        assert n.type.iloc[cell] == t
        assert n.type.iloc[circ.controls[t]] == t
        assert cell != circ.controls[t]
    assert set(n.type.iloc[circ.dans]) == set(conditioning.DANS)
    # 25 PAM08 and 7 PAM07 have a soma on the pattern side; one PAM07 puts 146 synapses on it
    # against 159 on the other, so selection by partner keeps 31 of the 32.
    assert circ.dans.size == 31
    assert (n.somaSide.iloc[circ.dans] == conditioning.SIDE).all()
    plastic = circ.plastic
    assert (plastic.gl <= plastic.synapses).all()
    gamma = plastic[["g1", "g2", "g3", "g4", "g5"]].sum(axis=1)
    syn = conditioning.mb_synapses(full, circ.sub, ["neuropil", "compartment"])
    assert (
        syn.neuropil[syn.compartment.isin(["g1", "g2", "g3", "g4", "g5"])].isin(["gL", "CRE"]).all()
    )
    assert (gamma <= plastic.synapses).all()
    assert (plastic[["pedc", "a1", "a2", "a3"]].sum(axis=1) <= plastic.synapses - plastic.gl).all()
    assert (plastic.weight == plastic.synapses).mean() > 0.9  # the feather and the graph agree
    keys = circ.sub.pre.astype(np.int64) * circ.sub.n + circ.sub.post
    want = plastic.pre.to_numpy(np.int64) * circ.sub.n + plastic.post
    assert (keys[plastic.edge] == want).all()
    primary = plastic[(plastic.role == "output") & (plastic.post == circ.outputs["MBON05"])]
    assert 0.8 < primary.gl.sum() / primary.synapses.sum() < 0.85  # the rest in CRE, beside gL
    assert 0.85 < primary.g4.sum() / primary.synapses.sum() < 0.95
    on_pattern = primary[primary.pre.isin(circ.kcs)].synapses.sum() / primary.synapses.sum()
    assert on_pattern > 0.95  # the rest: 504 synapses from left gamma KCs, 228 from right a'/b'


def test_pulses_force_one_spike_per_dan_at_the_commanded_steps_and_light_none(
    fan_in: Callable,
) -> None:
    # A run covers the forward train, which ends after the read window: a pulse outside the
    # run draws nothing, so the calibration would read a missing spike as a silent DAN.
    last = conditioning.pulse_times(conditioning.CUE_AT_MS + conditioning.FORWARD_MS)[-1]
    assert last + conditioning.PULSE_MS <= conditioning.duration()
    assert last > conditioning.CUE_AT_MS + conditioning.WINDOW_MS
    c = fan_in([1, 1])
    dans = np.array([0, 1], np.int32)
    steps = P.steps(conditioning.pulse_times(100.0)[-1] + 100.0)
    ptr, nrn, stimulated = lif._raster(c.n, conditioning.pulses(dans, 100.0, P), steps, P.dt, 0)
    at = np.repeat(np.arange(steps), np.diff(ptr))
    want = P.steps(100.0) + np.arange(conditioning.PULSES) * P.steps(1000 / conditioning.PULSE_HZ)
    assert sorted(zip(at.tolist(), nrn.tolist(), strict=True)) == [
        (t, i) for t in want for i in dans
    ]
    assert not stimulated.any()  # driven: the DAN keeps its threshold
    light = conditioning.optical(dans, 100.0, 4.0)
    assert lif._raster(c.n, light, steps, P.dt, 0)[1].size == 0
    idx, g = lif.drive(light, steps, P.dt)
    assert idx.tolist() == dans.tolist()
    lit = conditioning.PULSES * P.steps(conditioning.PULSE_MS)
    assert (g > 0).sum(axis=1).tolist() == [lit, lit]
    assert g.max() == 4.0


def test_a_trial_splits_into_segments_that_keep_every_pulse_and_count_it_once(
    fan_in: Callable,
) -> None:
    """`within` moves each pulse to the segment that holds it whole; `dan` sums the pieces."""
    cue, head = conditioning.CUE_AT_MS, conditioning.duration()
    cells = np.array([0, 1], np.int32)
    stimuli = [conditioning.commanded(cells, 20.0, cue),
               *conditioning.pulses(cells, cue + conditioning.FORWARD_MS, P),
               *conditioning.pulses(cells, cue + 13000.0, P)]  # fmt: skip
    first, second = conditioning.within(stimuli, 0.0, head), conditioning.within(stimuli, head, 1e5)
    assert len(first) + len(second) == len(stimuli)  # no pulse is lost between the segments
    assert len(first) == 1 + conditioning.PULSES  # the cue and the whole forward train
    assert min(s.t0_ms for s in first) == cue
    assert min(s.t0_ms for s in second) == 13000.0 - head + conditioning.CUE_AT_MS
    with pytest.raises(ValueError, match="crosses the segment boundary"):
        conditioning.within([conditioning.commanded(cells, 20.0, cue)], 0.0, cue + 1.0)
    # Two records of one trial: every pulse counted once, and never more than the window holds.
    c = fan_in([1, 1])
    force = [lif.Stimulus(cells, P.force_rate(), t, t + P.dt) for t in (cue + 200.0, cue + 700.0)]
    s = lif.run(c, P, cue + conditioning.WINDOW_MS, stimuli=force, seed=0)
    got = conditioning.dan([s, s], cells, cue + conditioning.FORWARD_MS, cue)
    assert got["pulse1"] == got["pulse2"] == 2.0  # one spike per cell, summed over two records
    assert got["pulse3"] == got["pulse4"] == 0.0
    assert got["dan_outside"] == 0  # every counted spike sits inside a pulse window


def test_charge_on_a_fan_in_cell_equals_the_closed_form(fan_in: Callable) -> None:
    c = fan_in([400])
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    t0 = (DELIVERED + 1) * P.dt
    s = lif.run(c, P, t0 + conditioning.WINDOW_MS, stimuli=[force], probe=[1])
    got = conditioning.mbon(s, 0, 1, t0, 0.0, P)
    ge0, ag = 400 * P.gain * lif.G_SYN, np.exp(-P.dt / P.tau_s)
    n = P.steps(conditioning.WINDOW_MS)
    total = ge0 * ag * (1 - ag**n) / (1 - ag)  # the probe reads after each step's decay
    assert abs(got["charge_pc"] - total * (lif.E_E - conditioning.HOLD_MV) * P.dt / 1000) < 1e-9
    # no inhibition: the mixed read is the excitatory one, to the sum's last bits
    assert abs(got["clamp_pc"] - got["charge_pc"]) < 1e-12
    assert abs(got["peak_pa"] - ge0 * ag * (lif.E_E - conditioning.HOLD_MV)) < 1e-9
    assert got["spikes"] == steps_of(s, 1).size  # every crossing is inside the window
    tonic = replace(s, t_ms=np.array([t0 - 1, t0 + 1]), neuron=np.array([1, 1], np.int32))
    read = conditioning.mbon(tonic, 0, 1, t0, 0.0, P)
    assert read["spikes"] == 0 and read["spikes_raw"] == 1  # tonic spikes cannot cancel a gate
    with pytest.raises(ValueError, match="outside the trial"):
        conditioning.mbon(s, 0, 1, t0 + P.dt, 0.0, P)  # one step past the trace, never truncated
