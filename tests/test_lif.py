"""The numba kernel against Brian2 (Shiu equations, method 'linear') and against closed forms."""

from __future__ import annotations

import brian2 as b2
import numpy as np
import pandas as pd
import pytest

import connectome
import lif

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
P = lif.Params(gain=0.55)
FORCE_EVERY_STEP = 1000 / P.dt  # Hz at which the per-step forcing probability is exactly 1


def chain(weight: float) -> connectome.Connectome:
    """Two neurons, one edge 0 -> 1 of `weight` synapses."""
    neurons = pd.DataFrame(
        {"bodyId": [0, 1], "type": ["a", "b"], "consensus_nt": ["acetylcholine"] * 2}
    )
    return connectome.Connectome(
        np.array([0, 1, 1]), np.array([1], np.int32), np.array([weight], np.float32), neurons
    )


def steps_of(spikes: lif.Spikes, neuron: int) -> np.ndarray:
    return np.rint(spikes.t_ms[spikes.neuron == neuron] / P.dt).astype(int)


def alpha_crossing_ms(g0: float) -> float | None:
    """Time at which v_rest + g0 * tau_s/(tau_m-tau_s) * (e^-t/tau_m - e^-t/tau_s) crosses v_th."""
    k = P.tau_s / (P.tau_m - P.tau_s)
    t = np.arange(0, 5 * P.tau_m, 1e-4)
    over = np.flatnonzero(
        g0 * k * (np.exp(-t / P.tau_m) - np.exp(-t / P.tau_s)) > P.v_th - P.v_rest
    )
    return None if over.size == 0 else float(t[over[0]])


@pytest.mark.parametrize("weight", [200, 400])  # 200 peaks below threshold, 400 crosses it
def test_single_impulse_matches_closed_form(weight: int) -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)  # step 100 only
    s = lif.run(chain(weight), P, 100.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == [100]
    delivered = 100 + P.steps(P.delay)  # increment lands at this step, integrates from the next
    t_cross = alpha_crossing_ms(weight * P.gain * P.w_syn)
    if t_cross is None:
        assert steps_of(s, 1).size == 0
    else:
        assert abs(steps_of(s, 1)[0] - (delivered + int(t_cross / P.dt) + 1)) <= 1


def test_refractory_sets_the_interspike_interval() -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 0.0, 10.0)
    s = lif.run(chain(5000), P, 50.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == list(range(100))  # stimulated: no refractory period
    isi = np.diff(steps_of(s, 1))
    assert isi.size > 3
    # Inputs are dropped while frozen, the first accepted one lands after that step's
    # integration, and 5000 synapses need two increments to cross: R + 2 steps between spikes.
    assert (isi == P.steps(P.refractory) + 2).all()


def sugar_neighbourhood(c: connectome.Connectome, size: int) -> np.ndarray:
    """Sugar GRNs plus the neurons they and their strongest targets synapse onto most."""

    def received(src: np.ndarray) -> np.ndarray:
        total = np.zeros(c.n)
        for i in src:
            e = slice(c.ptr[i], c.ptr[i + 1])
            np.add.at(total, c.post[e], np.abs(c.weight[e]))
        return total

    sugar = c.select(SUGAR)
    first = received(sugar)
    second = received(np.argsort(-first)[:1500])
    score = first + second / second.max()
    score[sugar] = np.inf
    return np.argsort(-score)[:size]


def brian2_steps(
    c: connectome.Connectome,
    duration_ms: float,
    force_ptr: np.ndarray,
    force_nrn: np.ndarray,
    stimulated: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shiu's model in Brian2, with the forced raster injected through the threshold condition."""
    b2.prefs.codegen.target = "numpy"
    b2.start_scope()
    b2.defaultclock.dt = P.dt * b2.ms
    steps = P.steps(duration_ms)
    col = np.zeros(c.n, int)
    col[stimulated] = np.arange(1, stimulated.sum() + 1)
    raster = np.zeros((steps, stimulated.sum() + 1))
    raster[np.repeat(np.arange(steps), np.diff(force_ptr)), col[force_nrn]] = 1.0
    stim = b2.TimedArray(raster, dt=P.dt * b2.ms)
    eqs = """
    dv/dt = (v_rest - v + g) / tau_m : volt (unless refractory)
    dg/dt = -g / tau_s : volt (unless refractory)
    rfc : second (constant)
    sidx : integer (constant)
    """
    group = b2.NeuronGroup(
        c.n,
        eqs,
        threshold="v > v_th or stim(t, sidx) > 0.5",
        reset="v = v_reset; g = 0 * mV",
        refractory="rfc",
        method="linear",
        namespace={
            "v_rest": P.v_rest * b2.mV,
            "v_th": P.v_th * b2.mV,
            "v_reset": P.v_reset * b2.mV,
            "tau_m": P.tau_m * b2.ms,
            "tau_s": P.tau_s * b2.ms,
            "stim": stim,
        },
    )
    group.v = P.v_rest * b2.mV
    group.g = 0 * b2.mV
    group.rfc = np.where(stimulated, 0.0, P.refractory) * b2.ms
    group.sidx = col
    syn = b2.Synapses(group, group, "w : volt", on_pre="g += w", delay=P.delay * b2.ms)
    syn.connect(i=c.pre, j=c.post)
    syn.w = (c.weight * (P.gain * P.w_syn)) * b2.mV
    mon = b2.SpikeMonitor(group)
    b2.run(duration_ms * b2.ms)
    return np.asarray(mon.i), np.rint(np.asarray(mon.t / b2.ms) / P.dt).astype(int)


def test_kernel_matches_brian2_on_sugar_subgraph() -> None:
    duration = 300.0
    full = connectome.load()
    c = full.subgraph(sugar_neighbourhood(full, 5000))
    assert c.n <= 5000
    stimuli = [lif.Stimulus(c.select(SUGAR), 100.0, 20.0, duration)]
    ours = lif.run(c, P, duration, stimuli=stimuli, seed=1)
    raster = lif._raster(c.n, stimuli, P.steps(duration), P.dt, seed=1)
    ref_i, ref_step = brian2_steps(c, duration, *raster)
    our_step = np.rint(ours.t_ms / P.dt).astype(int)
    assert ours.neuron.size > 2000, "the subgraph must actually propagate activity"
    assert (
        np.bincount(ours.neuron, minlength=c.n).tolist()
        == np.bincount(ref_i, minlength=c.n).tolist()
    )
    ours_sorted = our_step[np.lexsort((our_step, ours.neuron))]
    ref_sorted = ref_step[np.lexsort((ref_step, ref_i))]
    assert np.abs(ours_sorted - ref_sorted).max() <= 1
