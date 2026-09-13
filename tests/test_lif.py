"""The numba kernel against Brian2 (Shiu equations, method 'linear') and against closed forms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import brian2 as b2
import numpy as np
import pytest

import lif
import parallel

if TYPE_CHECKING:
    from collections.abc import Callable

    import connectome

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
P = lif.Params(gain=0.55)
FORCE_EVERY_STEP = 1000 / P.dt  # Hz at which the per-step forcing probability is exactly 1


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
def test_single_impulse_matches_closed_form(weight: int, fan_in: Callable) -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)  # step 100 only
    s = lif.run(fan_in([weight]), P, 100.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == [100]
    delivered = 100 + P.steps(P.delay)  # increment lands at this step, integrates from the next
    t_cross = alpha_crossing_ms(weight * P.gain * P.w_syn)
    if t_cross is None:
        assert steps_of(s, 1).size == 0
    else:
        assert abs(steps_of(s, 1)[0] - (delivered + int(t_cross / P.dt) + 1)) <= 1


@pytest.mark.parametrize("inh_ratio", [0.5, 1.0, 2.0])  # net 500, 400, 200: only 2.0 stays under
def test_inh_ratio_scales_inhibitory_weights_only(inh_ratio: float, fan_in: Callable) -> None:
    p = lif.Params(gain=P.gain, inh_ratio=inh_ratio)
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = lif.run(fan_in([600, -200]), p, 100.0, stimuli=[force])
    t_cross = alpha_crossing_ms((600 - 200 * inh_ratio) * P.gain * P.w_syn)
    if t_cross is None:
        assert steps_of(s, 2).size == 0
    else:
        assert abs(steps_of(s, 2)[0] - (100 + P.steps(P.delay) + int(t_cross / P.dt) + 1)) <= 1


def test_per_ms_rate_array_forces_the_named_milliseconds_only(fan_in: Callable) -> None:
    rate = np.array([0, FORCE_EVERY_STEP, 0, FORCE_EVERY_STEP])
    s = lif.run(fan_in([1]), P, 10.0, stimuli=[lif.Stimulus(np.array([0]), rate, 3.0, 7.0)])
    assert steps_of(s, 0).tolist() == [*range(40, 50), *range(60, 70)]


def test_raster_scales_each_neurons_rate_by_its_scale() -> None:
    """Scale 1 forces every step, 0 none, 0.5 about half; the raster feeds both kernels."""
    s = lif.Stimulus(np.array([0, 1, 2]), FORCE_EVERY_STEP, 0.0, 100.0, np.array([1.0, 0.5, 0.0]))
    _, nrn, stimulated = lif._raster(3, [s], 1000, P.dt, seed=0)
    counts = np.bincount(nrn, minlength=3)
    assert counts[0] == 1000
    assert 400 < counts[1] < 600
    assert counts[2] == 0
    assert stimulated.tolist() == [True, True, True]


def test_refractory_sets_the_interspike_interval(fan_in: Callable) -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 0.0, 10.0)
    s = lif.run(fan_in([5000]), P, 50.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == list(range(100))  # stimulated: no refractory period
    isi = np.diff(steps_of(s, 1))
    assert isi.size > 3
    # Inputs are dropped while frozen, the first accepted one lands after that step's
    # integration, and 5000 synapses need two increments to cross: R + 2 steps between spikes.
    assert (isi == P.steps(P.refractory) + 2).all()


@pytest.mark.parametrize("refractory_input", ["drop", "accumulate"])
def test_input_during_refractory_follows_the_rule(refractory_input: str, fan_in: Callable) -> None:
    """A second impulse lands mid-refractory: lost under drop, decayed-then-integrated otherwise."""
    p = lif.Params(gain=P.gain, refractory_input=refractory_input)
    first, second = 100, 150  # forced steps of neuron 0; the second lands during 1's refractory
    force = [
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, first * p.dt, (first + 1) * p.dt),
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, second * p.dt, (second + 1) * p.dt),
    ]
    s = lif.run(fan_in([400]), p, 100.0, stimuli=force)
    spikes = steps_of(s, 1)
    delivered = second + p.steps(p.delay)
    last_frozen = spikes[0] + p.steps(p.refractory) - 1
    assert spikes[0] < delivered <= last_frozen
    if refractory_input == "drop":
        assert spikes.size == 1
    else:
        # g decays once per frozen step after delivery, then v starts from reset with that g.
        g0 = 400 * p.gain * p.w_syn * np.exp(-p.dt / p.tau_s) ** (last_frozen - delivered)
        expected = last_frozen + int(alpha_crossing_ms(g0) / p.dt) + 1
        assert spikes.size == 2
        assert abs(spikes[1] - expected) <= 1


def crossing_step(force_step: int, g0: float) -> int | None:
    """Step at which one impulse of g0 forced at `force_step` fires the target, or None."""
    t_cross = alpha_crossing_ms(g0)
    return None if t_cross is None else force_step + P.steps(P.delay) + int(t_cross / P.dt) + 1


@pytest.mark.parametrize("size_power", [0.0, 0.5, 1.0])
def test_size_power_scales_weights_by_the_targets_input_synapses(
    size_power: float, fan_in: Callable
) -> None:
    """Neuron 2 has 800 input synapses; 600 - 200 net is scaled by (350 / 800) ** size_power."""
    c = fan_in([600, -200])
    p = lif.Params(gain=P.gain, size_power=size_power)
    assert lif.scale(c, p).tolist() == [1.0, 1.0, (lif.SIZE_REF / 800) ** size_power]
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = lif.run(c, p, 100.0, stimuli=[force])
    want = crossing_step(100, 400 * (lif.SIZE_REF / 800) ** size_power * P.gain * P.w_syn)
    got = steps_of(s, 2)
    assert (got.size == 0) if want is None else abs(got[0] - want) <= 1


@pytest.mark.parametrize("release", [0.1, 0.5])  # a second impulse at 0.9x crosses, at 0.6x not
def test_release_depletes_the_spike_and_tau_rec_recovers_it(
    release: float, fan_in: Callable
) -> None:
    p = lif.Params(gain=P.gain, release=release, tau_rec=500.0)
    first, gap = 100, 1000
    force = [
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, k * p.dt, (k + 1) * p.dt)
        for k in (first, first + gap)
    ]
    s = lif.run(fan_in([400]), p, 250.0, stimuli=force)
    spikes = steps_of(s, 1).tolist()
    # The first spike carries x = 1; after it x = 1 - release, recovering `gap` steps.
    recovered = 1 - release * np.exp(-p.dt / p.tau_rec) ** gap
    want = [crossing_step(first, 400 * P.gain * P.w_syn)]
    second = crossing_step(first + gap, 400 * recovered * P.gain * P.w_syn)
    if second is not None:
        want.append(second)
    assert len(spikes) == len(want)
    assert all(abs(a - b) <= 1 for a, b in zip(spikes, want, strict=True))


@pytest.mark.parametrize(
    ("nt", "modulatory"), [("dopamine", 0.5), ("dopamine", 0.8), ("acetylcholine", 0.5)]
)
def test_modulatory_scales_spikes_from_modulator_neurons_only(
    nt: str, modulatory: float, fan_in: Callable
) -> None:
    c = fan_in([400], nt=[nt, "acetylcholine"])
    p = lif.Params(gain=P.gain, modulatory=modulatory)
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = lif.run(c, p, 100.0, stimuli=[force])
    factor = modulatory if nt == "dopamine" else 1.0
    want = crossing_step(100, 400 * factor * P.gain * P.w_syn)
    got = steps_of(s, 1)
    assert (got.size == 0) if want is None else abs(got[0] - want) <= 1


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


def test_kernel_matches_brian2_on_sugar_subgraph(sub5k: connectome.Connectome) -> None:
    """Spike for spike through the baseline and the trial; the sugar GRNs' spontaneous rate
    puts forced spikes in the baseline, so it is not a silent second."""
    duration = 300.0
    c = sub5k
    assert c.n <= 5000
    stimuli = [lif.Stimulus(c.select(SUGAR), 100.0, 20.0, duration)]
    ours = lif.run(c, P, duration, stimuli=stimuli, seed=1)
    forced, total = lif.forced(c, stimuli, duration)
    raster = lif._raster(c.n, forced, P.steps(total), P.dt, seed=1)
    ref_i, ref_step = brian2_steps(c, total, *raster)
    our_step = np.rint((ours.t_ms + lif.BASELINE_MS) / P.dt).astype(int)
    assert (ours.t_ms < 0).sum() > 50, "the baseline forces the GRNs at their spontaneous rate"
    assert ours.neuron.size > 2000, "the subgraph must actually propagate activity"
    assert (
        np.bincount(ours.neuron, minlength=c.n).tolist()
        == np.bincount(ref_i, minlength=c.n).tolist()
    )
    ours_sorted = our_step[np.lexsort((our_step, ours.neuron))]
    ref_sorted = ref_step[np.lexsort((ref_step, ref_i))]
    assert np.abs(ours_sorted - ref_sorted).max() <= 1


def test_membrane_is_the_alpha_closed_form(fan_in: Callable) -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = lif.run(fan_in([200]), P, 100.0, stimuli=[force])
    v = lif.membrane(fan_in([200]), P, s, 1, P.steps(100.0))
    delivered = 100 + P.steps(P.delay)
    am, ag = np.exp(-P.dt / P.tau_m), np.exp(-P.dt / P.tau_s)
    m = np.arange(1, P.steps(100.0) - delivered)
    k = 200 * P.gain * P.w_syn * P.tau_s / (P.tau_m - P.tau_s)
    assert (v[: delivered + 1] == P.v_rest).all()
    assert np.allclose(v[delivered + m], P.v_rest + k * (am**m - ag**m))


@pytest.mark.parametrize(
    "p",
    [P, lif.Params(gain=P.gain, refractory_input="accumulate", release=0.1, tau_rec=100.0)],
)
def test_membrane_replays_every_recorded_spike(sub5k: connectome.Connectome, p: lif.Params) -> None:
    """The replayed voltage crosses threshold exactly at the record's spikes, and nowhere else."""
    c, duration = sub5k, 300.0
    sugar = c.select(SUGAR)
    s = lif.run(c, p, duration, stimuli=[lif.Stimulus(sugar, 100.0, 20.0, duration)], seed=1)
    counts = np.bincount(s.neuron, minlength=c.n)
    counts[sugar] = 0
    busiest, silent = np.argsort(-counts)[:5], np.flatnonzero(counts == 0)[:2]
    assert counts[busiest[-1]] >= 5
    for i in (*busiest, *silent):
        v = lif.membrane(c, p, s, int(i), p.steps(duration))
        assert np.flatnonzero(v > p.v_th).tolist() == steps_of(s, i).tolist()
    forced = int(sugar[0])  # a stimulated cell: every crossing is recorded, the rest are forced
    v = lif.membrane(c, p, s, forced, p.steps(duration), stimulated=True)
    assert set(np.flatnonzero(v > p.v_th)) <= set(steps_of(s, forced))


def test_run_many_matches_sequential_runs_spike_for_spike(
    sub5k: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dispatcher, either backend, in f64 on the GPU: order, per-graph grouping, chunking."""
    monkeypatch.setattr(parallel, "PRECISION", "f64")
    monkeypatch.setattr(parallel.gpu, "MAX_RUNS", 4)  # more jobs than a batch, to force chunking
    c = sub5k
    sugar = c.select(SUGAR)
    quiet = c.silenced(sugar[:10])  # shares ptr and post with c, so two graphs share two blocks
    sweet = lif.Stimulus(sugar, 100.0, 20.0, 200.0)
    jobs = [
        lif.Job(c, P, 200.0, [sweet], 1),
        lif.Job(quiet, P, 200.0, [sweet], 1),
        lif.Job(c, P, 100.0, [], 0),
        lif.Job(c, lif.Params(gain=P.gain, refractory_input="accumulate"), 200.0, [sweet], 2),
        lif.Job(quiet, P, 150.0, [sweet], 3),
        lif.Job(c, P, 200.0, [sweet], 4),
    ]
    pooled = parallel.run_many(jobs)
    for job, got in zip(jobs, pooled, strict=True):
        want = lif.run(job.c, job.p, job.duration_ms, stimuli=job.stimuli, seed=job.seed)
        assert isinstance(got, lif.Spikes)
        assert got.n == want.n
        order, want_order = np.lexsort((got.neuron, got.t_ms)), np.lexsort((want.neuron, want.t_ms))
        assert (got.t_ms[order] == want.t_ms[want_order]).all()
        assert (got.neuron[order] == want.neuron[want_order]).all()
    assert pooled[0].neuron.size > 2000
    assert pooled[0].neuron.size != pooled[1].neuron.size
