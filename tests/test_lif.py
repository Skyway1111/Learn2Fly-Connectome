"""The numba kernel against Brian2 and against the step's own recurrence on small chains."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import brian2 as b2
import numpy as np
import pandas as pd
import pytest

import connectome
import lif
import parallel

if TYPE_CHECKING:
    from collections.abc import Callable

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
# size_power 0 puts every test cell at the GF's input resistance, so a chain's numbers are
# readable; the rule itself is pinned by test_resistance_rule.
P = lif.Params(gain=0.55, size_power=0.0)
FORCE_EVERY_STEP = (
    1000 / P.dt
)  # Hz at which the per-step forcing probability is exactly 1
DELIVERED = 100 + P.steps(P.delay)  # an impulse forced at step 100 lands at this step


def steps_of(spikes: lif.Spikes, neuron: int) -> np.ndarray:
    return np.rint(spikes.t_ms[spikes.neuron == neuron] / P.dt).astype(int)


def euler(
    v: float, ge: float, gi: float, p: lif.Params, r: float, tau_m: float
) -> float:  # noqa: PLR0913 - the step
    """One exponential-Euler step of v with the conductances frozen, the kernel's expression."""
    total = r * (ge + gi)
    v_inf = (p.v_rest + r * (ge * lif.E_E + gi * lif.E_I)) / (1 + total)
    return v_inf + (v - v_inf) * np.exp(-p.dt / tau_m) * np.exp(-p.dt / tau_m * total)


def response(  # noqa: PLR0913 - the impulse, the cell and where it starts
    ge0: float, gi0: float, p: lif.Params, r: float, steps: int, v0: float | None = None
) -> tuple[np.ndarray, int | None]:
    """v per step after an impulse (ge0, gi0) into a cell at v0, and the step it crosses at."""
    v, ge, gi, ag = p.v_rest if v0 is None else v0, ge0, gi0, np.exp(-p.dt / p.tau_s)
    out = []
    for t in range(steps):
        v = euler(v, ge, gi, p, r, p.tau_m)
        ge, gi = ge * ag, gi * ag
        out.append(v)
        if v > p.v_th:
            return np.array(out), t
    return np.array(out), None


def probe_after(
    c: connectome.Connectome, p: lif.Params, target: int, force: list
) -> lif.Spikes:
    return lif.run(c, p, 100.0, stimuli=force, probe=[target])


@pytest.mark.parametrize(
    "weight", [100, 400]
)  # 100 peaks below threshold, 400 crosses it
def test_single_impulse_follows_the_recurrence(weight: int, fan_in: Callable) -> None:
    c = fan_in([weight])
    force = lif.Stimulus(
        np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt
    )  # step 100 only
    s = probe_after(c, P, 1, [force])
    assert steps_of(s, 0).tolist() == [100]
    r = lif.resistance(c, P)[1]
    want, cross = response(weight * P.gain * lif.G_SYN, 0.0, P, r, 300)
    got = s.v[0]
    assert (
        got[: DELIVERED + 1] == P.v_rest
    ).all()  # the increment integrates from the next step
    assert np.allclose(got[DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9)
    if cross is None:
        assert steps_of(s, 1).size == 0
    else:
        assert steps_of(s, 1).tolist() == [DELIVERED + 1 + cross]


@pytest.mark.parametrize("inh_ratio", [0.5, 1.0, 4.0])
def test_inh_ratio_scales_the_inhibitory_conductance_only(
    inh_ratio: float, fan_in: Callable
) -> None:
    p = lif.Params(gain=P.gain, size_power=0.0, inh_ratio=inh_ratio)
    c = fan_in([600, -200])
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(c, p, 2, [force])
    r = lif.resistance(c, p)[2]
    ge0, gi0 = 600 * p.gain * lif.G_SYN, 200 * inh_ratio * p.gain * lif.G_SYN
    want, cross = response(ge0, gi0, p, r, 300)
    assert np.allclose(
        s.v[0][DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9
    )
    got = steps_of(s, 2)
    assert (got.size == 0) if cross is None else got[0] == DELIVERED + 1 + cross


def test_per_ms_rate_array_forces_the_named_milliseconds_only(fan_in: Callable) -> None:
    rate = np.array([0, FORCE_EVERY_STEP, 0, FORCE_EVERY_STEP])
    s = lif.run(
        fan_in([1]), P, 10.0, stimuli=[lif.Stimulus(np.array([0]), rate, 3.0, 7.0)]
    )
    assert steps_of(s, 0).tolist() == [*range(40, 50), *range(60, 70)]


def test_raster_scales_each_neurons_rate_by_its_scale_and_drops_duplicates() -> None:
    """Scale 1 forces every step, 0 none, 0.5 about half; two stimuli force once per step."""
    s = lif.Stimulus(
        np.array([0, 1, 2]), FORCE_EVERY_STEP, 0.0, 100.0, np.array([1.0, 0.5, 0.0])
    )
    _, nrn, stimulated = lif._raster(3, [s], 1000, P.dt, seed=0)
    counts = np.bincount(nrn, minlength=3)
    assert counts[0] == 1000
    assert 400 < counts[1] < 600
    assert counts[2] == 0
    assert stimulated.tolist() == [True, True, True]
    ptr, nrn, _ = lif._raster(3, [s, s], 1000, P.dt, seed=0)
    assert np.bincount(nrn, minlength=3)[0] == 1000
    assert ptr[-1] == nrn.size


def test_refractory_sets_the_interspike_interval(fan_in: Callable) -> None:
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 0.0, 10.0)
    s = lif.run(fan_in([5000]), P, 50.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == list(
        range(100)
    )  # stimulated: no refractory period
    isi = np.diff(steps_of(s, 1))
    assert isi.size > 3
    assert (isi == isi[0]).all()
    assert (
        isi[0] >= P.steps(P.refractory) + 1
    )  # frozen R - 1 steps, then at least one to cross


@pytest.mark.parametrize("refractory_input", ["drop", "accumulate"])
def test_input_during_refractory_follows_the_rule(
    refractory_input: str, fan_in: Callable
) -> None:
    """A second impulse lands mid-refractory: lost under drop, decayed-then-integrated otherwise."""
    p = lif.Params(gain=P.gain, size_power=0.0, refractory_input=refractory_input)
    first, second = (
        100,
        130,
    )  # forced steps of neuron 0; the second lands during 1's refractory
    force = [
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, first * p.dt, (first + 1) * p.dt),
        lif.Stimulus(
            np.array([0]), FORCE_EVERY_STEP, second * p.dt, (second + 1) * p.dt
        ),
    ]
    s = probe_after(fan_in([400]), p, 1, force)
    spikes = steps_of(s, 1)
    delivered = second + p.steps(p.delay)
    last_frozen = spikes[0] + p.steps(p.refractory) - 1
    assert spikes[0] < delivered <= last_frozen
    if refractory_input == "drop":
        assert spikes.size == 1
    else:
        # ge decays once per frozen step after delivery, then v starts from reset with that ge.
        g0 = (
            400
            * p.gain
            * lif.G_SYN
            * np.exp(-p.dt / p.tau_s) ** (last_frozen - delivered)
        )
        want, cross = response(g0, 0.0, p, lif.resistance(fan_in([400]), p)[1], 300)
        assert np.allclose(
            s.v[0][last_frozen + 1 : last_frozen + 1 + want.size], want, atol=1e-9
        )
        assert spikes.size == 2
        assert spikes[1] == last_frozen + 1 + cross


@pytest.mark.parametrize("size_power", [0.0, 0.5, 1.0])
def test_resistance_rule(size_power: float, fan_in: Callable) -> None:
    """Neuron 2 has 800 input synapses: R_REF (SIZE_REF / 800) ** size_power; sources R_REF."""
    c = fan_in([600, -200])
    p = lif.Params(gain=P.gain, size_power=size_power)
    r = lif.resistance(c, p)
    assert r.tolist() == [
        lif.R_REF,
        lif.R_REF,
        lif.R_REF * (lif.SIZE_REF / 800) ** size_power,
    ]
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(c, p, 2, [force])
    want, _ = response(600 * p.gain * lif.G_SYN, 200 * p.gain * lif.G_SYN, p, r[2], 100)
    assert np.allclose(
        s.v[0][DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9
    )


def test_resistance_fit_reads_the_recorded_families(
    full: connectome.Connectome,
) -> None:
    power, r2, lines = lif.resistance_fit(full)
    assert len(lines) == len(lif.R_IN)
    assert 0.5 < power < 1.5
    assert 0.5 < r2 < 1.0


@pytest.mark.parametrize("release", [0.1, 0.5])
def test_release_depletes_the_spike_and_tau_rec_recovers_it(
    release: float, fan_in: Callable
) -> None:
    p = lif.Params(gain=P.gain, size_power=0.0, release=release, tau_rec=500.0)
    first, gap = (
        100,
        2000,
    )  # 200 ms apart: the first EPSP is gone, the resource is not back
    force = [
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, k * p.dt, (k + 1) * p.dt)
        for k in (first, first + gap)
    ]
    c = fan_in([200])
    s = lif.run(c, p, 400.0, stimuli=force, probe=[1])
    # The first spike carries x = 1; after it x = 1 - release, recovering `gap` steps.
    recovered = 1 - release * np.exp(-p.dt / p.tau_rec) ** gap
    r = lif.resistance(c, p)[1]
    for at, x in ((first, 1.0), (first + gap, recovered)):
        landed = at + p.steps(p.delay) + 1
        want, _ = response(
            200 * x * p.gain * lif.G_SYN, 0.0, p, r, 300, s.v[0][landed - 1]
        )
        assert np.allclose(s.v[0][landed : landed + 300], want, atol=1e-9)


@pytest.mark.parametrize("nt", ["dopamine", "acetylcholine"])
def test_modulatory_spikes_land_in_m_not_on_the_membrane(
    nt: str, fan_in: Callable
) -> None:
    c = fan_in([400], nt=[nt, "acetylcholine"])
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(c, P, 1, [force])
    if nt == "dopamine":
        assert (s.v[0] == P.v_rest).all()
        assert steps_of(s, 1).size == 0
    else:
        assert s.v[0].max() > P.v_rest + 1


def test_a_graded_cell_never_spikes_and_drives_its_targets_once_per_block() -> None:
    """0 -> APL -> 2: APL passes threshold with no spike and drives 2 once per delay block."""
    neurons = pd.DataFrame(
        {"bodyId": [0, 1, 2], "type": ["a", "APL", "c"], "nt": ["acetylcholine"] * 3}
    )
    ptr, post, weight = (
        np.array([0, 1, 2, 2]),
        np.array([1, 2], np.int32),
        np.array([2000, 1]),
    )
    c = connectome.Connectome(ptr, post, weight.astype(np.float32), neurons)
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 12.0)
    s = lif.run(c, P, 100.0, stimuli=[force], probe=[1, 2])
    apl, target = s.v
    assert apl.max() > P.v_th
    assert steps_of(s, 1).size == 0
    assert steps_of(s, 2).size == 0
    assert target.max() > P.v_rest + 0.2  # one synapse at the factor, every 1.8 ms
    assert (target[: DELIVERED + 1] == P.v_rest).all()


def brian2_steps(  # noqa: PLR0913 - the graph, its forced raster and the per-neuron constants
    c: connectome.Connectome,
    duration_ms: float,
    force_ptr: np.ndarray,
    force_nrn: np.ndarray,
    stimulated: np.ndarray,
    rules: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """The conductance LIF in Brian2 on exponential Euler, the forced raster in the threshold."""
    # Modulatory senders make no synapse here: their events land in m, which nothing reads.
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
    dv/dt = (v_rest - v + r * (ge * (e_e - v) + gi * (e_i - v))) / tau_m : volt (unless refractory)
    dge/dt = -ge / tau_s : 1 (unless refractory)
    dgi/dt = -gi / tau_s : 1 (unless refractory)
    r : 1 (constant)
    tau_m : second (constant)
    v_th : volt (constant)
    rfc : second (constant)
    sidx : integer (constant)
    """
    group = b2.NeuronGroup(
        c.n, eqs, threshold="v > v_th or stim(t, sidx) > 0.5", reset="v = v_reset; ge = 0; gi = 0",
        refractory="rfc", method="exponential_euler",
        namespace={
            "v_rest": P.v_rest * b2.mV, "v_reset": P.v_reset * b2.mV, "e_e": lif.E_E * b2.mV,
            "e_i": lif.E_I * b2.mV, "tau_s": P.tau_s * b2.ms, "stim": stim,
        },
    )  # fmt: skip
    group.v = P.v_rest * b2.mV
    group.r = rules["r"]
    group.tau_m = P.dt / rules["dt_tau"] * b2.ms
    group.v_th = rules["v_th"] * b2.mV
    group.rfc = np.where(stimulated, 0.0, P.refractory) * b2.ms
    group.sidx = col
    pre, g = c.pre, lif.conductances(c, P)
    keep = ~c.modulatory[pre]
    exc, inh = keep & (g > 0), keep & (g < 0)
    s_e = b2.Synapses(group, group, "w : 1", on_pre="ge += w", delay=P.delay * b2.ms)
    s_e.connect(i=pre[exc], j=c.post[exc])
    s_e.w = g[exc]
    s_i = b2.Synapses(group, group, "w : 1", on_pre="gi += w", delay=P.delay * b2.ms)
    s_i.connect(i=pre[inh], j=c.post[inh])
    s_i.w = -g[inh]
    mon = b2.SpikeMonitor(group)
    b2.run(duration_ms * b2.ms)
    return np.asarray(mon.i), np.rint(np.asarray(mon.t / b2.ms) / P.dt).astype(int)


def test_kernel_matches_brian2_on_sugar_subgraph(
    sub5k: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spike for spike through the baseline and the trial, per-family constants on."""
    # Depression and graded cells are off: Brian2 here has neither; the chain tests pin them.
    monkeypatch.setattr(lif, "DEPRESSION", {})
    monkeypatch.setattr(lif, "GRADED", {})
    duration = 300.0
    c = sub5k
    assert c.n <= 5000
    stimuli = [lif.Stimulus(c.select(SUGAR), 100.0, 20.0, duration)]
    ours = lif.run(c, P, duration, stimuli=stimuli, seed=1)
    forced, total = lif.forced(c, stimuli, duration)
    raster = lif._raster(c.n, forced, P.steps(total), P.dt, seed=1)
    ref_i, ref_step = brian2_steps(c, total, *raster, lif.rules(c, P))
    our_step = np.rint((ours.t_ms + lif.BASELINE_MS) / P.dt).astype(int)
    assert (ours.t_ms < 0).sum() > 50, (
        "the baseline forces the GRNs at their spontaneous rate"
    )
    assert ours.neuron.size > 2000, "the subgraph must actually propagate activity"
    assert (
        np.bincount(ours.neuron, minlength=c.n).tolist()
        == np.bincount(ref_i, minlength=c.n).tolist()
    )
    ours_sorted = our_step[np.lexsort((our_step, ours.neuron))]
    ref_sorted = ref_step[np.lexsort((ref_step, ref_i))]
    assert np.abs(ours_sorted - ref_sorted).max() <= 1


def test_run_many_matches_sequential_runs_spike_for_spike(
    sub5k: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dispatcher in f64 on the GPU: order, per-graph grouping, chunking, probes."""
    monkeypatch.setattr(parallel, "PRECISION", "f64")
    monkeypatch.setattr(
        parallel.gpu, "MAX_RUNS", 4
    )  # more jobs than a batch, to force chunking
    c = sub5k
    sugar = c.select(SUGAR)
    quiet = c.silenced(
        sugar[:10]
    )  # shares ptr and post with c, so two graphs share two blocks
    sweet = lif.Stimulus(sugar, 100.0, 20.0, 200.0)
    busy = int(
        np.argsort(-np.bincount(lif.run(c, P, 200.0, stimuli=[sweet], seed=1).neuron))[
            0
        ]
    )
    jobs = [
        lif.Job(c, P, 200.0, [sweet], 1, probe=[busy]),
        lif.Job(quiet, P, 200.0, [sweet], 1),
        lif.Job(c, P, 100.0, [], 0),
        lif.Job(
            c, replace(P, gain=0.05, refractory_input="accumulate"), 200.0, [sweet], 2
        ),
        lif.Job(quiet, P, 150.0, [sweet], 3, probe=[busy, int(sugar[0])]),
        lif.Job(c, P, 200.0, [sweet], 4),
    ]
    pooled = parallel.run_many(jobs)
    for job, got in zip(jobs, pooled, strict=True):
        want = lif.run(
            job.c,
            job.p,
            job.duration_ms,
            stimuli=job.stimuli,
            seed=job.seed,
            probe=job.probe,
        )
        assert isinstance(got, lif.Spikes)
        assert got.n == want.n
        order, want_order = (
            np.lexsort((got.neuron, got.t_ms)),
            np.lexsort((want.neuron, want.t_ms)),
        )
        assert (got.t_ms[order] == want.t_ms[want_order]).all()
        assert (got.neuron[order] == want.neuron[want_order]).all()
        if job.probe:
            assert got.v.shape == (len(job.probe), job.p.steps(job.duration_ms))
            assert np.allclose(got.v, want.v, atol=1e-9)
    assert pooled[0].neuron.size > 2000
    assert pooled[0].neuron.size != pooled[1].neuron.size
