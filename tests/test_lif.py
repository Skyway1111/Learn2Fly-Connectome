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
from tests.conftest import TEST_R, TEST_SYNAPSES

if TYPE_CHECKING:
    from collections.abc import Callable

SUGAR = ["LB3a", "LB3b", "LB3c", "LB3d"]
# The chain tests at Shiu's 7 mV threshold distance, where an impulse of 400 synapses crosses.
P = lif.Params(gain=0.55, v_th=-45.0)
# The sugar subgraph keeps the full graph's input counts, so its cells sit at their real
# resistances and 100 Hz sugar propagates from gain 0.01 without a cap.
SUB = lif.Params(gain=0.01)
FORCE_EVERY_STEP = 1000 / P.dt  # Hz at which the per-step forcing probability is exactly 1
DELIVERED = 100 + P.steps(P.delay)  # an impulse forced at step 100 lands at this step


def steps_of(spikes: lif.Spikes, neuron: int) -> np.ndarray:
    return np.rint(spikes.t_ms[spikes.neuron == neuron] / P.dt).astype(int)


def euler(  # noqa: PLR0913 - the step
    v: float, ge: float, gi: float, p: lif.Params, r: float, tau_m: float, gb: float = 0.0
) -> float:
    """One exponential-Euler step of v with the conductances frozen, the kernel's expression."""
    total = r * (ge + gi + gb)
    v_inf = (p.v_rest + r * (ge * lif.E_E + gi * lif.E_I + gb * lif.E_K)) / (1 + total)
    return v_inf + (v - v_inf) * np.exp(-p.dt / tau_m) * np.exp(-p.dt / tau_m * total)


def slow_response(gb0: float, p: lif.Params, r: float, tau_gb: float, steps: int) -> np.ndarray:
    """v per step from rest after `gb0` lands on the slow route, decaying with tau_gb."""
    v, gb, agb, out = p.v_rest, gb0, np.exp(-p.dt / tau_gb), []
    for _ in range(steps):
        v = euler(v, 0.0, 0.0, p, r, p.tau_m, gb)
        gb *= agb  # decays after the step's integration, as ge and gi do
        out.append(v)
    return np.array(out)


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


def probe_after(c: connectome.Connectome, p: lif.Params, target: int, force: list) -> lif.Spikes:
    return lif.run(c, p, 100.0, stimuli=force, probe=[target])


def block_end(trial_step: int) -> int:
    """The trial step at which the block holding `trial_step` ends; blocks run on kernel time."""
    block, trial0 = P.steps(P.delay), P.steps(lif.baseline_ms(P))
    return ((trial0 + trial_step) // block + 1) * block - 1 - trial0


@pytest.mark.parametrize("weight", [100, 400])  # 100 peaks below threshold, 400 crosses it
def test_single_impulse_follows_the_recurrence(weight: int, fan_in: Callable) -> None:
    c = fan_in([weight])
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)  # step 100 only
    s = probe_after(c, P, 1, [force])
    assert steps_of(s, 0).tolist() == [100]
    r = lif.resistance(c)[1]
    want, cross = response(weight * P.gain * lif.G_SYN, 0.0, P, r, 300)
    got = s.v[0]
    assert (got[: DELIVERED + 1] == P.v_rest).all()  # the increment integrates from the next step
    assert np.allclose(got[DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9)
    if cross is None:
        assert steps_of(s, 1).size == 0
    else:
        assert steps_of(s, 1).tolist() == [DELIVERED + 1 + cross]


@pytest.mark.parametrize("inh_ratio", [0.5, 1.0, 4.0])
def test_inh_ratio_scales_the_inhibitory_conductance_only(
    inh_ratio: float, fan_in: Callable
) -> None:
    p = lif.Params(gain=P.gain, inh_ratio=inh_ratio)
    c = fan_in([600, -200])
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(c, p, 2, [force])
    r = lif.resistance(c)[2]
    ge0, gi0 = 600 * p.gain * lif.G_SYN, 200 * inh_ratio * p.gain * lif.G_SYN
    want, cross = response(ge0, gi0, p, r, 300)
    assert np.allclose(s.v[0][DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9)
    got = steps_of(s, 2)
    assert (got.size == 0) if cross is None else got[0] == DELIVERED + 1 + cross


def test_per_ms_rate_array_forces_the_named_milliseconds_only(fan_in: Callable) -> None:
    rate = np.array([0, FORCE_EVERY_STEP, 0, FORCE_EVERY_STEP])
    s = lif.run(fan_in([1]), P, 10.0, stimuli=[lif.Stimulus(np.array([0]), rate, 3.0, 7.0)])
    assert steps_of(s, 0).tolist() == [*range(40, 50), *range(60, 70)]


def test_raster_scales_each_neurons_rate_by_its_scale_and_drops_duplicates() -> None:
    """Scale 1 forces every step, 0 none, 0.5 about half; two stimuli force once per step."""
    s = lif.Stimulus(np.array([0, 1, 2]), FORCE_EVERY_STEP, 0.0, 100.0, np.array([1.0, 0.5, 0.0]))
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
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 0.0, 20.0)
    s = lif.run(fan_in([5000]), P, 60.0, stimuli=[force])
    assert steps_of(s, 0).tolist() == list(range(200))  # stimulated: no refractory period
    isi = np.diff(steps_of(s, 1))
    assert isi.size > 3
    assert (isi == isi[0]).all()
    assert isi[0] >= P.steps(P.refractory) + 1  # frozen R - 1 steps, then at least one to cross


@pytest.mark.parametrize("refractory_input", ["drop", "accumulate"])
def test_input_during_refractory_follows_the_rule(refractory_input: str, fan_in: Callable) -> None:
    """A second impulse lands mid-refractory: lost under drop, decayed-then-integrated otherwise."""
    p = replace(P, refractory_input=refractory_input)
    first, second = (
        100,
        130,
    )  # forced steps of neuron 0; the second lands during 1's refractory
    force = [
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, first * p.dt, (first + 1) * p.dt),
        lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, second * p.dt, (second + 1) * p.dt),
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
        g0 = 400 * p.gain * lif.G_SYN * np.exp(-p.dt / p.tau_s) ** (last_frozen - delivered)
        want, cross = response(g0, 0.0, p, lif.resistance(fan_in([400]))[1], 300)
        assert np.allclose(s.v[0][last_frozen + 1 : last_frozen + 1 + want.size], want, atol=1e-9)
        assert spikes.size == 2
        assert spikes[1] == last_frozen + 1 + cross


def test_resistance_is_the_recording_or_r_x_n_over_the_input_synapses(fan_in: Callable) -> None:
    """A recorded family reads its recording; any other cell reads R_X_N over its anatomy."""
    c = fan_in([600, -200])
    assert lif.resistance(c).tolist() == [TEST_R] * 3
    induced = replace(c, in_synapses=None)  # the chain's own 800 synapses onto neuron 2
    assert lif.resistance(induced).tolist() == [lif.R_X_N, lif.R_X_N, lif.R_X_N / 800]
    gf = replace(c, neurons=c.neurons.assign(type=["a", "b", "DNp01"]))
    assert lif.resistance(gf)[2] == lif.R_IN["GF"][1] / 1000
    force = lif.Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    for graph in (c, induced):
        s = probe_after(graph, P, 2, [force])
        want, _ = response(
            600 * P.gain * lif.G_SYN, 200 * P.gain * lif.G_SYN, P, lif.resistance(graph)[2], 100
        )
        assert np.allclose(s.v[0][DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9)


def test_r_x_n_is_pinned_from_the_recorded_families(full: connectome.Connectome) -> None:
    mean, rms, lines = lif.r_x_n(full)
    assert len(lines) == len(lif.R_IN)
    assert np.isclose(mean, lif.R_X_N, rtol=1e-4), f"R_X_N drifted: pin {mean:.4f}"
    assert 0.2 < rms < 0.4  # 9 of 13 families within 2x of the mean, the GF and T4 at 3 to 4x
    r = lif.resistance(full)
    kc, mn9 = full.select(["KCab-m", "KCg-m"]), full.select(["MN9"])
    assert (r[kc] == lif.R_IN["KC"][1] / 1000).all()
    assert np.allclose(r[mn9], lif.R_X_N / full.in_synapses[mn9])
    assert 0.5 < np.median(r) < 50  # GOhm: the median cell has about 350 input synapses


def test_kc_to_kc_edges_carry_no_fast_conductance(full: connectome.Connectome) -> None:
    fast, slow = lif.routed(full)
    kc = (full.neurons["class"] == "Kenyon_Cell").to_numpy()
    both = kc[full.pre] & kc[full.post]
    assert both.sum() > 100_000
    assert (fast[both] == 0).all()
    assert (fast[~both] == full.weight[~both]).all()
    assert not slow.any()
    assert lif.routed(full)[0] is fast  # cached per graph, so the GPU upload key is stable


@pytest.mark.parametrize("release", [0.1, 0.5])
def test_release_depletes_the_spike_and_tau_rec_recovers_it(
    release: float, fan_in: Callable
) -> None:
    p = lif.Params(gain=P.gain, release=release, tau_rec=500.0)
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
    r = lif.resistance(c)[1]
    for at, x in ((first, 1.0), (first + gap, recovered)):
        landed = at + p.steps(p.delay) + 1
        want, _ = response(200 * x * p.gain * lif.G_SYN, 0.0, p, r, 300, s.v[0][landed - 1])
        assert np.allclose(s.v[0][landed : landed + 300], want, atol=1e-9)


@pytest.mark.parametrize("nt", ["dopamine", "acetylcholine"])
def test_modulatory_spikes_land_in_m_not_on_the_membrane(nt: str, fan_in: Callable) -> None:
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
    anatomy = np.full(3, TEST_SYNAPSES)  # APL reads its recorded 120 MOhm regardless
    c = connectome.Connectome(ptr, post, weight.astype(np.float32), neurons, anatomy)
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 12.0)
    s = lif.run(c, P, 100.0, stimuli=[force], probe=[1, 2])
    apl, target = s.v
    assert lif.resistance(c).tolist() == [TEST_R, lif.R_IN["APL"][1] / 1000, TEST_R]
    assert apl.max() > P.v_th
    assert steps_of(s, 1).size == 0
    assert steps_of(s, 2).size == 0
    assert target.max() > P.v_rest + 0.2  # one synapse at the factor, every 1.8 ms
    assert (target[: DELIVERED + 1] == P.v_rest).all()


def test_a_slow_route_input_lands_at_the_blocks_end_and_decays_with_tau_gb(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GABA impulse on the slow route: gb lands at the end of the delivery step's block, at
    E_K, and decays with the target family's GABA_B constant."""
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "gaba"), ("type", "b")): (0.0, 1.0)})
    monkeypatch.setattr(lif, "GABA_B", {("type", "b"): 300.0})
    c = fan_in([-200])
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(c, P, 1, [force])
    landed = block_end(DELIVERED)
    assert (s.v[0][: landed + 1] == P.v_rest).all()
    want = slow_response(200 * P.gain * lif.G_SYN * P.inh_ratio, P, TEST_R, 300.0, 400)
    assert np.allclose(s.v[0][landed + 1 : landed + 1 + 400], want, atol=1e-9)
    assert want.min() < P.v_rest - 1  # 20 nS on 75 MOhm at 45 mV of driving force
    assert steps_of(s, 1).size == 0


def test_a_terminals_slow_route_divides_its_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """0 (GABA) -> 1 (a forced ORN terminal) -> 2: the terminal's spike carries
    x / (1 + gb / PRE_HALF), read as the EPSP it makes in 2."""
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "gaba"), ("class", "olfactory")): (0.0, 1.0)})
    monkeypatch.setattr(lif, "GABA_B", {("class", "olfactory"): 500.0})
    monkeypatch.setattr(lif, "SPONTANEOUS", {})  # the terminal spikes when the test says
    neurons = pd.DataFrame({
        "bodyId": [0, 1, 2], "type": ["a", "b", "c"], "class": ["ALLN", "olfactory", "x"],
        "nt": ["gaba", "acetylcholine", "acetylcholine"],
    })  # fmt: skip
    ptr, post, weight = np.array([0, 1, 2, 2]), np.array([1, 2], np.int32), np.array([-20.0, 300.0])
    anatomy = np.full(3, TEST_SYNAPSES)
    c = connectome.Connectome(ptr, post, weight.astype(np.float32), neurons, anatomy)
    at_ln, at_orn = 100, 300
    orn = lif.Stimulus(np.array([1]), FORCE_EVERY_STEP, at_orn * P.dt, (at_orn + 1) * P.dt)
    ln = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, at_ln * P.dt, (at_ln + 1) * P.dt)
    alone = lif.run(c, P, 100.0, stimuli=[orn], probe=[2]).v[0]
    inhibited = lif.run(c, P, 100.0, stimuli=[ln, orn], probe=[2]).v[0]
    landed = block_end(at_ln + P.steps(P.delay))
    gb = 20 * P.gain * lif.G_SYN * P.inh_ratio * np.exp(-P.dt / 500.0) ** (at_orn - landed)
    factor = 1 / (1 + gb / (lif.PRE_HALF * P.gain))  # the half-point scales with the gain
    assert 0.3 < factor < 0.95
    delivered = at_orn + P.steps(P.delay) + 1
    for trace, scale in ((alone, 1.0), (inhibited, factor)):
        want, _ = response(300 * P.gain * lif.G_SYN * scale, 0.0, P, TEST_R, 200)
        assert np.allclose(trace[delivered : delivered + want.size], want, atol=1e-9)


def test_a_family_rests_and_fires_at_its_own_operating_point(fan_in: Callable) -> None:
    """An LN-classed target sits at Wilson and Laurent's rest, resets there and crosses their
    threshold; a cell FAMILIES reads a rest for and no threshold sits THRESHOLD_ABOVE_REST up."""
    c = fan_in([40])  # onto the LN row of R_IN, 2 GOhm, not the test anatomy
    ln = replace(c, neurons=c.neurons.assign(**{"class": ["x", "ALLN"]}))
    rest, v_th, reset, tau_m = lif.operating_point(ln, P)
    assert (rest[1], v_th[1], reset[1], tau_m[1]) == (-57.5, -39.0, -57.5, P.tau_m)
    assert (rest[0], v_th[0], reset[0]) == (P.v_rest, P.v_th, P.v_reset)
    epg = replace(c, neurons=c.neurons.assign(type=["a", "EPG"]))
    assert lif.operating_point(epg, P)[1][1] == -29.4 + lif.THRESHOLD_ABOVE_REST
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    s = probe_after(ln, P, 1, [force])
    assert (s.v[0][: DELIVERED + 1] == -57.5).all()
    p_ln = replace(P, v_rest=-57.5, v_th=-39.0, v_reset=-57.5)  # the closed form at that point
    want, cross = response(40 * P.gain * lif.G_SYN, 0.0, p_ln, lif.resistance(ln)[1], 300)
    assert cross is not None
    assert np.allclose(s.v[0][DELIVERED + 1 : DELIVERED + 1 + want.size], want, atol=1e-9)
    assert steps_of(s, 1).tolist() == [DELIVERED + 1 + cross]
    assert s.v[0][DELIVERED + 2 + cross] == -57.5  # reset to the family's rest


def test_routed_follows_the_routes_table(fan_in: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    c = fan_in([600, -200])
    fast, slow = lif.routed(c)
    assert fast.tolist() == [600, -200]
    assert slow.tolist() == [0, 0]
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "gaba"), ("type", "c")): (0.25, 0.75)})
    fast, slow = lif.routed(c)  # the cache follows the table
    assert fast.tolist() == [600, -50]
    assert slow.tolist() == [0, -150]
    assert lif.routed(c)[0] is fast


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
    b2.defaultclock.dt = SUB.dt * b2.ms
    steps = SUB.steps(duration_ms)
    col = np.zeros(c.n, int)
    col[stimulated] = np.arange(1, stimulated.sum() + 1)
    raster = np.zeros((steps, stimulated.sum() + 1))
    raster[np.repeat(np.arange(steps), np.diff(force_ptr)), col[force_nrn]] = 1.0
    stim = b2.TimedArray(raster, dt=SUB.dt * b2.ms)
    # The slow route is metabotropic: no refractory gate, and its input lands once per delay
    # block, at the end of the block's last step, as the kernels land it.
    eqs = """
    dv/dt = (v_rest - v + r * (ge * (e_e - v) + gi * (e_i - v) + gb * (e_k - v))) / tau_m : volt (unless refractory)
    dge/dt = -ge / tau_s : 1 (unless refractory)
    dgi/dt = -gi / tau_s : 1 (unless refractory)
    dgb/dt = -gb / tau_gb : 1
    pending : 1
    r : 1 (constant)
    tau_m : second (constant)
    tau_gb : second (constant)
    v_rest : volt (constant)
    v_th : volt (constant)
    v_reset : volt (constant)
    rfc : second (constant)
    sidx : integer (constant)
    """
    group = b2.NeuronGroup(
        c.n, eqs, threshold="(v > v_th and rfc > 0 * second) or stim(t, sidx) > 0.5",
        reset="v = v_reset; ge = 0; gi = 0",
        refractory="rfc", method="exponential_euler",
        namespace={
            "e_e": lif.E_E * b2.mV, "e_i": lif.E_I * b2.mV, "e_k": lif.E_K * b2.mV,
            "tau_s": SUB.tau_s * b2.ms, "stim": stim,
        },
    )  # fmt: skip
    group.v = rules["v_rest"] * b2.mV
    group.v_rest = rules["v_rest"] * b2.mV
    group.v_reset = rules["v_reset"] * b2.mV
    group.r = rules["r"]
    group.tau_m = SUB.dt / rules["dt_tau"] * b2.ms
    group.tau_gb = -SUB.dt / np.log(rules["agb"]) * b2.ms
    group.v_th = rules["v_th"] * b2.mV
    group.rfc = np.where(stimulated, 0.0, SUB.refractory) * b2.ms
    group.sidx = col
    pre = c.pre
    g, g_slow = lif.conductances(c, SUB)
    keep = ~c.modulatory[pre]
    exc, inh, slow = keep & (g > 0), keep & (g < 0), keep & (g_slow != 0)
    s_e = b2.Synapses(group, group, "w : 1", on_pre="ge += w", delay=SUB.delay * b2.ms)
    s_e.connect(i=pre[exc], j=c.post[exc])
    s_e.w = g[exc]
    s_i = b2.Synapses(group, group, "w : 1", on_pre="gi += w", delay=SUB.delay * b2.ms)
    s_i.connect(i=pre[inh], j=c.post[inh])
    s_i.w = -g[inh]
    s_b = b2.Synapses(group, group, "w : 1", on_pre="pending += w", delay=SUB.delay * b2.ms)
    s_b.connect(i=pre[slow], j=c.post[slow])
    s_b.w = -g_slow[slow]
    block = SUB.steps(SUB.delay)

    @b2.network_operation(dt=SUB.dt * b2.ms, when="end")
    def land(t: b2.Quantity) -> None:
        if (round(float(t / b2.ms) / SUB.dt) + 1) % block == 0:
            group.gb += group.pending
            group.pending = 0

    mon = b2.SpikeMonitor(group)
    b2.run(duration_ms * b2.ms)
    return np.asarray(mon.i), np.rint(np.asarray(mon.t / b2.ms) / SUB.dt).astype(int)


def test_kernel_matches_brian2_on_sugar_subgraph(
    sub5k: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spike for spike through the baseline and the trial, per-family constants on."""
    # Depression, graded cells and the presynaptic reading are off: Brian2 here has none of
    # them; the chain tests pin them. Every GABA edge onto a cholinergic cell splits between
    # the routes, so the slow route is exercised whatever the subgraph's families.
    monkeypatch.setattr(lif, "DEPRESSION", {})
    monkeypatch.setattr(lif, "GRADED", {})
    monkeypatch.setattr(lif, "PRESYNAPTIC", {})
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "gaba"), ("nt", "acetylcholine")): (0.5, 0.5)})
    duration = 300.0
    c = sub5k
    assert c.n <= 5000
    assert (lif.routed(c)[1] != 0).sum() > 1000
    stimuli = [lif.Stimulus(c.select(SUGAR), 100.0, 20.0, duration)]
    ours = lif.run(c, SUB, duration, stimuli=stimuli, seed=1)
    baseline = lif.baseline_ms(SUB)
    forced, total = lif.forced(c, stimuli, duration, baseline)
    raster = lif._raster(c.n, forced, SUB.steps(total), SUB.dt, seed=1)
    ref_i, ref_step = brian2_steps(c, total, *raster, lif.rules(c, SUB))
    our_step = np.rint((ours.t_ms + baseline) / SUB.dt).astype(int)
    assert (ours.t_ms < 0).sum() > 50, "the baseline forces the GRNs at their spontaneous rate"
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
    monkeypatch.setattr(parallel.gpu, "MAX_RUNS", 4)  # more jobs than a batch, to force chunking
    c = sub5k
    sugar = c.select(SUGAR)
    quiet = c.silenced(sugar[:10])  # shares ptr and post with c, so two graphs share two blocks
    sweet = lif.Stimulus(sugar, 100.0, 20.0, 200.0)
    busy = int(np.argsort(-np.bincount(lif.run(c, SUB, 200.0, stimuli=[sweet], seed=1).neuron))[0])
    jobs = [
        lif.Job(c, SUB, 200.0, [sweet], 1, probe=[busy]),
        lif.Job(quiet, SUB, 200.0, [sweet], 1),
        lif.Job(c, SUB, 100.0, [], 0),
        lif.Job(c, replace(SUB, gain=0.02, refractory_input="accumulate"), 200.0, [sweet], 2),
        lif.Job(quiet, SUB, 150.0, [sweet], 3, probe=[busy, int(sugar[0])]),
        lif.Job(c, SUB, 200.0, [sweet], 4),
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
    assert pooled[0].neuron.size > 1000
    assert pooled[0].neuron.size != pooled[1].neuron.size
