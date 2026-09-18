"""The per-neuron rules and the forced list: terminals, driven cells, the leak, families."""

from __future__ import annotations

import hashlib
import tracemalloc
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, parallel
from learn2fly.olfaction import operating
from tests.conftest import TEST_R, TEST_SYNAPSES
from tests.test_lif import DELIVERED, FORCE_EVERY_STEP, P, block_end, response, steps_of

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

IMPULSE = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)  # step 100 only


def test_interventions_keep_the_reference_leak_under_parameter_and_rule_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    neurons = pd.DataFrame({
        "bodyId": [0, 1, 2], "type": ["o", "p", "p"],
        "class": ["olfactory", "ALPN", "ALPN"], "nt": ["acetylcholine"] * 3,
    })  # fmt: skip
    c = connectome.Connectome(np.array([0, 2, 2, 2]), np.array([1, 2], np.int32),
                              np.array([30, 60], np.float32), neurons)  # fmt: skip
    # Derive before solving: a probe cannot become its own reference through call order.
    derived = [c.silenced([0]), c.blocked({"acetylcholine": 0.2}), c.rewired(1),
               operating.probe_graph(c), operating.bounded(c, np.array([False, True, True]))[0],
               operating.probe_graph(c).subgraph([2, 1]).subgraph([1])]  # fmt: skip
    previous = None
    for p in (P, replace(P, gain=P.gain * 2)):
        reference = lif.operating_point(c, p)[0]
        assert (reference[1:] < lif.FAMILIES[("class", "ALPN")][0]).all()
        if previous is not None:
            assert (reference[1:] < previous[1:]).all()
        previous = reference
        for graph in derived:
            assert np.array_equal(
                lif.operating_point(graph, p)[0], reference[graph.neurons.bodyId.to_numpy()]
            )
    previous = lif.operating_point(c, P)[0]
    monkeypatch.setitem(lif.ROUTES, (("class", "olfactory"), ("class", "ALPN")), (0.0, 0.0))
    reference = lif.operating_point(c, P)[0]
    assert (reference[1:] > previous[1:]).all()
    for graph in derived:
        assert np.array_equal(
            lif.operating_point(graph, P)[0], reference[graph.neurons.bodyId.to_numpy()]
        )


def test_cpu_pool_keeps_the_reference_leak_probe_and_inhibitory_scale(
    fan_in: Callable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    neurons = pd.DataFrame({
        "bodyId": [0, 1], "type": ["o", "p"], "class": ["olfactory", "ALPN"],
        "nt": ["acetylcholine"] * 2,
    })  # fmt: skip
    c = connectome.Connectome(np.array([0, 1, 1]), np.array([1], np.int32),
                              np.array([30], np.float32), neurons)  # fmt: skip
    graph = operating.probe_graph(c)
    monkeypatch.setattr(parallel.gpu, "available", lambda: False)
    monkeypatch.setitem(lif.ROUTES, (("type", "a"), ("type", "b")), (0.0, 1.0))
    inhibitory, p = fan_in([-10]), replace(P, gain=1.0, inh_ratio=3.0)
    assert lif.conductances(inhibitory, p)[1].tolist() == [-3.0]
    jobs = [lif.Job(graph, P, 2.0, [], 0, [1]), lif.Job(inhibitory, p, 30.0, [IMPULSE], 0, [1])]
    for job, actual in zip(jobs, parallel.run_many(jobs), strict=True):
        expected = lif.run(job.c, job.p, job.duration_ms, stimuli=job.stimuli, probe=job.probe)
        assert np.array_equal(actual.v, expected.v)
        assert np.array_equal(actual.t_ms, expected.t_ms)
        assert np.array_equal(actual.neuron, expected.neuron)


def test_a_terminal_never_fires_on_its_inputs_and_a_driven_cell_keeps_its_threshold(
    fan_in: Callable,
) -> None:
    c = fan_in([1500])
    at = 500
    own = lif.Stimulus(np.array([1]), FORCE_EVERY_STEP, at * P.dt, (at + 1) * P.dt)
    terminal = lif.run(c, P, 100.0, stimuli=[IMPULSE, own])
    assert steps_of(terminal, 1).tolist() == [at]  # the 1,500-synapse impulse never fires it
    driven = lif.run(c, P, 100.0, stimuli=[IMPULSE, replace(own, driven=True)])
    _, crossings = response(1500 * P.gain * lif.G_SYN, 0.0, P, lif.resistance(c)[1], 300)
    assert len(crossings) > 1
    assert steps_of(driven, 1).tolist() == [*(DELIVERED + 1 + k for k in crossings), at]


def test_a_driven_cells_forced_spike_on_its_crossing_step_is_one_event(fan_in: Callable) -> None:
    """0 -> 1, cell 1 driven and forced on the step it crosses: one reset, release and record."""
    c = fan_in([1500])
    p = replace(P, release=0.2)
    _, crossings = response(1500 * p.gain * lif.G_SYN, 0.0, p, lif.resistance(c)[1], 300)
    at = DELIVERED + 1 + crossings[0]
    alone = lif.launch(c, lif.prepare(c, p, [IMPULSE], (at + 1) * p.dt, 0))[0]
    assert steps_of(alone, 1).tolist() == [at], "the cell must cross unaided, or nothing collides"
    own = lif.Stimulus(np.array([1]), FORCE_EVERY_STEP, at * p.dt, (at + 1) * p.dt, driven=True)
    s, state = lif.launch(c, lif.prepare(c, p, [IMPULSE, own], (at + 1) * p.dt, 0))
    assert steps_of(s, 1).tolist() == [at]  # one record, not two
    assert state.x[1] == 1 - p.release  # one depletion, the run ending on the spike step


def test_a_sensory_superclass_is_a_terminal_at_its_recorded_rate_or_silent(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = fan_in([1500])
    sensory = replace(c, neurons=c.neurons.assign(superclass=["x", "vnc_sensory"]))
    assert lif.terminals(c).tolist() == [False, False]
    assert lif.terminals(sensory).tolist() == [False, True]
    assert steps_of(lif.run(sensory, P, 100.0, stimuli=[IMPULSE]), 1).size == 0  # silent
    monkeypatch.setattr(lif, "SPONTANEOUS", {("superclass", "vnc_sensory"): 200.0})
    hz = lif.run(sensory, P, 500.0, stimuli=[IMPULSE]).count(np.array([1]), 0, 500) / 0.5
    assert 150 < hz < 250  # at its recorded rate, and still never on the impulse


def test_an_orn_type_rests_at_its_own_rate_or_the_class_mean(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dweck's ab1A row on DM1, the class mean on a type without a row, a per-cell override."""
    hz = lif.spontaneous(full)
    table = pd.read_parquet(lif.SPONTANEOUS_TABLE).set_index("type").hz
    assert len(table) == 36
    assert (hz[full.select(["ORN_DM1"])] == table["ORN_DM1"]).all()
    assert 28 < table["ORN_DM1"] < 29  # the paper's highest bar, 2.7 times the class mean
    orn = set(full.neurons.type[full.neurons["class"] == "olfactory"].dropna())
    without = sorted(orn - set(table.index))
    assert without, "every ORN type has a row: the fallback is untestable"
    assert (hz[full.select(without[:1])] == lif.SPONTANEOUS[("class", "olfactory")]).all()
    assert (hz[full.select(["MN9"])] == 0).all()
    own = np.full(full.n, np.nan)
    own[full.select(["ORN_DM1"])[0]] = 0.0
    probe = replace(full, neurons=full.neurons.assign(spontaneous_hz=own))
    assert lif.spontaneous(probe)[full.select(["ORN_DM1"])[0]] == 0.0
    assert lif.terminals(probe)[full.select(["ORN_DM1"])[0]]  # still a sensory terminal
    monkeypatch.setattr(lif, "_spontaneous_rows", {})
    assert (lif.spontaneous(full)[full.select(["ORN_DM1"])] == 10.7).all()


def test_the_leak_puts_an_in_vivo_family_at_its_recorded_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """40 ORNs at 200 Hz onto a PN: the kernel's rest field is the recorded rest less the drive."""
    monkeypatch.setattr(lif, "SPONTANEOUS", {("class", "olfactory"): 200.0})
    k = 40
    neurons = pd.DataFrame({
        "bodyId": range(k + 1), "type": ["o"] * k + ["p"], "class": ["olfactory"] * k + ["ALPN"],
        "nt": ["acetylcholine"] * (k + 1),
    })  # fmt: skip
    ptr, post = np.arange(k + 2).clip(max=k), np.full(k, k, np.int32)
    c = connectome.Connectome(ptr, post, np.full(k, 30.0, np.float32), neurons,
                              np.full(k + 1, TEST_SYNAPSES))  # fmt: skip
    rest, v_th = lif.FAMILIES[("class", "ALPN")][:2]
    leak, threshold, reset, _ = lif.operating_point(c, P)
    assert (reset[k], threshold[k]) == (rest, v_th)  # the reset and the threshold sit on the rest
    assert 2 < rest - leak[k] < 80  # 1,200 contacts at 200 Hz on the ORN route's two components
    assert lif.depolarisation(c, P)[:k].tolist() == [0.0] * k  # the ORNs are not IN_VIVO
    s = lif.run(c, P, 2000.0, probe=[k])
    assert s.count(np.array([k]), 0, 2000) == 0  # it fires in the baseline's undepressed start only
    assert abs(s.v[0].mean() - rest) < 1.0


def test_a_family_reversal_moves_that_family_s_solved_leak_and_invalidates_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`E_I_FAMILY` is in `reference_leak`'s key, so an IN_VIVO leak reading it re-solves."""
    monkeypatch.setattr(lif, "SPONTANEOUS", {("class", "olfactory"): 200.0})
    # the whole GABA weight on the fast route, so the drive reads `e_i` and not E_K
    monkeypatch.setattr(lif, "ROUTES", {(("class", "olfactory"), ("class", "ALPN")): (1.0, 0.0)})
    k = 4
    neurons = pd.DataFrame({
        "bodyId": range(k + 1), "type": ["o"] * k + ["p"], "class": ["olfactory"] * k + ["ALPN"],
        "nt": ["gaba"] * k + ["acetylcholine"],
    })  # fmt: skip
    ptr, post = np.arange(k + 2).clip(max=k), np.full(k, k, np.int32)
    c = connectome.Connectome(ptr, post, np.full(k, -30.0, np.float32), neurons,
                              np.full(k + 1, TEST_SYNAPSES))  # fmt: skip
    before = lif.operating_point(c, P)[0][k]
    assert lif.depolarisation(c, P)[k] < 0  # GABA at -60 below the PN's recorded rest
    monkeypatch.setattr(lif, "E_I_FAMILY", {("class", "ALPN"): -85.0})
    after = lif.operating_point(c, P)[0][k]
    assert lif.rules(c, P)["e_i"].tolist() == [lif.E_I] * k + [-85.0]
    assert after > before  # a lower reversal hyperpolarises more, so the solved leak sits higher


def test_by_family_applies_rows_by_specificity_and_conjunctions() -> None:
    neurons = pd.DataFrame({
        "bodyId": range(4), "superclass": ["s"] * 4, "class": ["c", "c", "d", "c"],
        "type": ["x", "y", "y", "y"], "nt": ["gaba", "gaba", "gaba", "acetylcholine"],
    })  # fmt: skip
    c = connectome.Connectome(np.zeros(5, np.int64), np.empty(0, np.int32), np.empty(0, np.float32),
                              neurons)  # fmt: skip
    table = {("type", "x"): 3.0, ("superclass", "s"): 1.0, ("class", "c"): 2.0}  # broadest last
    assert lif.by_family(c, table, 0.0).tolist() == [3.0, 2.0, 1.0, 2.0]
    both = (("class", "c"), ("nt", "gaba"))
    assert lif.family(c, both).tolist() == [True, True, False, False]
    assert lif.by_family(c, {both: 5.0, ("class", "c"): 2.0}, 0.0).tolist() == [5.0, 5.0, 0.0, 2.0]
    assert lif.by_family(c, {("absent", "z"): 9.0}, 0.0).tolist() == [0.0] * 4


def test_the_background_is_cut_under_a_stimulus_on_the_same_cell(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lif, "SPONTANEOUS", {("type", "a"): 100.0})
    c = fan_in([1])
    stimuli = [
        lif.Stimulus(np.array([0]), 1000.0, 50.0, 60.0),
        lif.Stimulus(np.array([0]), 1000.0, 55.0, 70.0),  # overlaps: one window 50 to 70
    ]
    forced, total = lif.forced(c, stimuli, 100.0, 200.0)
    assert total == 300.0
    back = forced[0]
    assert (back.t0_ms, back.t1_ms, back.rate_hz, back.scale.tolist()) == (0.0, 300.0, 1.0, [100.0])
    assert [(cells.tolist(), t0, t1) for cells, t0, t1 in back.cut] == [
        ([0], 250.0, 260.0),
        ([0], 255.0, 270.0),
    ]
    _, nrn, _ = lif._raster(c.n, forced, P.steps(total), P.dt, 0)
    assert 5 < np.bincount(nrn)[0] - 20 < 60  # 20 ms at 1,000 Hz plus 280 ms at 100 Hz
    # one draw, masked: the same seed with a later window keeps every spike outside it
    other, _ = lif.forced(c, [lif.Stimulus(np.array([0]), 1000.0, 80.0, 90.0)], 100.0, 200.0)
    ptr_a, _, _ = lif._raster(c.n, [forced[0]], P.steps(total), P.dt, 0)
    ptr_b, _, _ = lif._raster(c.n, [other[0]], P.steps(total), P.dt, 0)
    steps_a = np.repeat(np.arange(P.steps(total)), np.diff(ptr_a))
    steps_b = np.repeat(np.arange(P.steps(total)), np.diff(ptr_b))
    common = (steps_a < 2500) | (steps_a >= 2900)
    assert set(steps_a[common]) == set(steps_b[(steps_b < 2500) | (steps_b >= 2900)])


def test_constant_tonic_raster_keeps_its_draw_without_a_dense_probability_matrix() -> None:
    stimulus = lif.Stimulus(np.arange(500), 1.0, 0.0, 2000.0, driven=True)
    tracemalloc.start()
    raster = lif._raster(500, [stimulus], 20000, 0.1, 7)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 5 * 1024**2  # the old cell-by-step probability matrix alone occupied 80 MB
    assert hashlib.sha256(b"".join(a.tobytes() for a in raster)).hexdigest() == (
        "27632d781aab391f06148bbb2bfa32e84e4aa4e5e9f9094d28711dd25903d476"
    )


def test_presynaptic_inhibition_scales_the_depletion(monkeypatch: pytest.MonkeyPatch) -> None:
    """0 (GABA) -> 1 (a forced ORN terminal) -> 2: an inhibited spike releases and depletes by f."""
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "gaba"), ("class", "olfactory")): (0.0, 1.0)})
    monkeypatch.setattr(lif, "GABA_B", {("class", "olfactory"): 500.0})
    monkeypatch.setattr(lif, "SPONTANEOUS", {})
    neurons = pd.DataFrame({
        "bodyId": [0, 1, 2], "type": ["a", "b", "c"], "class": ["ALLN", "olfactory", "x"],
        "nt": ["gaba", "acetylcholine", "acetylcholine"],
    })  # fmt: skip
    ptr, post, weight = np.array([0, 1, 2, 2]), np.array([1, 2], np.int32), np.array([-20.0, 300.0])
    anatomy = np.full(3, TEST_SYNAPSES)
    c = connectome.Connectome(ptr, post, weight.astype(np.float32), neurons, anatomy)
    p = replace(P, release=0.5, tau_rec=500.0)  # the ORN terminal reads DEPRESSION's own row
    release, tau_rec, release2, _ = (column[1] for column in lif.depression(c, p))
    assert (release, tau_rec, release2) == lif.DEPRESSION[("class", "olfactory")][:3]
    at_ln, first, second = 100, 300, 600
    back = np.exp(-p.dt / tau_rec) ** (second - first)  # what the depletion keeps by the second
    orn = [
        lif.Stimulus(np.array([1]), FORCE_EVERY_STEP, t * p.dt, (t + 1) * p.dt)
        for t in (first, second)
    ]
    ln = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, at_ln * p.dt, (at_ln + 1) * p.dt)
    alone = lif.run(c, p, 100.0, stimuli=orn, probe=[2]).v[0]
    inhibited = lif.run(c, p, 100.0, stimuli=[ln, *orn], probe=[2]).v[0]
    landed = block_end(c, at_ln + p.steps(p.delay))
    gb0 = 20 * p.gain * lif.G_SYN * p.inh_ratio

    def f(t: int) -> float:
        return 1 / (1 + gb0 * np.exp(-p.dt / 500.0) ** (t - landed) / (lif.PRE_HALF * p.gain))

    assert 0.3 < f(first) < f(second) < 0.95
    factors = {
        "alone": (1.0, 1 - release * back),
        "inhibited": (f(first), (1 - release * f(first) * back) * f(second)),
    }
    g, d = 300 * p.gain * lif.G_SYN, first + p.steps(p.delay) + 1
    for trace, (x1, x2) in zip((alone, inhibited), factors.values(), strict=True):
        # both events in one reference, so the first EPSP's residual conductance is inside it
        want, _ = response(g * x1, 0.0, p, TEST_R, 500, inputs={second - first - 1: (g * x2, 0.0)})
        assert np.allclose(trace[d : d + 500], want, atol=1e-9)
