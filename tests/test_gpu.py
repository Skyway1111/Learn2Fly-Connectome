"""The CUDA kernel against lif.run: parity, per-run params, the baseline, censoring, f32."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from learn2fly.core import gpu, lif
from learn2fly.core.lif import Stimulus
from learn2fly.validation import reflexes
from learn2fly.vision import encoders

if TYPE_CHECKING:
    from collections.abc import Callable

    from learn2fly.core import connectome

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA device or toolkit")
# The sugar subgraph keeps the full graph's input counts, so its cells sit at their real
# resistances and 100 Hz sugar propagates from gain 0.01 (20k spikes in 300 ms) without a cap.
P = lif.Params(gain=0.01)
FORCE_EVERY_STEP = P.force_rate()
# Every per-neuron rule off its default, for parity.
RULES = {
    "release": 0.5,
    "tau_rec": 500.0,
    "v_th": -44.0,
    "tau_m": 12.0,
}
# Full-graph parity points under R_X_N / N: a quiet brain at gain 0.005, and every rule off its
# default at 0.01, where depression holds the brain under its cap (kenyon-cell-benchmark.md).
FULL = lif.Params(gain=0.005)
FULL_RULES = lif.Params(gain=0.01, inh_ratio=2.0, refractory_input="accumulate", **RULES)


def pairs(s: lif.Spikes) -> list[tuple[int, int]]:
    return sorted(zip(np.rint(s.t_ms / P.dt).astype(int).tolist(), s.neuron.tolist(), strict=True))


def cpu(job: lif.Job) -> lif.Spikes:
    return lif.run(
        job.c,
        job.p,
        job.duration_ms,
        stimuli=job.stimuli,
        seed=job.seed,
        probe=job.probe,
    )


def test_rasters_pack_on_device_without_host_batch_copies(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    c = fan_in([10.0])
    kick = Stimulus(np.array([0]), FORCE_EVERY_STEP, 1.0, 2.0)
    run = lif.prepare(c, P, [kick], 5.0, 0)

    def no_copy(*args: object, **kwargs: object) -> None:
        pytest.fail("forced-spike CSR must be packed on the device")

    monkeypatch.setattr(np, "concatenate", no_copy)
    ptr, nrn, _ = gpu._rasters([run, run], c.n, run.steps + 3, np.zeros(c.n, bool))
    for k in range(2):
        assert ptr[k, :run.force_ptr.size].tolist() == (run.force_ptr + k * run.force_nrn.size).tolist()
        assert ptr[k, -3:].tolist() == [(k + 1) * run.force_nrn.size] * 3
    assert nrn.tolist() == run.force_nrn.tolist() * 2


def test_run_many_releases_uploaded_host_inputs(fan_in, monkeypatch):
    import weakref  # noqa: PLC0415 - the owned input's lifetime

    c, refs, cache = fan_in([10.]), [], []
    prepare, launch = lif.prepare, gpu.launch
    monkeypatch.setattr(lif, "_HOST_INPUT_BYTES", 1, raising=False)
    monkeypatch.setattr(gpu.torch.cuda, "empty_cache", lambda: cache.append(True))

    def tracked(*args, **kwargs):
        assert cache == [True], "idle GPU cache retained before large batch inputs"
        run = prepare(*args, **kwargs)
        refs.append(weakref.ref(run.force_ptr))
        return run

    def released(*args, **kwargs):
        assert all(ref() is None for ref in refs), "uploaded host inputs retained during launch"
        return launch(*args, **kwargs)

    monkeypatch.setattr(lif, "prepare", tracked)
    monkeypatch.setattr(gpu, "launch", released)
    gpu.run_many(c, [lif.Job(c, P, 5., [], 0)])


def test_session_shares_whole_experience_raster(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref  # noqa: PLC0415 - verify uploaded inputs are released

    from learn2fly.core import parallel, session  # noqa: PLC0415 - the session's backend

    c = fan_in([10.0])
    captured, contexts, released_cache = [], [], []

    def release_cache():
        assert not contexts or contexts[0]() is None, "finished context still holds device buffers"
        released_cache.append(True)

    monkeypatch.setattr(lif, "_HOST_INPUT_BYTES", 1, raising=False)
    monkeypatch.setattr(parallel, "release_gpu_cache", release_cache, raising=False)

    def draw(*args: object) -> tuple:
        assert released_cache == [True], "idle GPU cache retained before large CPU input draw"
        ptr = np.zeros(P.steps(lif.baseline_ms(c, P) + 5.0) + 1, np.int64)
        captured.append(weakref.ref(ptr))
        return ptr, np.empty(0, np.int32), np.zeros(c.n, bool)

    monkeypatch.setattr(lif, "_raster", draw)
    prepare, launch = parallel.prepare, parallel.launch

    def shared(c: connectome.Connectome, runs: list[lif.Run], *args: object, **kwargs: object) -> object:
        assert np.shares_memory(runs[0].force_ptr, captured[0]())
        ctx = prepare(c, runs, *args, **kwargs)
        contexts.append(weakref.ref(ctx))
        return ctx

    def released(*args: object, **kwargs: object) -> object:
        assert captured[0]() is None, "uploaded host raster retained during device launch"
        return launch(*args, **kwargs)

    monkeypatch.setattr(parallel, "prepare", shared)
    monkeypatch.setattr(parallel, "launch", released)
    session.Session(c, P, [0]).run(5.0)
    assert released_cache == [True, True], "finished GPU buffers retained during host output assembly"


def test_edge_caches_follow_the_graded_table(fan_in: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    c = fan_in([10.0])
    c.neurons.loc[0, "type"] = "APL"
    assert gpu.pushed(c)[1].size == 0
    assert gpu.graded_gather(c)[0].tolist() == [0]
    monkeypatch.setattr(lif, "GRADED", {})
    assert gpu.pushed(c)[1].size == 1
    assert gpu.graded_gather(c)[0].size == 0


def test_a_modulatory_slow_route_drives_its_target_on_both_kernels(fan_in: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dopamine sender's fast events stay unread and its slow route lands, alike on both kernels."""
    c = fan_in([3000.0], ["dopamine", "acetylcholine"])
    monkeypatch.setattr(lif, "ROUTES", {(("nt", "dopamine"), ("nt", "acetylcholine")): (0.0, 1.0)})
    force = Stimulus(np.array([0]), 200.0, 5.0, 80.0)
    job = lif.Job(c, P, 100.0, [force], 0)
    want = pairs(cpu(job))
    assert any(n == 1 for _, n in want), "the slow route must move the target"
    for precision in ("f64", "f32"):
        assert pairs(gpu.run_many(c, [job], precision=precision)[0]) == want


def test_f64_matches_cpu_on_the_sugar_subgraph_for_both_rules_and_a_ramp(
    sub5k: connectome.Connectome,
) -> None:
    c = sub5k
    sugar = c.select(reflexes.SUGAR)
    sweet = Stimulus(sugar, 100.0, 20.0, 300.0)
    # A per-ms ramp with a per-neuron scale, the two Stimulus features the encoder uses.
    ramp = Stimulus(sugar, np.linspace(0, 150, 280), 20.0, 300.0, np.linspace(0.2, 1, sugar.size))
    fitted = lif.Params(gain=P.gain, inh_ratio=2.0, tau_m=15.0, tau_s=7.0, refractory=4.9)
    jobs = [
        lif.Job(c, P, 300.0, [sweet], 1),
        lif.Job(c, lif.Params(gain=P.gain, refractory_input="accumulate"), 300.0, [sweet], 1),
        lif.Job(c, fitted, 300.0, [ramp], 2),
        lif.Job(c, lif.Params(gain=P.gain, **RULES), 300.0, [sweet], 1),
        lif.Job(c, lif.Params(gain=P.gain, v_th=-40.0, release=0.8), 300.0, [ramp], 2),
        lif.Job(c, lif.Params(gain=2 * P.gain, release=0.1, tau_rec=100.0), 300.0, [sweet], 1),
    ]
    out = gpu.run_many(c, jobs, precision="f64")
    # Release 0.5 with tau_rec 500 depletes the GRN synapses to about 4% under 100 Hz sugar, so
    # the RULES jobs barely propagate; release 0.1 with tau_rec 100 halves them: job 5 propagates.
    assert out[0].neuron.size > 1000
    assert out[5].neuron.size > out[0].count(sugar, 0, 300) + 500
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert pairs(got) == pairs(cpu(job))


@pytest.mark.parametrize("p", [FULL, FULL_RULES])
def test_f64_matches_cpu_on_the_full_graph_for_the_gate_trials(
    full: connectome.Connectome, p: lif.Params, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With both slow routes in force: GABA-B, the terminals' division, the ORN's two components."""
    # Three distinct inhibitory reversals across the graph, the Kenyon cells' declared one among
    # them, so the `E_I` table field is held against the CPU column at a value that is not E_I.
    monkeypatch.setattr(lif, "ROUTES", lif.ROUTES | lif.GABA_B_ROUTES | {
        (("class", "olfactory"), ("class", "ALPN")): (1.4, 0.6)
    })  # fmt: skip
    monkeypatch.setattr(lif, "GS", {("class", "ALPN"): 120.0})
    monkeypatch.setattr(lif, "DEPRESSION", {("class", "olfactory"): (0.23, 1006.0, 0.09, 629.0)})
    monkeypatch.setattr(lif, "E_I_FAMILY", lif.E_I_FAMILY | {("class", "ALPN"): -85.0})
    monkeypatch.setattr(lif, "TAU_I", {("class", "ALPN"): 20.0})  # `agi` apart from `ag`
    e_i = lif.rules(full, p)["e_i"]
    assert sorted(np.unique(e_i).tolist()) == [-85.0, lif.E_I_FAMILY[("class", "Kenyon_Cell")],
                                               lif.E_I]  # fmt: skip
    assert (lif.routed(full)[1] < 0).sum() > 100_000
    assert (lif.routed(full)[1] > 0).sum() > 30_000  # the 33,821 ORN-to-PN edges
    assert lif.baseline_ms(full, p) == 5 * lif.TAU_GB
    jobs = reflexes.trials(full, p, 0)
    out = gpu.run_many(full, jobs, precision="f64")
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert pairs(got) == pairs(cpu(job))


def test_a_session_split_in_two_launches_matches_the_whole_and_lif_run_in_f64(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The device state, the ring and the block phase carry across a launch off a boundary."""
    from learn2fly.core import parallel  # noqa: PLC0415 - the session's backend
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test

    monkeypatch.setattr(parallel, "PRECISION", "f64")
    p = replace(FULL_RULES, release=0.1, tau_rec=100.0)
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 100, 300)
    probe = [encoders.gf(full), int(full.select(["KCab-m"])[0]), int(full.select(["APL"])[0])]
    whole, split = session.Session(full, p, [0, 3]), session.Session(full, p, [0, 3])
    a = whole.run(300, [sweet], probe=probe)
    b = split.run(300, [sweet], probe=probe, launch_ms=613.7)  # 6,137 steps: inside the baseline
    first = cpu(lif.Job(full, p, 300, [sweet], 0, probe))
    assert a[0].neuron.size > 1000
    assert pairs(a[0]) == pairs(first)
    assert np.allclose(a[0].v, first.v, atol=1e-9)
    for got, want in zip(b, a, strict=True):  # f64 sums land in the atomics' order
        assert pairs(got) == pairs(want)
        np.testing.assert_allclose(got.v, want.v, rtol=0, atol=1e-12)
    a2, b2 = whole.run(150, probe=probe), split.run(150, probe=probe, launch_ms=61.3)
    assert a2[1].t_ms.min() >= 300
    assert a2[1].v.shape == (3, 1500)
    for got, want in zip(b2, a2, strict=True):
        assert pairs(got) == pairs(want)
        np.testing.assert_allclose(got.v, want.v, rtol=0, atol=1e-12)


def test_f32_is_the_same_across_batch_widths_launch_splits_and_calls(
    full: connectome.Connectome,
) -> None:
    """batch.h's fixed-point sums: a run's record and probes do not depend on delivery order."""
    # Two float terms commute, so order shows only where a lane sums three or more events in a
    # step: the MBONs under a cue, each with thousands of KC inputs.
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test
    from learn2fly.learning import conditioning, learning  # noqa: PLC0415 - the circuit, the cue

    circ = conditioning.circuit(full)
    p, ms = reflexes.PARAMS, 600.0
    comp = learning.comps(full, circ)
    head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 300.0, None, p)
    stims = learning.tonic_stimuli(comp, circ.sub.n, ms, head)
    probe = conditioning.probe(circ)

    def run(seeds: list[int], launch_ms: float | None = None) -> list[lif.Spikes]:
        return session.Session(circ.sub, p, seeds).run(ms, stims, probe=probe, launch_ms=launch_ms)

    three = run([0, 3, 5])
    runs = {"again": run([0, 3, 5]), "split": run([0, 3, 5], 61.3), "alone": [None, *run([3])]}
    assert three[1].neuron.size > 1000
    for name, got in runs.items():
        for k in range(1, 2 if name == "alone" else 3):
            assert pairs(got[k]) == pairs(three[k]), (name, k)
            assert (got[k].v == three[k].v).all() and (got[k].g == three[k].g).all(), (name, k)


def test_f64_matches_cpu_with_a_random_efficacy_on_a_plastic_set(
    sub5k: connectome.Connectome,
) -> None:
    """The factor multiplies the float32 weight before the gain on both kernels, spike for spike."""
    c = sub5k
    sugar = c.select(reflexes.SUGAR)
    p = lif.Params(gain=P.gain, release=0.1, tau_rec=100.0)
    sweet = Stimulus(sugar, 100.0, 20.0, 300.0)
    busy = int(np.argsort(-np.bincount(cpu(lif.Job(c, p, 300.0, [sweet], 1)).neuron))[0])
    run = lif.prepare(c, p, [sweet], 300.0, 1, [busy])
    edges = np.concatenate([np.arange(c.ptr[i], c.ptr[i + 1]) for i in sugar])  # the GRNs' edges
    rng = np.random.default_rng(0)
    factor = rng.uniform(0.02, 4.0, edges.size).astype(np.float32)
    runs = [run, run._replace(plastic=(edges, factor)),
            run._replace(plastic=(edges, np.ones_like(factor)))]  # fmt: skip
    got, _ = gpu.launch(c, runs, precision="f64")
    for r, g in zip(runs, got, strict=True):
        want, _ = lif.launch(c, r)
        assert pairs(g) == pairs(want)
        np.testing.assert_allclose(g.v, want.v, rtol=0, atol=1e-9)
        np.testing.assert_allclose(g.g, want.g, rtol=0, atol=1e-12)
    assert pairs(got[0]) == pairs(got[2])  # a unit factor is no factor
    assert pairs(got[0]) != pairs(got[1])  # the random one changes the brain
    with pytest.raises(ValueError, match="one edge array"):
        gpu.launch(c, [runs[1], run._replace(plastic=(edges.copy(), factor))], precision="f64")


def test_rule_table_has_one_column_per_distinct_rule_set(
    sub5k: connectome.Connectome,
) -> None:
    params = [lif.Params(gain=P.gain, tau_m=t) for t in (20.0, 15.0, 15.0, 10.0)]
    params.append(lif.Params(gain=P.gain, release=0.3, tau_rec=200.0))
    jobs = [job for p in params for job in reflexes.trials(sub5k, p, 0)]
    table, col = gpu.rule_tables(sub5k, jobs, "f64")
    assert table.shape == (sub5k.n, 4, len(gpu.FIELDS))
    assert len(set(col)) == 4
    n = reflexes.TRIALS
    assert col[n : 2 * n] == col[2 * n : 3 * n]  # the two tau_m 15 candidates share a column
    for k, p in enumerate(params):
        rules = lif.rules(sub5k, p)
        for f, name in enumerate(gpu.FIELDS):
            assert (table[:, col[n * k], f].cpu().numpy() == rules[name]).all(), name
    assert (table[:, col[0], 0].cpu().numpy() == lif.resistance(sub5k)).all()
    rules = lif.rules(sub5k, params[-1])
    assert (rules["release"] == 0.3).sum() > 0.9 * sub5k.n  # the default, except the ORNs


def test_each_run_gets_its_own_params(full: connectome.Connectome) -> None:
    mixed = replace(FULL, inh_ratio=1.82, tau_m=28.1, tau_s=9.1, refractory=2.69)
    typed = replace(FULL_RULES, inh_ratio=3.94, tau_s=7.7, refractory=4.24)
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    jobs = [lif.Job(full, p, 1000, [sweet], 0) for p in (FULL, mixed, typed)]
    out = gpu.run_many(full, jobs, precision="f64")
    assert len({len(pairs(g)) for g in out}) == 3  # three different brains
    for job, got in zip(jobs, out, strict=True):
        assert pairs(got) == pairs(cpu(job))


def test_the_baseline_precedes_every_run_on_both_kernels(
    full: connectome.Connectome,
) -> None:
    """The ORNs spike at their rate before 0 ms, and the f64 GPU agrees with the CPU throughout."""
    p = replace(FULL_RULES, release=0.1, tau_rec=100.0)
    probe = [
        encoders.gf(full),
        int(reflexes.relays(full)["relay_exc_hz"][0]),  # a sugar relay: ge nonzero under sugar
        int(full.select(["APL"])[0]),
    ]
    job = lif.Job(full, p, 300, [Stimulus(full.select(reflexes.SUGAR), 100, 100, 300)], 0, probe)
    got = gpu.run_many(full, [job], precision="f64")[0]
    want = cpu(job)
    baseline = lif.baseline_ms(full, p)
    assert pairs(got) == pairs(want)
    assert got.v.shape == (3, 3000)
    assert np.allclose(got.v, want.v, atol=1e-9)
    assert got.g.shape == (3, 4, 3000)
    assert np.allclose(got.g, want.g, atol=1e-12)
    assert got.g[1, 0].max() > 0  # the relay's excitatory conductance under sugar
    assert got.count(np.array(probe[2:]), -baseline, 300) == 0  # APL never spikes
    orns = full.select(["ORN_DM6", "ORN_VM2", "ORN_DA1"])
    want_hz = lif.spontaneous(full)[orns].mean()  # the types' Dweck rates, 9.1 and 3.7 Hz
    assert abs(got.rate(orns, -baseline, 0) - want_hz) < 0.1 * want_hz
    assert got.rate(orns, 0, 300) > 0.8 * want_hz
    central = np.flatnonzero(lif.spontaneous(full) == 0)
    assert got.count(central, -baseline, 0) > 0  # the baseline is not silent
    assert got.t_ms.min() >= -baseline


def test_a_run_past_a_cap_is_censored_alone_with_its_records_kept(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    hot = lif.Params(gain=0.97, inh_ratio=0.27, tau_m=14.5, tau_s=12.0, refractory=1.0)
    jobs = [lif.Job(full, FULL, 1000, [sweet], 0), lif.Job(full, hot, 1000, [sweet], 0)]
    download = gpu.torch.Tensor.cpu

    def bounded(tensor, *args, **kwargs):
        assert tensor.ndim <= 2, "one busy run must not pad every run's host records"
        return download(tensor, *args, **kwargs)

    monkeypatch.setattr(gpu.torch.Tensor, "cpu", bounded)
    out = gpu.run_many(full, jobs)
    assert not out[0].censored
    assert out[1].censored
    assert out[1].t_ms.size > 10_000  # the records to the cap, a lower bound on the count
    assert out[1].t_ms.max() < 1000


def test_f32_keeps_the_gate_outcomes(full: connectome.Connectome) -> None:
    """Float32 is the production mode: same pass or fail per check as the CPU kernel, 3 seeds."""
    for seed in range(3):
        p = FULL_RULES
        jobs = reflexes.trials(full, p, seed)
        want = reflexes.checks(reflexes.numbers(full, p, [cpu(j) for j in jobs]))
        got = reflexes.checks(reflexes.numbers(full, p, gpu.run_many(full, jobs)))
        values = [(c.label, c.value) for c in got]
        assert [c.ok for c in got] == [c.ok for c in want], (seed, values)


def test_small_graph_closed_forms_hold_in_both_precisions(fan_in: Callable) -> None:
    """Three inhibitory ratios, and a driven cell whose forced spike lands on its own crossing."""
    from tests.test_lif import DELIVERED, response  # noqa: PLC0415 - the chain's closed form
    from tests.test_lif import P as CHAIN  # noqa: PLC0415 - the chain's params

    c = fan_in([600, -200])
    force = Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    params = [lif.Params(gain=P.gain, inh_ratio=r) for r in (0.5, 1.0, 2.0)]
    jobs = [lif.Job(c, p, 100.0, [force], 0) for p in params]
    hot = replace(CHAIN, release=0.2)
    g = hot.gain * lif.G_SYN
    _, crossings = response(600 * g, 200 * g, hot, lif.resistance(c)[2], 300)
    at = DELIVERED + 1 + crossings[0]
    hot_force = Stimulus(np.array([0, 1]), CHAIN.force_rate(), 10.0, 10.0 + CHAIN.dt)
    unaided = cpu(lif.Job(c, hot, 100.0, [hot_force], 0))
    assert (at, 2) in pairs(unaided), "the cell must cross unaided, or nothing collides"
    own = Stimulus(np.array([2]), FORCE_EVERY_STEP, at * P.dt, (at + 1) * P.dt, driven=True)
    jobs.append(lif.Job(c, hot, 100.0, [force, own], 0))
    for precision in ("f64", "f32"):
        out = gpu.run_many(c, jobs, precision=precision)
        for job, got in zip(jobs, out, strict=True):
            assert pairs(got) == pairs(cpu(job))
        assert pairs(out[-1]).count((at, 2)) == 1  # the collision is one event on both kernels


def test_a_lane_past_the_line_s_slots_spills_exactly() -> None:
    """Forty senders each forced at its own step of one block onto one cell: the target's
    line holds seven keys and the rest land in the dense entries, on both kernels."""
    import pandas as pd  # noqa: PLC0415 - the graph's table

    from learn2fly.core import connectome  # noqa: PLC0415 - built by hand, past the fixture's shape

    k = 40  # 20 excitatory then 20 inhibitory senders, at 40 distinct (step, route) keys
    assert k > 5 * gpu.SLOTS
    c = connectome.Connectome(
        np.arange(k + 2).clip(max=k), np.full(k, k, np.int32),
        np.array([300.0] * 20 + [-300.0] * 20, np.float32),
        pd.DataFrame({"bodyId": range(k + 1), "type": "none",
                      "nt": ["acetylcholine"] * 20 + ["gaba"] * 20 + ["acetylcholine"]}),
        np.full(k + 1, lif.R_X_N / 0.075),
    )  # fmt: skip
    stims = [Stimulus(np.array([i]), FORCE_EVERY_STEP, 10.0 + (i % 18) * P.dt,
                      10.0 + (i % 18 + 1) * P.dt) for i in range(k)]  # fmt: skip
    stims += [Stimulus(np.array([i]), FORCE_EVERY_STEP, 12.0 + (i % 18) * P.dt,
                       12.0 + (i % 18 + 1) * P.dt) for i in range(k)]  # fmt: skip
    job = lif.Job(c, lif.Params(gain=0.05), 60.0, stims, 0, [k])
    want = cpu(job)
    assert want.g[0, 0].max() > 0 and want.g[0, 1].max() > 0  # both routes reached the target
    for precision in ("f64", "f32"):
        got = gpu.run_many(c, [job] * 3, precision=precision)
        for run in got:
            assert pairs(run) == pairs(want)
            tol = 1e-12 if precision == "f64" else 1e-4  # f32 against the f64 CPU
            assert np.abs(run.v - want.v).max() <= tol
            assert np.abs(run.g - want.g).max() <= tol


def test_graded_conductance_matches_cpu_in_a_mixed_batch_and_split_session(
    fan_in: Callable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from learn2fly.core import parallel  # noqa: PLC0415 - the session's backend
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test

    c = fan_in([-20])
    c.neurons.loc[0, "type"] = "APL"
    p = lif.Params(gain=1)
    lights = [Stimulus(np.array([0]), 0, 2, 42, conductance_ns=g) for g in (3.0, 10.0)]
    jobs = [
        lif.Job(c, p, ms, stimuli, 0, [0, 1])
        for ms, stimuli in ((50, []), (80, lights[:1]), (60, lights[1:]))
    ]
    for got, job in zip(gpu.run_many(c, jobs, precision="f64"), jobs, strict=True):
        want = cpu(job)
        assert pairs(got) == pairs(want)
        np.testing.assert_allclose(got.v, want.v, rtol=0, atol=1e-12)
        assert got.neuron.size == 0
    monkeypatch.setattr(parallel, "PRECISION", "f64")
    table_calls = []
    resolve = gpu.rule_tables

    def counted(*args, **kwargs):
        table_calls.append(1)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(gpu, "rule_tables", counted)
    brain = session.Session(c, p, [0])
    got = brain.run(60, lights[1:], probe=[0, 1], launch_ms=1003.7)[0]
    np.testing.assert_allclose(got.v, cpu(jobs[-1]).v, rtol=0, atol=1e-12)
    assert len(table_calls) == 1  # intrinsic tables are invariant within one experience
    brain.run(1.0)
    assert len(table_calls) == 2  # the next experience resolves any intervening rule changes


def test_light_batch_is_assembled_on_the_card(fan_in, monkeypatch):
    c = fan_in([10.])
    run = lif.prepare(c, P, [Stimulus(np.array([0]), 0., 0., 20., conductance_ns=3.)], 20., 0, [])
    zeros = np.zeros

    def bounded(shape, *args, **kwargs):
        assert not isinstance(shape, tuple) or len(shape) != 3, "light batch allocated on host"
        return zeros(shape, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "zeros", bounded)
        ctx = gpu.prepare(c, [run, run], precision="f64")
    assert ctx.drive_g.is_cuda
    np.testing.assert_array_equal(ctx.drive_g[:, :, 0].cpu().numpy(), run.drive_g)
    assert gpu.torch.equal(ctx.drive_g[:, :, 0], ctx.drive_g[:, :, 1])


def test_forced_spike_buckets_stay_on_the_card(fan_in, monkeypatch):
    c = fan_in([10.])
    run = lif.prepare(c, P, [Stimulus(np.array([0]), FORCE_EVERY_STEP, 0., 20.)], 20., 0, [])
    ctx = gpu.prepare(c, [run, run])
    download = gpu.torch.Tensor.cpu

    def bounded(tensor, *args, **kwargs):
        assert tensor.numel() <= 2 * len(ctx.params), "raster copied to host"
        return download(tensor, *args, **kwargs)

    def no_scan(*args, **kwargs):
        pytest.fail("event lookup must not scan and prefix-sum the full timestep grid")

    with monkeypatch.context() as patch:
        patch.setattr(gpu.torch.Tensor, "cpu", bounded)
        patch.setattr(gpu.torch, "repeat_interleave", no_scan)
        offsets, lanes, bits = gpu.bucketed(ctx, (run.trial0, run.trial0 + 4), 17)
    assert offsets.tolist() == [0, 2, 8]
    assert lanes.tolist() == [0, 1, 0, 0, 0, 1, 1, 1]
    assert bits.tolist() == [1 << k for k in (53, 53, 36, 37, 38, 36, 37, 38)]


def test_a_context_launched_in_windows_matches_one_launch_and_scatters_efficacy(
    sub5k: connectome.Connectome,
) -> None:
    """The experience resident once, its launches windows of it; the efficacy updated in place."""
    c = sub5k
    sugar = c.select(reflexes.SUGAR)
    p = lif.Params(gain=P.gain, release=0.1, tau_rec=100.0)
    sweet = Stimulus(sugar, 100.0, 20.0, 300.0)
    busy = int(np.argsort(-np.bincount(cpu(lif.Job(c, p, 300.0, [sweet], 1)).neuron))[0])
    run = lif.prepare(c, p, [sweet], 300.0, 1, [busy])
    edges = np.concatenate([np.arange(c.ptr[i], c.ptr[i + 1]) for i in sugar])  # the GRNs' edges
    factor = np.random.default_rng(0).uniform(0.02, 4.0, edges.size).astype(np.float32)
    runs = [run._replace(plastic=(edges, np.ones_like(factor))),
            run._replace(plastic=(edges, factor))]  # fmt: skip
    whole, _ = gpu.launch(c, runs, precision="f64")
    ctx = gpu.prepare(c, runs, precision="f64")
    assert ctx.force_ptr.shape == (2, run.steps + 1) and ctx.t_max == run.steps
    cuts = (0, 6137, 6138, run.steps)  # a window boundary inside the baseline, off a block
    pieces = [gpu.launch(c, runs, precision="f64", context=ctx, window=(a, b))[0]
              for a, b in zip(cuts[:-1], cuts[1:], strict=True)]  # fmt: skip
    assert ctx.launches == 3 and ctx.state.step == run.steps
    for k, want in enumerate(whole):
        got = []
        for a, b, piece in zip(cuts[:-1], cuts[1:], pieces, strict=True):
            # the window's own trial start, clipped into it as `gpu.launch` and `run_of` clip it:
            # a window wholly inside the baseline carries its whole width, not the trial's distance
            trial0 = int(np.clip(run.trial0 - a, 0, b - a))
            got += [(int(t), int(i)) for t, i in zip(
                np.rint(piece[k].t_ms / P.dt).astype(int) + trial0 + a - run.trial0,
                piece[k].neuron, strict=True,
            )]  # fmt: skip
        assert sorted(got) == pairs(want)
        np.testing.assert_allclose(np.concatenate([piece[k].v for piece in pieces], 1), want.v,
                                   rtol=0, atol=1e-12)  # fmt: skip
        np.testing.assert_allclose(np.concatenate([piece[k].g for piece in pieces], 2), want.g,
                                   rtol=0, atol=1e-12)  # fmt: skip
    assert pairs(whole[0]) != pairs(whole[1])
    with pytest.raises(ValueError, match="window"):
        gpu.launch(c, runs, precision="f64", context=ctx, window=(0, run.steps + 1))
    # the scatter: the unit run given the random factor on every other edge equals a fresh
    # launch carrying that factor, and given it everywhere equals the second run
    half = np.where(np.arange(edges.size) % 2 == 0, factor, np.float32(1.0))
    fresh, _ = gpu.launch(c, [run._replace(plastic=(edges, half))], precision="f64")
    ctx = gpu.prepare(c, runs[:1], precision="f64")
    cols = np.arange(0, edges.size, 2)
    got, _ = gpu.launch(c, runs[:1], precision="f64", context=ctx, window=(0, run.steps),
                        eff_updates=[(cols, factor[cols])])  # fmt: skip
    assert pairs(got[0]) == pairs(fresh[0])
    np.testing.assert_allclose(got[0].v, fresh[0].v, rtol=0, atol=1e-12)
    assert (ctx.eff[:, 0].cpu().numpy() == half).all()
    ctx = gpu.prepare(c, runs[:1], precision="f64")
    got, _ = gpu.launch(c, runs[:1], precision="f64", context=ctx, window=(0, run.steps),
                        eff_updates=[(np.arange(edges.size), factor)])  # fmt: skip
    assert pairs(got[0]) == pairs(whole[1])
    np.testing.assert_allclose(got[0].v, whole[1].v, rtol=0, atol=1e-12)


def test_sleeping_lanes_read_back_their_state_exactly_and_wake_on_input(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Part B's S4: a lane at a fixed point is skipped, which is the identity on it."""
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test

    awake = lambda state: ((state.mask & gpu.M_AWAKE) != 0).any(0)  # noqa: E731 - either parity
    c = fan_in([600.0])
    brain = session.Session(c, P, [0])
    brain.run(100.0)  # every cell at its rest: the first block puts the whole batch to sleep
    state = brain.state
    assert int(awake(state).sum()) == 0
    before = state.copy()
    brain.run(200.0)
    for name in ("v", "ge", "gi", "ref", "x", "mask"):
        assert (getattr(brain.state, name) == getattr(before, name)).all(), name
    kick = Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    got = brain.run(50.0, [kick], probe=[1])
    assert pairs(got[0]) == [(3100, 0)]  # 300 ms of session time, then the kick at 10 ms
    assert got[0].g[0, 0].max() > 0  # the sleeper woke to its input
    assert awake(brain.state).tolist() == [[False], [True]]  # and is still relaxing
    monkeypatch.setenv("L2F_AWAKE", "1")  # with every lane integrated, the same bytes
    twin = session.Session(c, P, [0])
    twin.run(100.0)
    twin.run(200.0)
    same = twin.run(50.0, [kick], probe=[1])
    assert pairs(same[0]) == pairs(got[0])
    assert (same[0].v == got[0].v).all() and (same[0].g == got[0].g).all()
    assert awake(twin.state).tolist() == [[False], [True]]


def test_f32_bytes_do_not_depend_on_the_sleep(
    sub5k: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """L2F_AWAKE=1 integrates every lane every block; the records and probes are the same."""
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test

    c = sub5k
    sweet = Stimulus(c.select(reflexes.SUGAR), 100.0, 20.0, 200.0)
    probe = [int(reflexes.relays(c)["relay_exc_hz"][0]), int(c.select(reflexes.SUGAR)[0])]

    def run() -> list[lif.Spikes]:
        brain = session.Session(c, P, [0, 1])
        brain.run(200.0, [sweet])
        return brain.run(200.0, [sweet], probe=probe, launch_ms=61.3)

    slept = run()
    monkeypatch.setenv("L2F_AWAKE", "1")
    awake = run()
    assert slept[0].neuron.size > 1000
    for a, b in zip(slept, awake, strict=True):
        assert pairs(a) == pairs(b)
        assert (a.v == b.v).all() and (a.g == b.g).all()


def test_the_lane_kind_follows_the_state_and_the_guards_hold(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A carried gs without a route makes a FULL lane; the plan's guards raise."""
    from types import SimpleNamespace  # noqa: PLC0415 - a rule stand-in with the one field read

    c = fan_in([10.0])
    run = lif.prepare(c, P, [], 50.0, 0)
    ctx = gpu.prepare(c, [run])
    assert ctx.kind.sum().item() == 0  # two plain cells
    ctx.state.gs[1, 0] = 1e-3
    again = gpu.prepare(c, [run], state=ctx.state)
    assert again.kind[:, 0].tolist() == [False, True]
    assert ((again.state.mask & gpu.M_FULL) != 0)[0, :, 0].tolist() == [False, True]
    with pytest.raises(ValueError, match="inbox holds"):
        gpu.prepare(c, [lif.prepare(c, replace(P, delay=2.1), [], 50.0, 0)])
    monkeypatch.setattr(lif, "E_E", 1.0)
    with pytest.raises(ValueError, match="E_E"):
        gpu.prepare(c, [run])
    monkeypatch.setattr(lif, "E_E", 0.0)
    hot = lif.prepare(c, replace(P, release=0.5), [], 50.0, 0)
    plastic = hot._replace(plastic=(np.array([0]), np.ones(1, np.float32)))
    with pytest.raises(ValueError, match="plastic sender"):
        gpu.prepare(c, [plastic], rule=SimpleNamespace(bulk=False))


def test_a_batch_wider_than_the_cta_and_a_burst_past_its_queue_keep_their_bytes(
    fan_in: Callable,
) -> None:
    """Two graded senders at 300 runs, and 700 cells forced at once at 100 runs, run by run."""
    # Two regressions from part B: the graded drives loaded one per thread stopped at the CTA's
    # 512 threads, so past 256 runs a second sender's targets gathered a stale drive; and the
    # scatter's pair offsets were not monotone once a CTA queued more than 512 spikes a block.
    import pandas as pd  # noqa: PLC0415 - the graphs' tables

    from learn2fly.core import connectome  # noqa: PLC0415 - built by hand, past the fixture's shape

    # cells 0 and 1 drive two APLs (2, 3) and the target 4, which the APLs inhibit in turn
    c = connectome.Connectome(
        np.array([0, 3, 6, 7, 8, 8]), np.array([2, 3, 4, 2, 3, 4, 4, 4], np.int32),
        np.array([600, 600, 600, 600, 600, 600, -300, -300], np.float32),
        pd.DataFrame({"bodyId": range(5), "type": ["a", "b", "APL", "APL", "e"],
                      "nt": ["acetylcholine"] * 2 + ["gaba"] * 2 + ["acetylcholine"]}),
        np.full(5, lif.R_X_N / 0.075),
    )  # fmt: skip
    kick = Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 5.0, 5.0 + P.dt)
    hot = lif.Params(gain=1.0)
    wide = gpu.run_many(c, [lif.Job(c, hot, 60.0, [kick], 0, [4])] * 300)
    narrow = gpu.run_many(c, [lif.Job(c, hot, 60.0, [kick], 0, [4])] * 12)
    assert wide[299].neuron.size > 0 and wide[299].g[0, 1].max() > 0  # the APLs inhibit 4
    for k in (0, 11, 255, 256, 299):
        assert pairs(wide[k]) == pairs(narrow[0])
        assert (wide[k].v == narrow[0].v).all() and (wide[k].g == narrow[0].g).all()
    k = 700  # every cell onto the last, so 700 lanes a run fire at once under the burst
    burst = connectome.Connectome(
        np.arange(k + 2).clip(max=k), np.full(k, k, np.int32), np.full(k, 10.0, np.float32),
        pd.DataFrame({"bodyId": range(k + 1), "type": "none", "nt": "acetylcholine"}),
        np.full(k + 1, lif.R_X_N / 0.075),
    )  # fmt: skip
    every = Stimulus(np.arange(700), FORCE_EVERY_STEP, 2.0, 6.0)
    probe = np.r_[np.arange(300), 700]  # probed cells are FULL lanes, so both queues fill
    got = gpu.run_many(burst, [lif.Job(burst, P, 30.0, [every], 0, probe)] * 100)
    one = gpu.run_many(burst, [lif.Job(burst, P, 30.0, [every], 0, probe)])[0]
    assert one.count(np.arange(700), 0, 30) == 700 * 40
    for k in (0, 50, 99):
        assert pairs(got[k]) == pairs(one)
        assert (got[k].v == one.v).all() and (got[k].g == one.g).all()


def test_the_kernel_keeps_its_registers_and_its_lanes_spill_nothing() -> None:
    """ptxas on kernel.cu: the network kernel at 128 registers, its two lanes spilling nothing."""
    # Part B's S0 gate. The two `__noinline__` lane functions carry the whole network, and a
    # spill there goes to L2 once shared memory has squeezed L1 (gpu-findings.md), so each is
    # pinned at today's figure; a rule kernel that spills is one whose frame outgrew the card.
    import re  # noqa: PLC0415 - the gate's parser
    import subprocess  # noqa: PLC0415 - nvcc, the same one that built the extension

    gpu.ext()  # imports the MSVC environment nvcc needs
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(  # noqa: S603 - our own toolkit path, no user input
            [gpu.CUDA + "/bin/nvcc.exe", "-arch=sm_120", "-cubin", "-O3", "-fmad=false",
             "-std=c++17", "-Xptxas", "-v", str(gpu.SRC / "kernel.cu"), "-o", tmp + "/k.cubin"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
    text = out.stdout + out.stderr
    spills = {  # every function with its own frame: name -> (spill stores, spill loads)
        m.group(1): (int(m.group(2)), int(m.group(3)))
        for m in re.finditer(r"Function properties for (\S+)\n\s*\d+ bytes stack frame, "
                             r"(\d+) bytes spill stores, (\d+) bytes spill loads", text)
    }  # fmt: skip
    registers = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"Compiling entry function '(\w+)'.*?Used (\d+) registers", text, re.S)
    }
    assert registers["_Z9step_loopIfEv5BatchIT_E"] == 128
    assert registers["_Z9step_loopIdEv5BatchIT_E"] == 128
    lanes = {"_Z4laneIfLb0EEvR4SmemIT_Ei": (0, 0), "_Z4laneIfLb1EEvR4SmemIT_Ei": (0, 0)}
    for name, budget in lanes.items():
        assert spills[name] <= budget, (name, spills[name])
    for name, at in spills.items():
        if "rule_block" not in name and "step_loop" not in name and "lane" not in name \
                and "send_alone" not in name and "group_block" not in name:  # fmt: skip
            assert at == (0, 0), (name, at)
