"""Boundary spikes, effective conductance, and the exact affine resting point."""

import json
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import lif
from learn2fly.learning import learning, plasticity


def test_native_targets_keep_recorded_types_separate_from_transferred_rates(full):
    from learn2fly.learning import baseline

    got = baseline.targets(full, "native").set_index("type")
    assert np.isclose(got.loc["PPL101", "target_hz"], 20.09)
    assert np.isclose(got.loc["MBON11", "target_hz"], 37.16625)
    assert got.loc["PAM08", "target_hz"] == learning.TONIC["dan_hz"]
    assert np.isnan(got.loc["PAM08", "fano"])


def test_measurement_duration_controls_inputs_counts_and_rate(fan_in, monkeypatch):
    from types import SimpleNamespace

    from learn2fly.learning import baseline

    c = fan_in([0.])

    def recorded(jobs):
        assert all(j.duration_ms == 10000. and j.stimuli[0].t1_ms == 10000. for j in jobs)
        return [lif.Spikes(np.array([5500., 6500.]), np.zeros(2, np.int32), c.n, False) for j in jobs]

    monkeypatch.setattr(baseline.parallel, "run_many", recorded)
    got = baseline.measured(c, lif.Params(gain=1.), ["a"], SimpleNamespace(kcs=np.array([0])), seconds=10.)
    assert got.rate_hz.iloc[0] == .2 and got.seconds.iloc[0] == 10.


@pytest.mark.parametrize("sign", [1, -1])
def test_a_boundary_node_reaches_only_its_own_cell(fan_in, sign):
    from learn2fly.learning import baseline

    c = fan_in([0, 0])
    table = pd.DataFrame({"type": ["a", "b"], "lambda_hz": [1., 1.],
                          "weight": [100., 100.], "sign": [sign, sign]})
    graph = baseline.boundary(c, table)
    assert graph.n == 5 and graph.reference is c
    assert graph.post[-2:].tolist() == [0, 1]
    assert lif.spontaneous(graph).tolist() == [0., 0., 0., 1., 1.]
    p = lif.Params(gain=1.)
    stimulus = lif.Stimulus(np.array([3]), p.force_rate(), 2., 2.1)
    s = lif.launch(graph, lif.prepare(graph, p, [stimulus], 15., 0, [0, 1]))[0]
    assert s.v[0].max() > -51 if sign > 0 else s.v[0].min() < -52
    assert np.all(s.v[1] == -52)


def test_rule_factor_is_one_at_its_declared_rest():
    comp = learning.one_kc(1, 1)
    rule = plasticity.Rule.new(comp, 1)
    rule.w[:] = 3.25
    rule.normalizer = 3.25
    rule.refresh()
    assert np.array_equal(rule.factor(0), np.ones(comp.edges.size, np.float32))
    rule.w[:] = 6.5
    rule.refresh()
    assert np.array_equal(rule.factor(0), np.full(comp.edges.size, 2., np.float32))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("launch_ms", [None, 10.])
def test_boundary_feedback_stays_live_in_run_in_rest_and_silent_trial(full, monkeypatch, native, launch_ms):
    from learn2fly.core import session
    from learn2fly.learning import benchmark, conditioning, interference
    from learn2fly.validation import reflexes

    monkeypatch.setattr(learning, "BOUNDARY", {} if native else None)
    monkeypatch.setattr(benchmark, "LAUNCH_MS", launch_ms)
    circ = conditioning.circuit(full)
    rule = plasticity.Rule.new(learning.comps(full, circ), 1)
    cue = interference.Cue("a", learning.cue_cells(circ), lambda *args: [])
    resolutions = []

    def capture(brain, ms, *args, **kwargs):
        resolutions.append(kwargs.get("launch_ms"))
        brain.t_ms += ms
        if len(resolutions) == 4:
            raise RuntimeError("captured trial tail")
        return [lif.Spikes(np.empty(0), np.empty(0, np.int32), circ.sub.n, False)]

    monkeypatch.setattr(session.Session, "run", capture)
    runner = benchmark.individuals(circ, reflexes.PARAMS, rule, {"a": cue}, 1, 0, "resolution")
    benchmark.run(runner, [benchmark.Step("rest")], None, {}, None)
    runner.tonic = False
    with pytest.raises(RuntimeError, match="captured trial tail"):
        runner.trial("a", "test", launch_ms=launch_ms)
    assert resolutions == ([launch_ms or learning.FINE_MS] * 4 if native else [None, None, launch_ms, None])


@pytest.mark.parametrize("block", ["stages", "stream", "launch"])
def test_final_codes_use_the_same_apl_strength_as_the_learning_circuit(full, monkeypatch, block):
    from learn2fly.learning import baseline, benchmark, loop
    from learn2fly.mushroom_body import kenyon

    sub, _, _ = kenyon.mushroom_body(full)
    p = baseline.reflexes.PARAMS
    edges = np.concatenate([np.arange(sub.ptr[i], sub.ptr[i+1]) for i in sub.select(["APL"])])
    edges = edges[np.isin(sub.post[edges], loop.mbons(sub))]

    def checked(graph, params):
        assert np.array_equal(graph.weight[edges], sub.weight[edges] / 2)
        raise RuntimeError("code graph checked")

    monkeypatch.setattr(benchmark, "codes", checked)
    monkeypatch.setattr(baseline, "stage", lambda *a, **kw: nullcontext((full, sub, p)))
    monkeypatch.setattr(baseline, "STAGES", ("result",))
    calls = {"stages": lambda: baseline.stages(full, "offset-class"),
             "stream": lambda: baseline.stream(full, "offset-class", 1, ("result",)),
             "launch": lambda: baseline.launch(full, sub, p)}
    with pytest.raises(RuntimeError, match="code graph checked"):
        calls[block]()


def test_fixed_point_composes_the_maps_in_time_order():
    # w -> .5w + 1, then w -> .25w + 2: w -> .125w + 2.25, fixed point 18/7.
    alpha, beta = learning.compose_affine((1., 0.), (.5, 1.))
    alpha, beta = learning.compose_affine((alpha, beta), (.25, 2.))
    assert alpha == .125 and beta == 2.25
    assert learning.affine_rest(alpha, beta) == 18/7


@pytest.mark.parametrize("initial", [None, [-2., 0.]])
def test_boundary_fit_keeps_other_inputs_fixed_during_each_bracket(initial):
    from learn2fly.learning.baseline import solve_weights

    def rates(w):
        return np.maximum([3 + w[0] - 4*w[1], w[1]], 0.)

    weights = solve_weights(rates, np.ones(2), initial=initial, bracket=(-4., 4.), steps=14)
    assert np.allclose(rates(weights), [1., 1.], atol=.002)


def test_final_boundary_reports_a_lost_baseline():
    from learn2fly.learning.baseline import resting_checks

    measured = pd.DataFrame({"type": ["MBON14"], "rate_hz": [41.575]})
    spec = {"targets": [{"type": "MBON14", "target_hz": 15.47375}]}
    checks = resting_checks(measured, spec)
    assert len(checks) == 1 and checks[0][1] is False


def test_final_level_rejects_a_boundary_calibrated_at_another_strength(tmp_path, monkeypatch):
    from learn2fly.learning import baseline

    spec = {"calibration_context": {"level": 1., "apl_weight": .5, "kc_hz": .1}}
    for name, value in (("BOUNDARY_FILE", spec), ("LEVEL_FILE", {"level": 32., "boundary": spec})):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        monkeypatch.setattr(baseline, name, path)
    with pytest.raises(ValueError, match="joint"):
        baseline.load_level(final=True)


def test_inhibitory_conductance_uses_the_cells_reversal(fan_in):
    c = fan_in([0])
    p = lif.Params(gain=1.)
    light = lif.Stimulus(np.array([1]), 0., 0., 100., conductance_ns=10., inhibitory=True)
    s = lif.launch(c, lif.prepare(c, p, [light], 100., 0, [1]))[0]
    assert -60 < s.v[0, -1] < -54
