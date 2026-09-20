"""Operating-point inputs retain their observation masks and the reference transform."""

import numpy as np
import pandas as pd
import pytest

from learn2fly.core import lif
from learn2fly.mushroom_body import kenyon, representation


def test_recording_bounds_reject_rate_and_threshold_misses():
    from learn2fly.mushroom_body.setpoint import recording_bounds

    predicted = pd.DataFrame({"kc_class": ["a/b", "a/b"],
        "observable": ["rate_hz_at_-30", "v_th_mv"], "predicted": [80., -20.]})
    assert [ok for _, ok in recording_bounds(predicted)] == [False, False]


def test_olsen_population_inhibition_uses_only_hallems_24_receptors(monkeypatch):
    receptors = pd.Series(0.0, index=kenyon.OLSEN_RECEPTORS)
    receptors.iloc[0] = 190 * 12 / 10.63
    receptors.loc["outside"] = 1e6
    monkeypatch.setattr(kenyon, "PN_LATERAL", 10.63)
    assert np.isclose(kenyon.pn_rate(12.0, receptors), 55.0)
    assert kenyon.pn_rate(12.0, receptors * 0) == kenyon.pn_rate(12.0)


def test_missing_receptors_remain_masked_but_the_drive_is_finite(full, monkeypatch):
    monkeypatch.setattr(kenyon, "MISSING", "mask")
    receptors = kenyon.odour_receptors("OCT")
    assert receptors.isna().any()
    assert kenyon.odour_receptors("OCT", kenyon.DOSE_PIN).isna().equals(receptors.isna())
    sub, _, _ = kenyon.mushroom_body(full)
    stimulus = kenyon.odour_stimulus(sub, kenyon.glomeruli(full), "OCT", 0)
    assert np.isfinite(stimulus.scale).all()
    assert representation.fisher(np.array([1., np.nan, 2., 3.]),
                                 np.array([1., 1e6, 2., 3.])) > 7


def test_thresholds_follow_reference_rows_and_a_hold_moves_only_its_cell(fan_in, monkeypatch):
    c = fan_in([10, 20])
    p = lif.Params(gain=1, operating="20-test")
    monkeypatch.setitem(lif.OPERATING, lif.operating_name(c, p), np.array([10., 15., 25.]))
    derived = c.subgraph(np.array([1, 2])).silenced(np.array([0]))
    assert lif.rules(derived, p)["v_th"].tolist() == [-37., -27.]
    before = lif.rules(c, p)
    with kenyon.preparation(frame="native", cells=[2]):
        after = lif.rules(c, p)
        assert after["v_rest"].tolist() == [-52., -52., -60.]
        assert np.array_equal(after["v_th"], before["v_th"])
    assert np.array_equal(lif.rules(c, p)["v_rest"], before["v_rest"])


@pytest.mark.parametrize("backend", ["pool", "gpu"])
def test_reference_threshold_controls_spikes_on_every_backend(fan_in, monkeypatch, backend):
    from learn2fly.core import gpu, parallel

    c = fan_in([10000., 0.])
    g = c.subgraph(np.array([0, 2]))
    p = lif.Params(gain=1., operating="20-backend-proof")
    monkeypatch.setitem(lif.OPERATING, lif.operating_name(c, p), np.array([20., 20., 100.]))
    stimulus = lif.Stimulus(np.array([0]), p.force_rate(), 1., 2.)
    plain = lif.run(g, lif.Params(gain=1.), 20., stimuli=[stimulus])
    assert plain.count(np.array([1]), 0, 20) > 0
    want = lif.run(g, p, 20., stimuli=[stimulus])
    assert want.count(np.array([1]), 0, 20) == 0
    if backend == "pool":
        monkeypatch.setattr(gpu, "available", lambda: False)
    elif not gpu.available():
        pytest.skip("no CUDA device or toolkit")
    monkeypatch.setattr(parallel, "PRECISION", "f64")
    got = parallel.run_many([lif.Job(g, p, 20., [stimulus], 0)])[0]
    assert np.array_equal(got.neuron, want.neuron)
    assert np.array_equal(got.t_ms, want.t_ms)


def test_native_initialization_keeps_a_same_study_subthreshold_reset(fan_in):
    c = fan_in([0])
    c.neurons.loc[1, "type"] = "KCa'b'-m"
    with kenyon.preparation(frame="native"):
        rules = lif.rules(c, lif.Params(gain=1.))
        assert [rules[k][1] for k in ("v_rest", "v_th", "v_reset")] == [-42., -32., -42.]


def test_odor_homeostasis_does_not_change_cells_without_olfactory_input(full):
    from learn2fly.mushroom_body import setpoint
    from learn2fly.validation import reflexes

    sub, _, _ = kenyon.mushroom_body(full)
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    pn = np.flatnonzero(kenyon.uniglomerular(sub, kenyon.glomeruli(full)))
    absent = kc[kenyon.inputs_from(sub, pn)[kc] == 0]
    with setpoint.frontend(), kenyon.preparation(frame="native"):
        native = lif.rules(sub, reflexes.PARAMS)["v_th"][absent]
        graph, p = setpoint.apply(sub, reflexes.PARAMS, "offset-class", np.zeros(len(kc)), True)
        assert np.array_equal(lif.rules(graph, p)["v_th"][absent], native)


def test_calyx_split_preserves_kc_output_and_intrinsic_load(full):
    sub, _, _ = kenyon.mushroom_body(full)
    split = kenyon.apl_split(sub)
    apl = sub.select(["APL"])
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    assert split.synapses(kc, apl) == sub.synapses(kc, apl)
    assert np.array_equal(split.in_synapses, sub.in_synapses)
    assert split.reference is full
    for name, expected in (("a/b", 5.3), ("a'/b'", 5.5)):
        cells = kenyon.kcs(sub)[name]
        assert abs(split.synapses(apl, cells) / cells.size - expected) < 0.15


def test_ensemble_excludes_every_bank_component_and_has_96_distinct_odours():
    from learn2fly.mushroom_body import setpoint

    table = setpoint.ensemble()
    assert len(table) == table.key.nunique() == 96
    assert table.measured.min() >= 20
    assert not set(table.key) & setpoint.excluded_keys()


def test_proportional_update_is_bounded_and_moves_toward_the_target():
    from learn2fly.mushroom_body import setpoint

    offsets = setpoint.advance(np.array([39., -14., 0.]), np.array([1., 0., .06]),
                              np.full(3, .06), "offset")
    assert offsets[0] == 40 and -15 <= offsets[1] < -14 and offsets[2] == 0


def test_calibration_identity_changes_with_the_measured_odour_values(fan_in, monkeypatch):
    from learn2fly.mushroom_body import setpoint

    c, p = fan_in([1.]), lif.Params(gain=1.)
    before = setpoint.fingerprint(c, p)
    keys, matrix, mapping = kenyon._door()
    changed = matrix.copy()
    changed.loc["SFR", "Or22a"] += .01
    monkeypatch.setattr(kenyon, "_door", lambda: (keys, changed, mapping))
    assert setpoint.fingerprint(c, p) != before


@pytest.mark.parametrize("module,name,value", [(kenyon, "DOSE_PIN", -3.),
    (kenyon, "ODOUR_MS", 2000.), (representation, "TURNER_SD", 4.)])
def test_calibration_identity_changes_with_the_protocol(fan_in, monkeypatch, module, name, value):
    from learn2fly.mushroom_body import setpoint

    c, p = fan_in([1.]), lif.Params(gain=1.)
    before = setpoint.fingerprint(c, p)
    monkeypatch.setattr(module, name, value)
    assert setpoint.fingerprint(c, p) != before


def test_front_report_resolves_the_single_odour_aliases(full):
    from learn2fly.mushroom_body import setpoint

    sub, _, _ = kenyon.mushroom_body(full)
    assert len(setpoint.front_rows(sub)) == 2 * len(representation.BANK)


def test_pn_comparator_receives_the_same_lateral_transform(monkeypatch):
    from learn2fly.learning import benchmark

    monkeypatch.setattr(kenyon, "PN_LATERAL", 10.63)
    monkeypatch.setattr(kenyon, "MISSING", "mask")
    code = benchmark.Codes({"OCT": "OCT"}, {"OCT": -2.}, {}, {})
    _, get = benchmark.pn_code({"DM1"}, code, "OCT")
    expected = kenyon.pn_rate(kenyon.odour_rates("OCT", -2.)["DM1"],
                              kenyon.odour_receptors("OCT", -2.)) / kenyon.OLSEN[0]
    assert np.isclose(get("OCT", "tonic")[0], expected)
