"""The report's verdict and rule-alone instruments."""

import numpy as np
import pandas as pd
import pytest

from learn2fly.build import build_hige
from learn2fly.learning import learning, plasticity
from tests.test_plasticity import G4, SATURABLE, C, Rule, many, spikes, toy


def test_verdict_fails_on_any_missed_or_missing_block() -> None:
    assert learning.verdict([("handler", True), ("hige", False)]) == 1
    assert learning.verdict([("handler", True)]) == 0
    assert learning.verdict([]) == 1


def test_an_unsupported_row_is_neither_held_nor_missed() -> None:
    """An experiment the model cannot express scores nothing, and never counts as a pass."""
    rows = [("handler", True), ("hige", False), ("pribbenow 3h", learning.UNSUPPORTED)]
    assert learning.verdict(rows) == 1
    assert learning.verdict(rows[:1] + rows[2:]) == 0
    assert learning.verdict(rows[2:]) == 1  # nothing scored is not a pass
    assert learning.tally(rows) == "1/2 declared bounds hold, 1 unsupported"
    assert learning.tally(rows[:2]) == "1/2 declared bounds hold"


STEP3 = learning.STEP3  # the step 3 rule: the closed forms' and the review probe's constants
# The mAChR-B gate scales `eta_e` per spike, so the stored replay stays valid only because
# `Rule.reads` logs the gated IP3 (research/learning/gate.md). One gated rule on each path:
# `RULE`'s transducing quadrature and STEP3's closed form.
GATED_RULE = {**plasticity.RULE, "gate_a": 1.0, "gate_n": 8.0, "gate_k": 3.0}
GATED_LINEAR = {**STEP3, "gate_a": 0.9, "gate_n": 2.0, "gate_k": 7.0}


def test_regular_train_rest_agrees_with_the_steady_dopamine_limit() -> None:
    rule = {**STEP3, "eta_a": 2.2e-5, "eta_e": 0.03}
    r = Rule.new(toy(dose=0.01), 1, rule=rule)
    # 100 small DAN doses/s approximate a constant D; isolated KC events every 100 s.
    events = sorted(
        [(float(t), 1) for t in np.arange(0, 2e6, 10)]
        + [(float(t), 0) for t in np.arange(5000, 2e6, 100000)]
    )
    r.observe([spikes(events)], 2e6)
    r.apply()
    w, _ = learning.resting(rule, 1.0, 0.01, spikes=1)
    # Read after each calcium tail decays: the pre-KC fixed point.
    assert (
        abs(r.w[0, 0, G4] / (w * np.exp(-rule["eta_a"] * rule["tau_k"] * rule["tau_d"] / 1000)) - 1)
        < 0.05
    )


def test_a_flat_trace_has_no_identifiable_relaxation_time() -> None:
    with pytest.raises(ValueError, match="relaxation"):
        learning.relaxation(np.arange(1, 25) * 25, np.ones(24))


def test_the_burst_is_hige_s2d_as_the_digitizer_reads_it() -> None:
    df = pd.read_parquet(build_hige.OUT)
    g1 = df[(df.panel == "S2D") & (df.series == "PPL1-g1pedc")].value
    last = df[(df.panel == "S2A") & (df.series == "burst ms")].value
    assert round(g1.mean()) == learning.PULSE_SPIKES
    assert 10 * round(last.mean() / 10) == learning.BURST_MS
    for geometry in (learning.RECORD, learning.HANDLER, learning.LED):
        spikes = learning.burst(geometry)
        assert spikes.size == learning.PULSE_SPIKES
        assert spikes[0] == 0.0
        assert spikes[-1] < geometry.burst_ms  # the burst ends before the next pulse's onset


def test_every_burst_spike_is_one_step_on_the_grid() -> None:
    # Handler's 6.25 ms spacing sits at half steps: unsnapped, every fourth window rounded to
    # zero steps and every fourth to two, and the kernel delivered 12 of 16.
    from learn2fly.validation import reflexes  # noqa: PLC0415 - the params alone

    p = reflexes.PARAMS
    dans = np.array([7, 9])
    for geometry in (learning.HANDLER, learning.RECORD, learning.LED):
        for cue_at in (2000.0, 3300.1, 123456.7):
            forced = learning.stimuli(np.array([1]), dans, geometry, cue_at, -1200.0, p)[1:]
            steps = [round(s.t1_ms / p.dt) - round(s.t0_ms / p.dt) for s in forced]
            assert steps == [1] * (len(geometry.pulses) * learning.PULSE_SPIKES)
            starts = sorted(round(s.t0_ms / p.dt) for s in forced)
            assert len(set(starts)) == len(starts)  # distinct steps: the kernel records each


def test_the_one_kc_instrument_reproduces_the_review_probe_on_the_step_3_rule() -> None:
    # tonic-writing.md: the regular train gives forward 0.347 and backward 2.41 on the step 3
    # constants, one spike per pulse, where the network's Poisson rasters give 0.358 and 2.34.
    toy = learning.OneKC(STEP3, spikes=1)
    assert abs(toy.strength(500.0) - 0.347) < 0.005
    assert abs(toy.strength(-1200.0) - 2.41) < 0.02
    assert toy.strength(None) == 1.0  # a cue alone writes nothing on the silent background
    comp = learning.one_kc(31, 16)
    assert abs(comp.dose.sum() * 16 - 1.0) < 1e-12  # one pulse of sixteen spikes doses one


def test_clearance_is_pinned_by_the_low_level_constant_and_the_train_decay() -> None:
    for tau_low in (100.0, 700.0):
        rule = learning.clearance(tau_low)
        assert abs(rule["km"] / rule["vmax"] - tau_low) < 1e-9
        d, cleared = 0.0, plasticity._cleared
        for gap in np.diff(learning.HANDLER.pulses, prepend=learning.HANDLER.pulses[0]):
            d = cleared(d, gap, rule["km"], rule["vmax"]) + 1.0
        after = cleared(d, plasticity.RULE["tau_d"], rule["km"], rule["vmax"])
        assert abs(after / d - np.exp(-1)) < 1e-9  # the train's e-fold at Handler's 1.9 s


def test_a_uniform_count_delivers_the_same_train_as_the_burst_default() -> None:
    # Audit item 1: per-spike release at a uniform count is the burst with a different
    # normalizer, so the two readings part only through the spontaneous spike's share.
    rule = {**STEP3, "tau_k": learning.SCAN_K, **learning.clearance(100.0)}
    per_spike = learning.OneKC(rule, counts=(learning.PULSE_SPIKES,))
    assert per_spike.pulses(0.0, learning.HANDLER) == learning.OneKC(rule).pulses(
        0.0, learning.HANDLER
    )
    short = learning.OneKC(rule, counts=(12,))
    assert len(short.pulses(0.0, learning.HANDLER)) == 12 * len(learning.HANDLER.pulses) * 31
    declining = learning.OneKC(rule, counts=learning.AUDIT_TRAIN)
    counts = [declining.count(k) for k in range(len(learning.HANDLER.pulses))]
    assert counts == [*learning.AUDIT_TRAIN, learning.AUDIT_TRAIN[-1]]  # the last repeats


def test_the_drawn_rates_keep_their_declared_mean_and_correlate_as_shared_sets() -> None:
    rng = np.random.default_rng(0)
    for cv, shared in ((0.5, 0.0), (0.0, 1.0), (1.0, 0.5)):
        draws = np.array([learning.gamma_rates(rng, 0.888657, 31, cv, shared) for _ in range(4000)])
        assert abs(draws.mean() / 0.888657 - 1) < 0.02
        want = shared**2 / ((1 + shared**2) * (1 + cv**2) - 1)
        got = np.corrcoef(draws[:, 0], draws[:, 1])[0, 1]
        assert abs(got - want) < 0.05


def test_the_sensor_pin_e_folds_the_fluorescence_where_clearance_e_folds_dopamine() -> None:
    # Audit item 3: a sensor held above its half-saturating dopamine stretches the observed
    # decay, so the same 1.9 s fluorescence e-fold needs faster clearance.
    fast, slow = learning.sensor(100.0, 0.05), learning.sensor(100.0, 10.0)
    direct = learning.clearance(100.0)
    for pinned in (fast, slow, direct):
        assert abs(pinned["km"] / pinned["vmax"] - 100.0) < 1e-6
    assert fast["vmax"] > slow["vmax"] > direct["vmax"]


def test_the_two_whole_cell_maps_agree_at_a_resting_strength_of_one() -> None:
    for ratio in (0.1, 0.55, 1.0, 2.0):
        assert learning.whole_cell(ratio, 1.0) == pytest.approx(learning.whole_cell(ratio))
    # Audit item 4: the fixed share cannot express Hige's 90% charge fall; the conditional map
    # at the gamma1pedc rest can, because the dosed contacts carry more than their anatomy.
    assert 1 - learning.whole_cell(0.0) == pytest.approx(learning.DOSED_SHARE)
    assert 1 - learning.whole_cell(0.0, 3.118) > 0.90  # Hige Fig 3D reads 90% of the charge


def test_the_observation_map_reproduces_hige_s_own_charge_and_spike_pair() -> None:
    # Audit item 6: one threshold on the normalized charge axis fits both odours of Fig 4.
    df = pd.read_parquet(build_hige.OUT)
    fitted = {odour: build_hige.threshold(df, odour) for odour in ("cs+", "cs-")}
    thresholds = [t for *_, t in fitted.values()]
    assert abs(thresholds[0] - thresholds[1]) <= build_hige.THRESHOLD_TOLERANCE
    for fired, charge, t in fitted.values():
        assert (charge - t) / (1 - t) == pytest.approx(fired)
        assert charge > fired  # spikes fall further than charge: the readout expands


@pytest.mark.parametrize("constants", [STEP3, plasticity.RULE, SATURABLE, GATED_RULE, GATED_LINEAR])
def test_the_stored_replay_equals_the_event_loop_under_any_gains(constants: dict) -> None:
    # One recording of the traces serves every gain: the closed form on the stored
    # coincidence and IP3 reads equals observe and apply under those gains, pair for pair.
    comp = many(seed=3)
    rng = np.random.default_rng(4)
    cells = comp.kc_of.size
    records = [
        spikes(sorted((float(t), int(j)) for t, j in zip(
            rng.uniform(0.0, 3000.0, 60), rng.integers(0, cells, 60), strict=True
        )), cells)
        for _ in range(2)
    ]  # fmt: skip
    pairs = np.arange(comp.kcs.size * C)
    rule = Rule.new(comp, 2, rule=constants)
    rule.observe(records, 3000.0, reads=True)
    assert (
        sum(log.shape[0] for log in rule.reads)
        == sum(int((comp.kc_of[s.neuron] >= 0).sum()) for s in records) * C
    )
    stored = learning.store(rule, pairs)
    rows, cols = np.divmod(pairs, C)
    for gains in ((1e-5, 0.03, 8.0), (3e-4, 0.5, 4.0), (0.0, 1e6, 8.0), (5e-4, 0.0, 2.0)):
        trial = constants | dict(zip(learning.GAINS, gains, strict=True))
        exact = Rule.new(comp, 2, rule=trial)
        exact.observe(records, 3000.0)
        exact.apply()
        got = learning.replayed(stored, *gains)
        assert got.shape == (2, pairs.size)
        want = exact.w[:, :, cols]  # (B, E, P): edge e's strength at each pair's column
        on_edge = got[:, None, :] * np.ones((1, comp.edges.size, 1))
        labelled = (comp.kc_row[:, None] == rows[None, :]) & (comp.share[:, cols] > 0)
        np.testing.assert_allclose(on_edge[:, labelled], want[:, labelled], rtol=0, atol=1e-9)
    assert (exact.w != 1).sum() > 10
    assert learning.kinetics(trial) == learning.kinetics(constants)
    assert learning.kinetics(trial | {"tau_k": 1.0}) != learning.kinetics(constants)
