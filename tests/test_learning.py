"""The report's verdict and rule-alone instruments."""

import numpy as np
import pandas as pd
import pytest

import build_hige
import learning
import plasticity
from tests.test_plasticity import G4, Rule, spikes, toy


def test_verdict_fails_on_any_missed_or_missing_block() -> None:
    assert learning.verdict([("handler", True), ("hige", False)]) == 1
    assert learning.verdict([("handler", True)]) == 0
    assert learning.verdict([]) == 1


STEP3 = learning.STEP3  # the step 3 rule: the closed forms' and the review probe's constants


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
    import reflexes  # noqa: PLC0415 - the params alone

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
