"""The report's verdict and rule-alone instruments."""

import numpy as np
import pytest

import learning
import plasticity
from tests.test_plasticity import G4, Rule, spikes, toy


def test_verdict_fails_on_any_missed_or_missing_block() -> None:
    assert learning.verdict([("handler", True), ("hige", False)]) == 1
    assert learning.verdict([("handler", True)]) == 0
    assert learning.verdict([]) == 1


def test_regular_train_rest_agrees_with_the_steady_dopamine_limit() -> None:
    rule = {**plasticity.RULE, "eta_a": 2.2e-5, "eta_e": 0.03}
    r = Rule.new(toy(dose=0.01), 1, rule=rule)
    # 100 small DAN doses/s approximate a constant D; isolated KC events every 100 s.
    events = sorted([(float(t), 1) for t in np.arange(0, 2e6, 10)]
                    + [(float(t), 0) for t in np.arange(5000, 2e6, 100000)])
    r.observe([spikes(events)], 2e6)
    r.apply()
    w, _ = learning.resting(rule, 1.0, 0.01)
    # Read after each calcium tail decays: the pre-KC fixed point.
    assert abs(r.w[0, 0, G4] / (w * np.exp(-rule["eta_a"] * rule["tau_k"] * rule["tau_d"] / 1000)) - 1) < 0.05


def test_a_flat_trace_has_no_identifiable_relaxation_time() -> None:
    with pytest.raises(ValueError, match="relaxation"):
        learning.relaxation(np.arange(1, 25) * 25, np.ones(24))
