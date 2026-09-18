"""Kazama's depression read is an individual VM2 event current, not accumulated voltage."""

from dataclasses import replace

import numpy as np

from learn2fly.core import lif
from learn2fly.olfaction import operating


def test_vm2_epsc_train_subtracts_each_events_baseline(fan_in, monkeypatch) -> None:
    c = fan_in([10])
    c.neurons["type"] = ["ORN_VM2", "VM2_adPN"]
    c.neurons["class"] = ["olfactory", "ALPN"]
    c = replace(c, reference=None)
    monkeypatch.setattr(lif, "DEPRESSION", {})
    monkeypatch.setattr(lif, "ROUTES", {})
    p = lif.Params(gain=1, release=0, tau_s=100)
    amplitudes = operating.epsc_train(c, p)
    assert amplitudes.shape == (10,)
    assert (amplitudes > 0).all()
    # No release depletion: a growing current tail must not become facilitation.
    assert 0.97 < amplitudes[-1] / amplitudes[0] < 1.0
    half = operating.epsc_train(c, replace(p, gain=0.5))
    np.testing.assert_allclose(half, amplitudes / 2, rtol=1e-12)
