"""The spike generators on the probe: the record's convention, the exponential term, the reads."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from learn2fly.core import lif
from learn2fly.olfaction import pn, siz
from tests.test_pn import RED

if TYPE_CHECKING:
    from collections.abc import Callable


def test_a_probes_conductance_is_its_record_over_the_decay(fan_in: Callable) -> None:
    """`on_tuft`'s convention: the point neuron replayed from the record is the kernel's voltage."""
    c = fan_in([300, -200])
    p = lif.Params(gain=0.05, tau_s=8.0)
    force = [lif.Stimulus(np.array([0]), 40.0, 0.0, 200.0),
             lif.Stimulus(np.array([1]), 25.0, 0.0, 200.0)]  # fmt: skip
    s = lif.run(c, p, 200.0, stimuli=force, seed=3, probe=[2])
    rule = {k: float(v[2]) for k, v in lif.rules(c, p).items()}
    ge, gi = s.g[0][0] / rule["ag"], s.g[0][1] / rule["agi"]
    gs, gb = s.g[0][2] / rule["ags"], s.g[0][3] / rule["agb"]
    v, ref, got = s.v[0][0], 0, s.v[0].copy()
    for k in range(1, ge.size):
        ref = max(ref - 1, 0)
        if ref == 0:
            total = rule["r"] * (ge[k] + gi[k] + gs[k] + gb[k])
            drive = rule["r"] * ((ge[k] + gs[k]) * lif.E_E + gi[k] * lif.E_I + gb[k] * lif.E_K)
            v_inf = (rule["v_rest"] + drive) / (1 + total)
            v = v_inf + (v - v_inf) * rule["am"] * np.exp(-rule["dt_tau"] * total)
            if v > rule["v_th"]:
                v, ref = rule["v_reset"], p.steps(p.refractory)
        got[k] = v
    assert np.abs(got - s.v[0]).max() < 1e-9


def test_the_exponential_term_rests_where_its_pin_puts_it() -> None:
    """The leak solved with the term's resting current holds the soma at the rest it was given."""
    mean_g = np.array([0.5, 0.2, 0.05, 0.01])
    distance, rest_m = 17.8, 15.2
    delta, shift = siz.generator("TTX-sensitive", distance)
    assert abs(delta * np.exp(-distance / delta) - shift) < 1e-6
    unit = pn.siz_unit(RED, mean_g.sum())
    e_l, rest = pn.leak_reduced(RED, mean_g, rest_m, unit * shift)
    assert abs(rest[2] - rest_m) < 1e-9
    drive = pn.prepare(RED, np.tile(mean_g[:, None], (1, 3000)), 0.1)
    out = pn.fire(drive, e_l, v_th=RED.siz @ rest + distance, delta_t=delta, siz_ns=unit, v0=rest)
    assert out["spikes"].size == 0
    assert abs(out["m"][-1] - rest_m) < 1e-6
    without = pn.fire(drive, e_l, v0=rest)["m"][-1]
    assert abs(rest_m - without - shift) < 1e-6  # under the load, the pin holds what it names


def _probe(seeds: int = 2, steps: int = 20000) -> siz.Probe:
    """A synthetic probe of one PN: shot-noise conductances, the rule row `on_tuft` reads."""
    rng = np.random.default_rng(0)
    decay = np.exp(-0.1 / np.array([9.3, 9.3, 80.0, 563.0]))
    spikes = []
    for _ in range(seeds):
        g = np.zeros((4, steps))
        kicks = rng.poisson([[0.2], [0.03], [0.2], [0.0]], (4, steps)) * [[0.4], [0.5], [0.01], [0]]
        for k in range(1, steps):
            g[:, k] = (g[:, k - 1] + kicks[:, k]) * decay
        spikes.append(SimpleNamespace(g=g[None], v=np.zeros((1, steps))))
    rules = {"r": [0.6], "dt_tau": [0.1 / 21.6], "ag": [decay[0]], "agi": [decay[1]],
             "ags": [decay[2]], "agb": [decay[3]]}  # fmt: skip
    rules = {k: np.array(v) for k, v in rules.items()}
    return siz.Probe(np.array([0]), np.array(["DM1_lPN"]), rules, spikes, np.array([1.0]),
                     np.array([0.2]))  # fmt: skip


def test_the_matched_arm_scales_the_deviations_and_keeps_the_mean() -> None:
    pr = _probe()
    one, two = (siz.cell(pr, 0, RED, 0.1, scale=s, seal=True) for s in (1.0, 2.0))
    assert np.allclose(one.mean_g, two.mean_g, rtol=0.05)  # the clip at zero moves it a little
    assert np.array_equal(one.mean_g[[1, 3]], two.mean_g[[1, 3]])  # inhibition is not scaled
    ratio = siz.run(two)["soma_sd"] / siz.run(one)["soma_sd"]
    assert 1.7 < ratio < 2.3  # near linear, which is why `matched_scale` iterates
    target = 1.5 * siz.run(one)["soma_sd"]
    scaled = siz.cell(pr, 0, RED, 0.1, scale=siz.matched_scale(pr, 0, RED, 0.1, target), seal=True)
    assert abs(siz.run(scaled)["soma_sd"] - target) < 0.01 * target


def test_the_rate_falls_with_the_distance_and_the_distance_read_inverts_it() -> None:
    one = siz.cell(_probe(), 0, RED, 0.1)
    sub = siz.run(one, discharge=False)
    assert abs(sub["soma_mv"] - (lif.FAMILIES[("class", "ALPN")][0] - pn.REST_MV)) < 0.3
    near, far = (siz.run(one, 0.0, d)["hz"] for d in (0.5 * sub["siz_sd"], 6 * sub["siz_sd"]))
    assert near > 5.0 > far == 0.0
    distance = siz.distance_at(one, 0.0, 5.0)
    assert abs(siz.run(one, 0.0, distance)["hz"] - 5.0) < 1.0
    assert np.isnan(siz.distance_at(one, 0.0, 1e4))  # no threshold in range fires it that fast
    unreset = siz.run(one, 0.0, distance, discharge=False)["hz"]
    assert unreset > 0.0  # the no-discharge bound counts the same excursions without a reset
