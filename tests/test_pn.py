"""Gouwens' cable, its reduction, the replay of the kernel's probe, the exponential term."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import lif
import operating
import pn

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(scope="module")
def cable() -> pn.Cable:
    return pn.load()


def test_the_cable_is_gouwens_morphology_at_cell_3(cable: pn.Cable) -> None:
    """The model's own segment count, Table 2's area, the tuft's branches, the regions."""
    assert cable.area.size == 3693
    assert abs(cable.area.sum() - 8308) < 100
    tuft = cable.region == "tuft"
    assert np.unique(cable.section[tuft]).size == 1024  # the trunk section and 1,023 branches
    assert cable.terminal.sum() == 512
    assert cable.region[cable.soma] == "soma"
    assert cable.region[cable.siz] == "axon"
    assert 8 < cable.arc[cable.siz] - cable.arc[cable.bifurcation] < 12
    assert (cable.parent[1:] < np.arange(1, cable.area.size)).all()  # parents precede children


def test_the_cable_reads_fig_4a_and_the_somatic_resistance(cable: pn.Cable) -> None:
    dc = pn.dc_reads(cable)
    assert 400 < dc["r_m"] < 600  # the recorded 598 +- 69, n 14
    assert dc["r_h"] < dc["r_m"]
    assert 0.55 < dc["m_to_h"] < 0.7  # Fig 4A: the axon's start at about 60%
    assert 0.9 < dc["h_to_m"] < 1.0  # the soma is a dead end off the hub
    att = pn.attenuation(cable, cable.soma)
    assert 0.5 < att[cable.region == "tuft"].mean() < 0.7
    assert att[cable.region == "axon"].min() < 0.5
    assert abs(att[cable.soma] - 1.0) < 1e-9


def test_the_reduction_reproduces_the_cables_dc_reads(cable: pn.Cable) -> None:
    tau_s = lif.TAU_S[("class", "ALPN")]
    fast, slow = lif.orn_shares(tau_s)
    shares = (fast / (fast + slow), slow / (fast + slow))
    at = np.flatnonzero(cable.terminal)[:: 512 // pn.SITES][: pn.SITES]
    one = pn.unitary(cable, 0.05, at, tau_s, 80.0, shares, ms=60.0)
    u = {"m": one["v"][:, cable.soma], "h": one["v"][:, cable.siz]}
    red = pn.reduce(cable, u, tau_s, shares)
    dc = pn.dc_reads(cable)
    tuft = red.g_dh * red.g_d / (red.g_dh + red.g_d)
    r_h = 1e3 / (red.g_h + tuft + red.g_hm * red.g_m / (red.g_hm + red.g_m))
    r_m = 1e3 / (red.g_m + red.g_hm * (red.g_h + tuft) / (red.g_hm + red.g_h + tuft))
    assert abs(r_h - dc["r_h"]) < 1e-6 * dc["r_h"]
    assert abs(r_m - dc["r_m"]) < 1e-6 * dc["r_m"]
    assert abs(red.g_hm / (red.g_hm + red.g_h + tuft) - dc["m_to_h"]) < 1e-9
    assert abs(red.g_hm / (red.g_hm + red.g_m) - dc["h_to_m"]) < 1e-9
    got = pn.reduced_unitary(red, u["m"], tau_s, shares)
    assert abs(got["m"].max() - u["m"].max()) < 1e-9  # scaled to the somatic peak
    assert abs(pn.half_width(got["m"]) - pn.half_width(u["m"])) < 0.2 * pn.half_width(u["m"])


def test_the_replay_reproduces_the_kernels_probe(fan_in: Callable) -> None:
    """A driven chain's probed voltage from its probed conductances, spike for spike."""
    c = fan_in([300, -200])
    p = lif.Params(gain=0.05, tau_s=8.0)
    force = [lif.Stimulus(np.array([0]), 40.0, 0.0, 200.0),
             lif.Stimulus(np.array([1]), 25.0, 0.0, 200.0)]  # fmt: skip
    s = lif.run(c, p, 200.0, stimuli=force, seed=3, probe=[2])
    rule = {k: float(v[2]) for k, v in lif.rules(c, p).items()}
    v, spikes = pn.replay(rule, s.g[0], s.v[0][0], refractory=p.steps(p.refractory))
    assert np.abs(v - s.v[0]).max() < 1e-9
    assert spikes.size == 0 or (s.count(np.array([2]), 0.0, 200.0) == spikes.size)


def test_the_exponential_terms_separatrix_sits_above_its_threshold() -> None:
    rest, v_th = lif.FAMILIES[("class", "ALPN")][:2]
    for shift in pn.REST_SHIFT_MV.values():
        delta = pn.rest_shift_delta(v_th, rest, shift)
        assert abs(delta * np.exp((rest - v_th) / delta) - shift) < 1e-6
        assert pn.separatrix(v_th, rest, delta) > v_th - rest


def test_the_fast_resource_pin_solves_kazamas_rows() -> None:
    release, tau_rec = operating.kazama_synapse()
    pinned = lif.ORN_SYNAPSE["K"][:2]
    assert abs(release - pinned[0]) < 1e-3 * pinned[0]
    assert abs(tau_rec - pinned[1]) < 1e-3 * pinned[1]
    curve = operating.train_curve(release, tau_rec)
    assert curve[0] == 1.0
    assert (np.diff(curve) < 0).all()
    assert 0.2 < operating.periodic(release, tau_rec, operating.RESTING_HZ) < 0.35
