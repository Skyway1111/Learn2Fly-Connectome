"""Step 12's instruments: the pinned leak, the needed factor, the trace forms, the DC star."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from learn2fly.core import lif
from learn2fly.olfaction import generator, lobe, operating, pn, synapse, traces

if TYPE_CHECKING:
    from learn2fly.core import connectome


def test_the_pinned_leak_makes_the_rest_an_output_and_restores_every_table(
    full: connectome.Connectome,
) -> None:
    kept = lif.FAMILIES, lif.IN_VIVO, lif.ORN_PN_GAIN, lif.ROUTES
    p = lif.Params(gain=lif.NETWORK_GAIN)
    pn_cells = lif.family(full, lobe.ALPN)
    solved = lif.operating_point(full, p)[0][pn_cells]
    with lobe.constrained(full):
        leak, v_th, reset, _ = (column[pn_cells] for column in lif.operating_point(full, p))
        assert (leak == operating.NO_INPUT_REST_MV).all()
        assert (reset == lobe.REST_MV).all()
        assert (v_th == kept[0][lobe.ALPN][1]).all()
        assert kept[2] < lif.ORN_PN_GAIN  # less driving force from -52 than from the solved leak
        ln = lif.family(full, ("class", "ALLN"))
        assert (lif.depolarisation(full, p)[ln] > 0).any()  # the LNs keep their solved leak
    assert kept == (lif.FAMILIES, lif.IN_VIVO, lif.ORN_PN_GAIN, lif.ROUTES)
    dm1 = lif.operating_point(full, p)[0][full.select([lobe.RECORDED])]
    assert (dm1 < operating.NO_INPUT_REST_MV - 10).all()  # what the solved leak hid
    assert solved.min() < dm1.max()


def test_gaba_a_keeps_an_event_s_charge_and_restores() -> None:
    kept = lif.TAU_I, lif.ROUTES
    with operating.routes(lif.ROUTES | operating.MECHANISMS["all"]), lobe.gaba_a(20.0):
        fast, slow = lif.ROUTES[("nt", "gaba"), lobe.ALPN]
        before = operating.MECHANISMS["all"][("nt", "gaba"), lobe.ALPN]
        assert fast * 20.0 == pytest.approx(before[0] * lif.TAU_S[lobe.ALPN])
        assert slow == before[1]
        assert lif.TAU_I[lobe.ALPN] == 20.0
    assert kept == (lif.TAU_I, lif.ROUTES)


def test_the_steady_drive_saturates_so_a_factor_buys_little_at_a_high_rate() -> None:
    u, tau, _, _ = lif.DEPRESSION[operating.ORN]
    assert lobe.steady_drive(1.0, 0.0) == pytest.approx(1.0)
    # at DM1's 28 Hz a tenfold presynaptic factor leaves over a third of the drive, at 1 Hz a sixth
    assert lobe.steady_drive(0.1, 28.4) / lobe.steady_drive(1.0, 28.4) > 0.35
    assert lobe.steady_drive(0.1, 1.0) / lobe.steady_drive(1.0, 1.0) < 0.2
    f = lobe.needed_factor(0.5, 1.0, 28.4)
    assert lobe.steady_drive(f, 28.4) == pytest.approx(0.5 * lobe.steady_drive(1.0, 28.4))
    assert f < 0.25  # half the drive costs over a fourfold factor, since u r tau is 22 there
    assert u * tau / 1000 * 28.4 > 20


def test_the_excitation_share_is_one_at_the_state_it_was_read_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rule = {"r": 0.6, "v_rest": -52.0, "e_i": lif.E_I}
    g = np.array([1.2, 0.8, 0.3, 0.1])
    drive = (g[0] + g[2]) * lif.E_E + g[1] * lif.E_I + g[3] * lif.E_K
    v = (rule["v_rest"] + rule["r"] * drive) / (1 + rule["r"] * g.sum())
    monkeypatch.setattr(lobe, "REST_MV", v)
    share, leak = lobe.excitation_share(g, rule)
    assert share == pytest.approx(1.0)
    assert leak == pytest.approx(rule["v_rest"])


def test_a_trace_form_at_the_pinned_constants_is_step_11_s_recursion() -> None:
    times = synapse.after(synapse.train(50.0))
    fast, slow = traces.impulses(traces.PINNED, times)
    assert np.allclose(fast, synapse.amplitudes("K", synapse.FIXED["K"], times))
    assert np.allclose(slow, synapse.amplitudes("S1", synapse.SLOW, times))


def test_the_kernel_peaks_at_one_and_a_rested_event_carries_lif_s_charge_share() -> None:
    t = np.arange(0.0, 2000.0, 0.01)
    assert traces.kernel(t, 1.0, 9.3).max() == pytest.approx(1.0, abs=1e-4)
    assert (traces.kernel(-t[1:], 1.0, 9.3) == 0).all()
    q = traces.PINNED | {"tau_r": 1e-3, "latency": 0.0}  # an instantaneous rise: lif's kernels
    total, slow = traces.current(q, np.zeros(1), t)
    assert slow.sum() / total.sum() == pytest.approx(lif.ORN_SLOW_CHARGE, rel=1e-3)
    # `curare` sums on the fit's 0.5 ms grid, a Riemann sum 3% high on the 9.3 ms kernel
    assert traces.curare(q, 10.0, 1) == pytest.approx(lif.ORN_SLOW_CHARGE, rel=3e-2)


def test_bounded_constants_stay_inside_their_intervals() -> None:
    for z in (-50.0, 0.0, 50.0):
        q = traces.unpack("F2", np.full(len(traces.FORMS["F2"]), z))
        for name, (lo, hi) in traces.BOUNDED.items():
            assert lo <= q[name] <= hi


def test_a_step_s_spike_times_are_in_ms_so_its_intervals_give_its_rate() -> None:
    red = pn.reduce(pn.load())
    got = generator.step(red, np.zeros(4), 8.0, 0.0, 10.5)
    # `pn._march` stamps a spike with its probe step: a rate of 104 Hz is a 9.6 ms interval, and
    # a regular train's latency ratio times its interval gives its latency back
    assert got["hz"] == pytest.approx(104.3, abs=3.0)
    assert got["latency_ms"] / got["latency_ratio"] == pytest.approx(1000 / got["hz"], rel=0.05)


def test_the_dc_star_without_sodium_is_pn_s_leak_solve() -> None:
    red = pn.reduce(pn.load())
    mean_g = np.array([1.5, 0.4, 0.2, 0.05])
    e_l, rest = pn.leak_reduced(red, mean_g, 15.2)
    got = generator.steady(red, mean_g, e_l, (0.0, -55.0, 6.0))
    assert np.allclose(got, rest, atol=1e-9)
    shift, *_ = generator.sodium_rows(red, mean_g, (0.0, -55.0, 6.0))
    assert shift == pytest.approx(0.0, abs=1e-6)
    up = generator.sodium_rows(red, mean_g, (0.5, -55.0, 6.0))
    assert up[0] > 0  # an inward current at rest holds the soma up, and the leak absorbs it
    assert (np.diff(up[1:]) < 0).all()  # a more negative hold rests lower
