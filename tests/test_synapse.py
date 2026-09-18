"""The synapse forms' event recursions, the charge rows, the release readings and the census."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from learn2fly.olfaction import census, operating, synapse

if TYPE_CHECKING:
    from collections.abc import Callable

TIMES = np.array([0.0, 40.0, 55.0, 300.0, 310.0, 330.0, 2000.0, 2050.0])
CONSTANTS = {
    "S1": (0.3, 900.0),
    "S2": (0.9, 5000.0, 0.2, 400.0, 0.4),
    "S3": (0.3, 3000.0, 2e-3, 150.0),
    "S4": (0.5, 300.0, 4000.0, 0.7),
    "S5": (0.3, 700.0, 0.1, 5000.0),
}


def flow(form: str, q: tuple) -> Callable:
    """Each form's differential equations between spikes, written apart from its closed form."""
    if form == "S1":
        return lambda _, y: [(1 - y[0]) / q[1], 0.0]
    if form in ("S2", "S5"):
        return lambda _, y: [(1 - y[0]) / q[1], (1 - y[1]) / q[3]]
    if form == "S3":
        return lambda _, y: [(1 - y[0]) * (1 / q[1] + q[2] * y[1]), -y[1] / q[3]]
    return lambda _, y: [(y[1] - y[0]) / q[1], (1 - y[1]) / q[2] - q[3] * (y[1] - y[0]) / q[1]]


def integrated(form: str, q: tuple) -> np.ndarray:
    y, out = [1.0, 0.0 if form == "S3" else 1.0], []
    for k, t in enumerate(TIMES):
        if k:
            span = (TIMES[k - 1], t)
            y = list(solve_ivp(flow(form, q), span, y, rtol=1e-11, atol=1e-13).y[:, -1])
        out.append({"S2": q[-1] * y[0] + (1 - q[-1]) * y[1], "S5": y[0] * y[1]}.get(form, y[0]))
        y[0] *= 1 - q[0]
        if form in ("S2", "S5"):
            y[1] *= 1 - q[2]
        if form == "S3":
            y[1] += 1
    return np.array(out)


@pytest.mark.parametrize("form", list(CONSTANTS))
def test_each_recursion_is_its_equations_integrated_between_spikes(form: str) -> None:
    got = synapse.amplitudes(form, CONSTANTS[form], TIMES)
    assert np.abs(got - integrated(form, CONSTANTS[form])).max() < 1e-8


def test_two_resources_with_one_share_are_one_resource() -> None:
    one = synapse.amplitudes("S1", (0.3, 900.0), TIMES)
    assert np.allclose(synapse.amplitudes("S2", (0.3, 900.0, 0.8, 50.0, 1.0), TIMES), one)
    assert np.allclose(synapse.amplitudes("K", (0.3, 900.0), TIMES), one)  # a fixed arm is S1


def test_a_long_periodic_train_settles_at_the_closed_form() -> None:
    got = synapse.amplitudes("S1", (0.2243, 3507.5), np.arange(400) * 1000 / 7.0)[-1]
    assert got == pytest.approx(operating.periodic(0.2243, 3507.5, 7.0), rel=1e-9)


def test_the_window_charge_is_the_integral_of_the_exponentials() -> None:
    amps, times = np.array([1.0, 0.5, 2.0]), np.array([0.0, 90.0, 140.0])
    tau, window = 9.3, (100, 160)
    want = sum(a * quad(lambda t, s=s: np.exp(-(t - s) / tau), max(s, window[0]), window[1])[0]
               for a, s in zip(amps, times, strict=True))  # fmt: skip
    assert synapse.charge(amps, times, tau, window) == pytest.approx(want, rel=1e-8)


def test_depleted_sites_keep_fig_8g_on_the_diagonal_and_lowered_probability_leaves_it() -> None:
    a = np.array([0.2, 0.5, 1.0])
    assert synapse.cv2_ratio(a, "depleted sites").tolist() == a.tolist()
    low = synapse.cv2_ratio(a, "lowered probability")
    assert low[-1] == pytest.approx(1.0)
    assert (low[:-1] < 0.6 * a[:-1]).all()


@pytest.mark.parametrize("reading", census.RELEASE[1:])
def test_a_release_reading_keeps_the_mean_and_has_the_binomial_variance(reading: str) -> None:
    rng, sites, a = np.random.default_rng(0), 40.0, 0.5
    got = census.released(rng, np.full(400_000, a), sites, reading)
    p0 = synapse.P_RELEASE
    n, p = (sites * a, p0) if reading == "depleted sites" else (sites, p0 * a)
    cv2 = ((1 - p) + synapse.QUANTAL_CV**2) / (n * p)
    assert got.mean() == pytest.approx(a, rel=5e-3)
    assert got.var() / got.mean() ** 2 == pytest.approx(cv2, rel=2e-2)


@pytest.mark.parametrize("reading", census.RELEASE[1:])
@pytest.mark.parametrize("sites", [0.4, 1.8, 7.3])
def test_a_weak_orn_with_a_fraction_of_a_site_keeps_its_mean(reading: str, sites: float) -> None:
    got = census.released(np.random.default_rng(2), np.full(800_000, 0.2), sites, reading)
    assert got.mean() == pytest.approx(0.2, rel=2e-2)


def test_the_recursion_is_operatings_train_curve_under_its_protocol() -> None:
    for hz, n in ((20.0, 10), (15.0, 8)):
        got = synapse.amplitudes("S1", (0.2243, 3507.5), synapse.after(np.arange(n) * 1000 / hz))
        got = got[synapse.CONDITION.size :]
        assert np.allclose(got / got[0], operating.train_curve(0.2243, 3507.5, hz, n))


def test_the_renewal_train_meets_its_rate_at_any_scale() -> None:
    edges = np.arange(5.0, 505.0, 10.0)
    p = np.exp(-edges / 120.0)
    shape = (edges, p / p.sum(), 0.18, 370.0)
    for hz in (3.44, 28.4):
        times = census.renewal(np.random.default_rng(1), hz, 4000.0, shape)
        assert times.size / 4000.0 == pytest.approx(hz, rel=2e-2)
