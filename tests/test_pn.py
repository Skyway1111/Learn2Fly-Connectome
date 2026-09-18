"""Gouwens' cable, its tree march, and the star reduced from it with its exact solver."""

from __future__ import annotations

import numpy as np
import pytest

from learn2fly.core import lif
from learn2fly.olfaction import operating, pn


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
    assert dc["r_b"] < dc["r_m"]
    assert 0.55 < dc["m_to_siz"] < 0.7  # Fig 4A: the axon's start at about 60%
    assert 0.9 < dc["b_to_m"] < 1.0  # the soma is a dead end off the bifurcation
    att = pn.attenuation(cable, cable.soma)
    assert 0.5 < att[cable.region == "tuft"].mean() < 0.7
    assert att[cable.region == "axon"].min() < 0.5
    assert abs(att[cable.soma] - 1.0) < 1e-9


def test_the_tree_march_is_the_sparse_backward_euler(cable: pn.Cable) -> None:
    """Free, clamped at the soma, and clamped at a site off the root, against scipy's solve."""
    from scipy import sparse  # noqa: PLC0415 - the reference alone
    from scipy.sparse import linalg as sla  # noqa: PLC0415 - the reference alone

    at = np.flatnonzero(cable.terminal)[:: 512 // pn.SITES][: pn.SITES]
    steps, hold, drive = 40, -20.0, lif.E_E - pn.REST_MV
    g_t = 0.05 * np.exp(-np.arange(steps) * pn.DT / 9.3)
    mask = np.zeros(cable.area.size)
    mask[at] = 1.0
    g0 = pn.conductance_matrix(cable) + sparse.diags(cable.c / pn.DT)
    for node in (None, cable.soma, int(at[0])):  # the last is a synaptic site as well
        v0 = np.zeros(cable.area.size) if node is None else hold * pn.attenuation(cable, node)
        keep = np.arange(cable.area.size) != node
        v, want, flow = v0.copy(), np.empty((steps, 2)), np.zeros(steps)
        for k in range(steps):
            a = (g0 + sparse.diags(mask * g_t[k])).tocsc()
            rhs = cable.c / pn.DT * v + mask * g_t[k] * drive
            if node is None:
                v = sla.spsolve(a, rhs)
            else:
                col = a[:, node].toarray().ravel()
                v[keep] = sla.spsolve(a[keep][:, keep], rhs[keep] - col[keep] * hold)
                flow[k] = (a[node] @ v)[0] - rhs[node]
            want[k] = v[cable.soma], v[cable.siz]
        clamp = None if node is None else (node, np.full(steps, hold))
        got = pn.march(cable, at, g_t, g_t * drive, clamp=clamp, v0=v0)
        assert np.abs(got["v"] - want).max() < 1e-9
        assert np.abs(got["current"] - flow).max() < 1e-9
    held = pn.unitary(cable, 0.05, at, 9.3, 80.0, (1.0, 0.0), hold=hold, ms=steps * pn.DT)
    assert abs(held["current"][0]) < np.abs(held["current"]).max()  # less the hold's own current


# The star at about Gouwens' numbers: tuft, axon and soma on their arms to the bifurcation.
_G = np.array([0.989, 2.702, 0.2366])
RED = pn.Reduction(_G, np.array([27.8, 6.785, 5.064]), _G * pn.R_M * pn.C_M * 1e-3, 0.107)


def _noise(steps: int = 60) -> np.ndarray:
    """ge, gi, gs, gb per step in nS, jumping between steps as a probe's record does."""
    return np.random.default_rng(1).gamma(2.0, [[0.4], [0.2], [0.05], [0.01]], (4, steps))


def test_the_reductions_march_is_the_continuous_system() -> None:
    """Against scipy's stiff integration with the bifurcation a fourth node, seal and hold on."""
    from scipy.integrate import solve_ivp  # noqa: PLC0415 - the reference alone

    g, dt, e_l, hold = _noise(), 0.1, 3.0, -12.0
    got = pn.fire(pn.prepare(RED, g, dt, seal=True), e_l, hold_pa=hold, v0=np.zeros(3))
    cap = np.array([*RED.c, 1e-7])  # pF: the bifurcation has no membrane, so almost no capacitance
    e = [x - pn.REST_MV for x in (lif.E_E, lif.E_I, lif.E_K)]
    v, want = np.zeros(4), np.empty((4, g.shape[1]))
    for k in range(g.shape[1]):
        a = np.diag([*(RED.g + RED.arm + [g[:, k].sum(), 0.0, pn.SEAL_NS]), RED.arm.sum()])
        a[:3, 3] = a[3, :3] = -RED.arm
        b = np.array([(g[0, k] + g[2, k]) * e[0] + g[1, k] * e[1] + g[3, k] * e[2], 0.0,
                      hold + pn.SEAL_NS * pn.E_SEAL, 0.0])  # fmt: skip
        b[:3] += RED.g * e_l
        v = solve_ivp(lambda _, y, a=a, b=b: (b - a @ y) / cap, (0, dt), v, method="Radau",
                      rtol=1e-11, atol=1e-13).y[:, -1]  # fmt: skip
        want[:, k] = v
    assert np.abs(np.stack((got["d"], got["a"], got["m"])) - want[:3]).max() < 1e-6
    siz = (1 - RED.x_siz) * want[3] + RED.x_siz * want[1]
    assert np.abs(got["h"] - siz).max() < 1e-6


def test_the_linear_march_does_not_depend_on_its_sub_steps() -> None:
    g = _noise()
    one = pn.fire(pn.prepare(RED, g, 0.1), 3.0)
    four = pn.fire(pn.prepare(RED, g, 0.1, substeps=4), 3.0)
    assert max(np.abs(one[k] - four[k]).max() for k in "dahm") < 1e-10


def test_a_spike_holds_the_bifurcation_at_the_reset() -> None:
    g = np.tile([[3.0], [0.0], [0.0], [0.0]], (1, 400))
    out = pn.fire(pn.prepare(RED, g, 0.1), v_th=20.0, v_reset=1.0, refractory=22, v0=np.zeros(3))
    first = out["spikes"][0]
    assert out["spikes"].size > 2
    assert (np.diff(out["spikes"]) > 22).all()
    assert out["h"][first - 1] < 20.0 <= out["h"][first]
    held = slice(first + 1, first + 23)
    assert (np.diff(out["d"][held]) < 0).all()  # the tuft, the axon and the soma fall toward it
    assert (np.diff(out["a"][held]) < 0).all()
    assert (np.diff(out["m"][held]) < 0).all()
    assert np.allclose(out["h"][held], (1 - RED.x_siz) * 1.0 + RED.x_siz * out["a"][held])
    assert out["h"][first + 24] > out["h"][first + 22]  # released after the hold


def test_a_soft_spike_is_called_before_the_runaway_charges_the_star() -> None:
    """SOFT_CUT Delta_T past v_T: the upstroke beyond it is the reset's, not the passive star's."""
    g = np.tile([[3.0], [0.0], [0.0], [0.0]], (1, 400))
    soft = {"v_th": 20.0, "delta_t": 4.0, "siz_ns": 3.0, "v_reset": 1.0, "refractory": 22}
    out = pn.fire(pn.prepare(RED, g, 0.1), v0=np.zeros(3), **soft)
    first, cut = out["spikes"][0], 20.0 + pn.SOFT_CUT * 4.0
    assert out["h"][first - 1] < cut <= out["h"][first] < cut + 4.0
    finer = pn.fire(pn.prepare(RED, g, 0.1, substeps=8), v0=np.zeros(3), **soft)
    assert abs(finer["spikes"].size - out["spikes"].size) <= 1


def test_the_reduction_is_the_cables_steady_reads_and_its_unitary(cable: pn.Cable) -> None:
    """Nothing fitted: the DC reads exactly, the membrane's own decay, the unitary's shape."""
    red, dc = pn.reduce(cable), pn.dc_reads(cable)
    per_pa, to_b = np.linalg.inv(pn.conductances(red)), red.arm / red.arm.sum()
    assert abs(per_pa[2, 2] * 1e3 - dc["r_m"]) < 1e-6 * dc["r_m"]
    assert abs((to_b @ per_pa @ red.arm + 1) / red.arm.sum() * 1e3 - dc["r_b"]) < 1e-6 * dc["r_b"]
    assert abs(to_b @ per_pa[:, 2] / per_pa[2, 2] - dc["m_to_b"]) < 1e-9
    assert abs(red.siz @ per_pa[:, 2] / per_pa[2, 2] - dc["m_to_siz"]) < 1e-9
    slowest = 1 / np.linalg.eigvals(pn.conductances(red) / red.c[:, None]).real.min()
    assert abs(slowest - pn.R_M * pn.C_M * 1e-3) < 1e-9
    tau_s, tau_gs, shares = pn.kinetics()
    at = np.flatnonzero(cable.terminal)[:: 512 // pn.SITES][: pn.SITES]
    one = pn.unitary(cable, 0.05, at, tau_s, tau_gs, shares)
    got = pn.reduced_unitary(red, one["soma"], tau_s, shares)
    assert abs(got["m"].argmax() - one["soma"].argmax()) * pn.DT < 0.5
    assert abs(pn.half_width(got["m"]) - pn.half_width(one["soma"])) < 0.05 * 29.0
    assert abs(got["h"].max() - one["siz"].max()) < 0.02 * one["siz"].max()
    assert np.sqrt(((got["h"] - one["siz"]) ** 2).mean()) < 0.02 * one["siz"].max()


def test_the_fast_resource_pin_solves_kazamas_rows() -> None:
    release, tau_rec = operating.kazama_synapse()
    pinned = lif.ORN_SYNAPSE["K"][:2]
    assert abs(release - pinned[0]) < 1e-3 * pinned[0]
    assert abs(tau_rec - pinned[1]) < 1e-3 * pinned[1]
    curve = operating.train_curve(release, tau_rec)
    assert curve[0] == 1.0
    assert (np.diff(curve) < 0).all()
    assert 0.2 < operating.periodic(release, tau_rec, operating.RESTING_HZ) < 0.35
