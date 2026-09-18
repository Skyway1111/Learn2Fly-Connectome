"""Gouwens' passive PN cable, the observation reference, and its reduction to a star."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the cable, its march, its frame rows and its reduction are one instrument

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse import linalg as sla

from learn2fly import DATA
from learn2fly.core import lif

D = f"{DATA}/"
# Gouwens and Wilson 2009's NEURON model (ModelDB 118662): cell 3's fit on morphology 2,
# figure_4a_cell3.hoc, Table 1 and 2; uniform passive membrane, the soma at cable_0.
MODELDB = D + "papers/gouwens-wilson-2009/modeldb/dm1_morph_2.hoc"
R_M, C_M, R_I = 20800.0, 0.79, 266.1  # Ohm cm2, uF/cm2, Ohm cm
SOMA, TUFT, AXON = "cable_0", "cable_127", "cable_2"  # the regions' root sections off cable_1
SIZ_UM = 10.0  # the spike initiation zone: on the axon this far past the bifurcation (Fig 5)
REST_MV = -60.0  # Fig 6's rest; the model is linear, so every read is a deviation from it
# Kazama and Wilson 2008's command potential, -65 mV uncorrected, as a deviation from REST_MV in
# Gouwens' corrected frame: the hold the recorded uEPSC, its charge and the mEPSC were read at.
KAZAMA_HOLD_MV = -65.0 - lif.JUNCTION_MV - REST_MV
SITES = 25  # Fig 6C: the unitary synapse as identical conductances on this many tuft branches
DT = 0.05  # ms, the cable's backward-Euler step
UNITARY_MS = 150.0
# A soft spike is called this many Delta_T past v_T, step 3's convention. Past it the runaway
# stands for the upstroke, which the reset replaces and the passive star must not integrate.
SOFT_CUT = 1.0
RESCALES = 3  # of the site conductance toward EPSP_MV at the soma; the last leaves 0.13%


class Cable(NamedTuple):
    """Gouwens' passive PN as segments: membrane per segment, axial coupling to the parent."""

    section: np.ndarray  # str per segment, the hoc section it came from
    region: np.ndarray  # "soma", "neurite", "tuft" or "axon" per segment
    area: np.ndarray  # um2
    g_m: np.ndarray  # nS
    c: np.ndarray  # pF
    parent: np.ndarray  # int per segment, -1 at the root
    g_ax: np.ndarray  # nS between the segment's centre and its parent's
    arc: np.ndarray  # um from the soma along the tree
    terminal: np.ndarray  # bool, a tuft branch with no child
    soma: int
    siz: int
    bifurcation: int


def _sections(text: str) -> tuple[dict, dict, dict]:
    """Per section its pt3d points (x, y, z, diam), its parent (section, end) and its nseg."""
    points: dict[str, list] = {}
    for m in re.finditer(r"(cable_\d+) \{(.*?)\}", text):
        for pt in re.finditer(
            r"pt3dadd\(([-\d.eE]+), ([-\d.eE]+), ([-\d.eE]+), ([-\d.eE]+)\)", m.group(2)
        ):
            points.setdefault(m.group(1), []).append(tuple(float(v) for v in pt.groups()))
    parent = {
        m.group(1): (m.group(2), float(m.group(3)))
        for m in re.finditer(r"connect (cable_\d+)\(0\), (cable_\d+)\(([\d.]+)\)", text)
    }
    nseg = {m.group(1): int(m.group(2)) for m in re.finditer(r"(cable_\d+) nseg = (\d+)", text)}
    return points, parent, nseg


def _segments(pts: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A section's nseg equal-length segments: area (um2), half axial resistance (MOhm), length."""
    # The 3D polyline is resampled at fine steps; each segment's area and axial resistance are
    # the frustum sums over its arc, R_i L / (pi r^2) with L and r in um: MOhm x 1e-2.
    xyz, d = pts[:, :3], pts[:, 3]
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(step)))
    fine = np.linspace(0, arc[-1], max(200, 20 * n) + 1)
    diam = np.interp(fine, arc, d)
    dl = np.diff(fine)
    mid = (diam[:-1] + diam[1:]) / 2
    edges = np.linspace(0, arc[-1], n + 1)
    which = np.minimum((np.searchsorted(edges, (fine[:-1] + fine[1:]) / 2) - 1), n - 1)
    area = np.bincount(which, np.pi * mid * dl, n)
    r_ax = np.bincount(which, R_I * dl / (np.pi * (mid / 2) ** 2) * 1e-2, n)  # MOhm per segment
    return area, r_ax / 2, np.full(n, arc[-1] / n)


def load(path: str = MODELDB) -> Cable:
    """Gouwens' morphology 2 at cell 3's constants, discretised at the model's own nseg."""
    points, parent, nseg = _sections(Path(path).read_text())
    first, last, region = {}, {}, {}
    rows: list[tuple] = []  # (section, area, r_half, length, parent index)
    children: dict[str, list] = {}
    for child, (par, _) in parent.items():
        children.setdefault(par, []).append(child)
    stack = [(SOMA, "soma")]
    while stack:  # depth first from the soma, so a parent is placed before its children
        name, reg = stack.pop()
        if name == TUFT:
            reg = "tuft"
        elif name == AXON:
            reg = "axon"
        elif reg == "soma" and name != SOMA:
            reg = "neurite"
        n = nseg.get(name, 1)
        area, r_half, length = _segments(np.array(points[name]), n)
        par_idx = -1
        if name in parent:
            par_name, end = parent[name]
            par_idx = last[par_name] if round(end) else first[par_name]
        first[name] = len(rows)
        for k in range(n):
            rows.append((name, area[k], r_half[k], length[k], par_idx if k == 0 else len(rows) - 1))
        last[name] = len(rows) - 1
        region[name] = reg
        stack.extend((c, reg) for c in children.get(name, []))
    section = np.array([r[0] for r in rows])
    area = np.array([r[1] for r in rows])
    r_half = np.array([r[2] for r in rows])
    length = np.array([r[3] for r in rows])
    par = np.array([r[4] for r in rows])
    g_ax = np.where(par >= 0, 1e3 / (r_half + r_half[np.maximum(par, 0)]), 0.0)  # nS
    arc = np.zeros(len(rows))
    for i in range(1, len(rows)):  # parents precede children
        arc[i] = arc[par[i]] + (length[i] + length[par[i]]) / 2
    reg = np.array([region[s] for s in section])
    has_child = np.zeros(len(rows), bool)
    has_child[par[par >= 0]] = True
    terminal = (reg == "tuft") & ~has_child
    bifurcation = last["cable_1"]
    on_axon = np.flatnonzero(reg == "axon")
    siz = on_axon[np.argmin(np.abs(arc[on_axon] - arc[bifurcation] - SIZ_UM))]
    return Cable(
        section,
        reg,
        area,
        area * 1e-8 / R_M * 1e9,
        area * 1e-8 * C_M * 1e-6 * 1e12,
        par,
        g_ax,
        arc,
        terminal,
        first[SOMA],
        int(siz),
        int(bifurcation),
    )


def conductance_matrix(cable: Cable) -> sparse.csc_matrix:
    """G such that G v = I at steady state, membrane and axial, in nS (v in mV, I in pA)."""
    n = cable.area.size
    i = np.flatnonzero(cable.parent >= 0)
    j = cable.parent[i]
    g = cable.g_ax[i]
    diag = cable.g_m.copy()
    np.add.at(diag, i, g)
    np.add.at(diag, j, g)
    rows = np.concatenate((np.arange(n), i, j))
    cols = np.concatenate((np.arange(n), j, i))
    vals = np.concatenate((diag, -g, -g))
    return sparse.csc_matrix((vals, (rows, cols)), shape=(n, n))


def transfer(cable: Cable, at: int) -> np.ndarray:
    """GOhm per segment: the steady voltage per pA injected at segment `at`."""
    rhs = np.zeros(cable.area.size)
    rhs[at] = 1.0
    return sla.spsolve(conductance_matrix(cable), rhs)


def input_resistance(cable: Cable, at: int) -> float:
    """MOhm at segment `at`: the steady voltage per pA injected there."""
    return float(transfer(cable, at)[at] * 1e3)


def attenuation(cable: Cable, at: int) -> np.ndarray:
    """Per segment, the steady voltage per mV clamped at segment `at` (Fig 4A's read)."""
    column = transfer(cable, at)
    return column / column[at]


@njit(cache=True)
def _march_cable(  # noqa: PLR0913 - numba takes flat arrays
    diag, g_ax, parent, c_dt, sites, g, i_in, clamp_at, clamp_v, v, reads, mean_of,
) -> tuple:  # fmt: skip
    """Backward Euler on the tree by Hines elimination: the reads, a mean, the clamp's current."""
    # Parents precede children, so one sweep from the leaves eliminates and one from the root
    # substitutes. `g` and `i_in` are nS and pA per site per step; a clamped node is a known.
    n, steps = diag.size, g.size
    out, mean, current = np.empty((steps, reads.size)), np.empty(steps), np.zeros(steps)
    for k in range(steps):
        d, b = diag + c_dt, c_dt * v
        d[sites] += g[k]
        b[sites] += i_in[k]
        d_at, rhs_at = (d[clamp_at], b[clamp_at]) if clamp_at >= 0 else (0.0, 0.0)
        for i in range(n - 1, 0, -1):
            p = parent[i]
            if i == clamp_at:
                b[p] += g_ax[i] * clamp_v[k]
            else:
                f = g_ax[i] / d[i]
                d[p] -= f * g_ax[i]
                b[p] += f * b[i]
        v[0] = clamp_v[k] if clamp_at == 0 else b[0] / d[0]
        for i in range(1, n):
            v[i] = clamp_v[k] if i == clamp_at else (b[i] + g_ax[i] * v[parent[i]]) / d[i]
        if clamp_at >= 0:  # the electrode's current: the node's own row, less what it was given
            flow = d_at * v[clamp_at] - rhs_at
            for i in range(1, n):
                if parent[i] == clamp_at:
                    flow -= g_ax[i] * v[i]
            if clamp_at > 0:
                flow -= g_ax[clamp_at] * v[parent[clamp_at]]
            current[k] = flow
        out[k] = v[reads]
        mean[k] = (mean_of * v).sum()
    return out, mean, current, v


def march(  # noqa: PLR0913 - the input, the clamp, the start and what to read
    cable: Cable, sites: np.ndarray, g: np.ndarray, i_in: np.ndarray, *, dt: float = DT,
    clamp: tuple[int, np.ndarray] | None = None, v0: np.ndarray | None = None,
    reads: np.ndarray | None = None,
) -> dict[str, np.ndarray]:  # fmt: skip
    """The cable under `g` nS and `i_in` pA per site per step, deviations from REST_MV."""
    n = cable.area.size
    diag = np.asarray(conductance_matrix(cable).diagonal())
    tuft = (cable.region == "tuft") / (cable.region == "tuft").sum()
    at, held = (-1, np.zeros(g.size)) if clamp is None else clamp
    reads = np.array([cable.soma, cable.siz]) if reads is None else reads
    out, mean, current, v = _march_cable(
        diag, cable.g_ax, cable.parent, cable.c / dt, sites, g, i_in, at, held,
        np.zeros(n) if v0 is None else v0.copy(), reads, tuft,
    )  # fmt: skip
    return {"v": out, "tuft": mean, "current": current, "end": v}


def unitary(  # noqa: PLR0913 - the synapse, its sites, the hold and the step
    cable: Cable, g_site: float, sites: np.ndarray, tau_s: float, tau_gs: float, shares: tuple,
    hold: float | None = None, ms: float = UNITARY_MS, dt: float = DT, e_rev: float = lif.E_E,
) -> dict[str, np.ndarray]:  # fmt: skip
    """One synaptic event of `g_site` nS at each site: the soma, the SIZ, the sites, the tuft."""
    # The driving force is local to each site. With `hold` the soma is clamped at that deviation
    # from the hold's own steady profile, and the current is the electrode's less that profile's.
    t = np.arange(round(ms / dt)) * dt
    fast, slow = shares
    g_t = g_site * (fast * np.exp(-t / tau_s) + slow * np.exp(-t / tau_gs))
    reads = np.concatenate(([cable.soma, cable.siz], sites))
    clamp = v0 = None
    if hold is not None:
        v0 = hold * attenuation(cable, cable.soma)
        clamp = (cable.soma, np.full(t.size, hold))
    got = march(cable, sites, g_t, g_t * (e_rev - REST_MV), dt=dt, clamp=clamp, v0=v0,
                reads=reads)  # fmt: skip
    current = None
    if hold is not None:
        current = got["current"] - (conductance_matrix(cable)[cable.soma] @ v0)[0]
    return {"t": t, "soma": got["v"][:, 0], "siz": got["v"][:, 1], "sites": got["v"][:, 2:],
            "tuft": got["tuft"], "current": current, "g": g_t * sites.size}  # fmt: skip


def kinetics(tau_s: float | None = None) -> tuple[float, float, tuple[float, float]]:
    """The ORN-to-PN synapse on the PN: its fast and slow decays in ms, and their shares."""
    tau_s = lif.TAU_S[("class", "ALPN")] if tau_s is None else tau_s
    fast, slow = lif.orn_shares(tau_s)
    return tau_s, lif.GS[("class", "ALPN")], (fast / (fast + slow), slow / (fast + slow))


def point_epsp(g_ns: np.ndarray, r_gohm: float, tau_m: float, dt: float = DT) -> np.ndarray:
    """The point neuron's EPSP in mV per step from its leak for the conductance g_ns per step."""
    # The kernel's exponential Euler with the conductance frozen in the step (lif._integrate).
    drive = lif.E_E - REST_MV
    v, out = 0.0, np.empty(g_ns.size)
    for k, g in enumerate(g_ns):
        total = r_gohm * g
        v_inf = total * drive / (1 + total)
        v = v_inf + (v - v_inf) * np.exp(-dt / tau_m * (1 + total))
        out[k] = v
    return out


def half_width(v: np.ndarray, dt: float = DT) -> float:
    return float((v > v.max() / 2).sum() * dt)


def frame_rows(
    cable: Cable, seed: int = 0, sites: int = SITES, tau_s: float | None = None,
    e_rev: float = lif.E_E,
) -> dict:  # fmt: skip
    """The unitary on `sites` tuft branches at the family's kinetics, scaled to EPSP_MV."""
    from learn2fly.olfaction import operating  # noqa: PLC0415 - the pinned unitary EPSP

    rng = np.random.default_rng(seed)
    at = rng.choice(np.flatnonzero(cable.terminal), sites, replace=False)
    tau_s, tau_gs, shares = kinetics(tau_s)
    scale = 0.1  # nS per site; the site's driving force saturates, so the peak is rescaled
    for _ in range(RESCALES):
        one = unitary(cable, scale, at, tau_s, tau_gs, shares, e_rev=e_rev)
        scale *= operating.EPSP_MV / one["soma"].max()
    one = unitary(cable, scale, at, tau_s, tau_gs, shares, e_rev=e_rev)
    held = {"hold": KAZAMA_HOLD_MV, "e_rev": e_rev}
    current = unitary(cable, scale, at, tau_s, tau_gs, shares, **held)["current"]
    soma, siz = one["soma"], one["siz"]
    mini = unitary(cable, scale, at[:1], tau_s, tau_gs, shares, **held)["current"]
    return {
        "tau_s": tau_s, "sites": at, "g_site_ns": scale, "g_unitary_ns": scale * sites,
        "soma_peak_mv": float(soma.max()), "soma_half_width_ms": half_width(soma),
        "siz_peak_mv": float(siz.max()),
        "site_peak_mv": float(one["sites"].max(0).mean()),
        "tuft_peak_mv": float(one["tuft"].max()),
        "clamp_peak_pa": float(-current.min()),
        "clamp_charge_over_peak_ms": float(current.sum() / current.min() * DT),
        "mepsc_pa": float(-mini.min()),
        "r_soma_mohm": input_resistance(cable, cable.soma),
        "sd_siz_over_soma": float(np.sqrt((siz**2).sum() / (soma**2).sum())),
    }  # fmt: skip


class Reduction(NamedTuple):
    """The cable as a star on its bifurcation, a node without membrane, with nothing fitted."""

    # Arms and the soma's membrane from the DC reads, the tuft's and the axon's from their areas,
    # every capacitance from R_M C_M (research/olfaction/pn-measurement.md "The reduction").

    g: np.ndarray  # nS, the membrane of the tuft, the axon and the soma with its neurite
    arm: np.ndarray  # nS, from each to the bifurcation
    c: np.ndarray  # pF
    x_siz: float  # the SIZ's place on the axon's arm: v_siz = (1 - x) v_bifurcation + x v_axon

    @property
    def siz(self) -> np.ndarray:
        """The SIZ's voltage per unit of each state's, and by reciprocity its current's split."""
        u = (1 - self.x_siz) * self.arm / self.arm.sum()
        u[1] += self.x_siz
        return u


def dc_reads(cable: Cable) -> dict[str, float]:
    """The cable's steady reads the reduction is solved from."""
    att_m = attenuation(cable, cable.soma)
    att_b = attenuation(cable, cable.bifurcation)
    return {
        "r_m": input_resistance(cable, cable.soma),
        "r_b": input_resistance(cable, cable.bifurcation),
        "m_to_b": float(att_m[cable.bifurcation]), "b_to_m": float(att_b[cable.soma]),
        "b_to_d": float(att_b[cable.region == "tuft"].mean()),
        "b_to_siz": float(att_b[cable.siz]), "m_to_siz": float(att_m[cable.siz]),
    }  # fmt: skip


def reduce(cable: Cable) -> Reduction:
    """The star whose steady reads at the soma, the bifurcation and the SIZ are the cable's."""
    dc = dc_reads(cable)
    g_d, g_a = (cable.area[cable.region == r].sum() * 1e-8 / R_M * 1e9 for r in ("tuft", "axon"))
    g_db = g_d * dc["b_to_d"] / (1 - dc["b_to_d"])
    k_bm = dc["m_to_b"] / (1 - dc["m_to_b"])  # the neurite over the bifurcation's other load
    k_m = (1 - dc["b_to_m"]) / dc["b_to_m"]  # the soma's membrane over the neurite
    load = 1e3 / dc["r_b"] / (1 + k_bm * k_m / (1 + k_m))  # the tuft's and the axon's, from R_B
    axon = load - g_db * g_d / (g_db + g_d)  # the axon's steady load: its arm, then its membrane
    g_ab, g_mb = axon * g_a / (g_a - axon), k_bm * load
    g = np.array([g_d, g_a, k_m * g_mb])
    x_siz = (1 - dc["b_to_siz"]) * (g_ab + g_a) / g_a  # of a bifurcation step's fall to the axon
    return Reduction(g, np.array([g_db, g_ab, g_mb]), g * R_M * C_M * 1e-3, float(x_siz))


def scaled(red: Reduction, factor: float) -> Reduction:
    """The reduction for a PN whose tuft is `factor` times Gouwens' (its input synapses' ratio)."""
    tuft = np.array([factor, 1.0, 1.0])
    return red._replace(g=red.g * tuft, arm=red.arm * tuft, c=red.c * tuft)


# Gouwens and Wilson 2009's seal, 10.1 +- 1.6 GOhm (n 13), to 0 mV: JUNCTION_MV in the model's
# uncorrected frame, in which the reduction's voltages are deviations from REST_MV (`siz.run`).
SEAL_NS = 1e3 / 10100.0
E_SEAL = lif.JUNCTION_MV - REST_MV


def conductances(
    red: Reduction, g_tuft: np.ndarray | float = 0.0, g_seal: float = 0.0
) -> np.ndarray:
    """The star's conductance matrix in nS with the bifurcation eliminated, one per `g_tuft`."""
    own = np.zeros((*np.shape(g_tuft), 3))
    own[..., 0], own[..., 2] = g_tuft, g_seal
    a = -np.outer(red.arm, red.arm) / red.arm.sum() + np.zeros((*own.shape, 3))
    a[..., range(3), range(3)] += red.g + red.arm + own
    return a


def siz_unit(red: Reduction, g_tuft: float = 0.0) -> float:
    """nS: the SIZ current per mV it holds the loaded soma up, the exponential term's unit."""
    return float(1 / np.linalg.solve(conductances(red, g_tuft), red.siz)[2])


def leak_reduced(
    red: Reduction, mean_g: np.ndarray, rest_m: float, siz_pa: float = 0.0
) -> tuple[float, np.ndarray]:
    """The leak that rests the soma at `rest_m` under the mean conductances, and the rest."""
    # The cell-attached steady state, no seal and no hold, affine in the leak; `siz_pa` is a
    # resting current at the SIZ, the exponential term's, so that the leak carries the remainder.
    ge, gi, gs, gb = mean_g
    e_e, e_i, e_k = (e - REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    per_pa = np.linalg.inv(conductances(red, ge + gi + gs + gb))
    synaptic = np.array([(ge + gs) * e_e + gi * e_i + gb * e_k, 0.0, 0.0])
    fixed, per_leak = per_pa @ (synaptic + siz_pa * red.siz), per_pa @ red.g
    e_l = float((rest_m - fixed[2]) / per_leak[2])
    return e_l, fixed + per_leak * e_l


class Drive(NamedTuple):
    """One conductance record on the reduction, ready to march: each step's exact propagator."""

    # The steady state is affine in the leak, the holding current and the SIZ's current, so each
    # share is solved once here and `fire` only adds them: a report fires a record many times.
    red: Reduction
    p: np.ndarray  # (steps, 3, 3), one sub-step's
    v_in: np.ndarray  # (steps, 3), mV: the steady state under the synapses and the seal alone
    per_leak: np.ndarray  # (steps, 3), mV per mV of leak reversal
    per_soma: np.ndarray  # (steps, 3), mV per pA into the soma
    per_siz: np.ndarray  # (steps, 3), mV per pA into the SIZ
    i_in: np.ndarray  # (steps, 3), pA: the synaptic drive on the tuft, the seal's on the soma
    own: np.ndarray  # (steps, 3), nS: each state's membrane, arm, synapses and seal
    held_p: np.ndarray  # (steps, 3), a sub-step's decay of each state alone under a reset
    substeps: int


def prepare(
    red: Reduction, g: np.ndarray, dt: float, *, seal: bool = False, substeps: int = 1
) -> Drive:
    """The reduction under `g`, the probe's (ge, gi, gs, gb) per step in nS on the tuft."""
    # A probe step holds its conductances, so v_inf + expm(-C^-1 A dt)(v - v_inf) is exact, and
    # C^-1/2 A C^-1/2 is symmetric, so one batched eigh gives every step's propagator at any dt.
    g_seal = SEAL_NS if seal else 0.0
    e_e, e_i, e_k = (e - REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    a = conductances(red, g.sum(0), g_seal)
    i_in = np.zeros((g.shape[1], 3))
    i_in[:, 0] = (g[0] + g[2]) * e_e + g[1] * e_i + g[3] * e_k
    i_in[:, 2] = g_seal * E_SEAL
    root = np.sqrt(red.c)
    lam, q = np.linalg.eigh(a / np.outer(root, root))
    decay = np.exp(-lam * dt / substeps)
    p = (q * decay[:, None, :]) @ q.transpose(0, 2, 1) * np.outer(1 / root, root)
    own = a[:, range(3), range(3)] + red.arm**2 / red.arm.sum()
    per_pa = np.linalg.inv(a)
    return Drive(
        red, p, (per_pa @ i_in[..., None])[..., 0], per_pa @ red.g, per_pa[:, :, 2],
        per_pa @ red.siz, i_in, own, np.exp(-dt / substeps * own / red.c), substeps,
    )  # fmt: skip


@njit(cache=True)
def _march(  # noqa: PLR0913 - numba takes flat arrays
    p, v_inf, per_siz, siz, v0, substeps, v_th, cut, delta_t, reset, held_p, held_inf, x_siz, held,
) -> tuple:  # fmt: skip
    # Scalars, not 3-vectors: a report marches this loop thousands of times.
    steps = v_inf.shape[0]
    out, spikes, n = np.empty((4, steps)), np.empty(steps * substeps, np.int64), 0
    v_reset, refractory = reset
    d, a, m = v0
    h = siz[0] * d + siz[1] * a + siz[2] * m
    for k in range(steps):
        q, to, keep = p[k], held_inf[k], held_p[k]
        for _ in range(substeps):
            if held > 0:  # the bifurcation sits at the reset; each state relaxes toward it alone
                held -= 1
                d = to[0] + (d - to[0]) * keep[0]
                a = to[1] + (a - to[1]) * keep[1]
                m = to[2] + (m - to[2]) * keep[2]
                h = (1 - x_siz) * v_reset + x_siz * a
                continue
            t0, t1, t2 = v_inf[k, 0], v_inf[k, 1], v_inf[k, 2]
            if delta_t > 0.0:  # the exponential term, frozen over the sub-step
                i = delta_t * np.exp((h - v_th) / delta_t)
                t0, t1, t2 = t0 + per_siz[k, 0] * i, t1 + per_siz[k, 1] * i, t2 + per_siz[k, 2] * i
            x0, x1, x2 = d - t0, a - t1, m - t2
            d = t0 + q[0, 0] * x0 + q[0, 1] * x1 + q[0, 2] * x2
            a = t1 + q[1, 0] * x0 + q[1, 1] * x1 + q[1, 2] * x2
            m = t2 + q[2, 0] * x0 + q[2, 1] * x1 + q[2, 2] * x2
            h = siz[0] * d + siz[1] * a + siz[2] * m
            if h >= cut:
                spikes[n] = k
                n += 1
                held = refractory
        out[0, k], out[1, k], out[2, k], out[3, k] = d, a, m, h
    return out, spikes[:n]


def fire(  # noqa: PLR0913 - the leak, the generator's constants and the electrode's
    drive: Drive, e_l: float = 0.0, *, v_th: float = np.inf, v_reset: float = 0.0,
    refractory: int = 0, delta_t: float = 0.0, siz_ns: float = 0.0, hold_pa: float = 0.0,
    v0: np.ndarray | None = None, held: int = 0,
) -> dict[str, np.ndarray]:  # fmt: skip
    """March a drive: the tuft, the axon, the soma and the SIZ per step, the steps that spiked."""
    # A spike holds the bifurcation at `v_reset` for `refractory` steps, or `held` from the start.
    # `delta_t` adds the exponential term at the SIZ per `siz_ns`; `v0` defaults to the mean rest.
    red = drive.red
    v_inf = drive.v_in + e_l * drive.per_leak + hold_pa * drive.per_soma
    i_held = drive.i_in + red.g * e_l + red.arm * v_reset
    i_held[:, 2] += hold_pa
    out, spikes = _march(
        drive.p, v_inf, drive.per_siz * siz_ns, red.siz,
        v_inf.mean(0) if v0 is None else np.asarray(v0, float), drive.substeps, v_th,
        v_th + SOFT_CUT * delta_t, delta_t, (v_reset, refractory * drive.substeps), drive.held_p,
        i_held / drive.own, red.x_siz, held * drive.substeps,
    )  # fmt: skip
    return {"d": out[0], "a": out[1], "m": out[2], "h": out[3], "spikes": spikes}


def reduced_unitary(
    red: Reduction, unitary_soma: np.ndarray, tau_s: float, shares: tuple
) -> dict[str, np.ndarray]:
    """The reduction's response to one event on the tuft, scaled to the cable's somatic peak."""
    t = np.arange(unitary_soma.size) * DT
    fast, slow = shares
    g = np.zeros((4, t.size))
    g[0] = fast * np.exp(-t / tau_s) + slow * np.exp(-t / lif.GS[("class", "ALPN")])
    out = fire(prepare(red, g, DT), v0=np.zeros(3))
    scale = unitary_soma.max() / out["m"].max()
    return {k: out[k] * scale for k in "dahm"}


def print_gouwens(cable: Cable) -> None:
    """The cable against Gouwens' own reads: areas, somatic resistance, Fig 4A, Fig 6, mEPSC."""
    reg = cable.region
    print(f"Gouwens cell 3 on morphology 2: {cable.area.size} segments; area um2 by region: "
          + ", ".join(f"{r} {cable.area[reg == r].sum():.0f}" for r in
                      ("soma", "neurite", "tuft", "axon"))
          + f", total {cable.area.sum():.0f} (Table 2: 8,308); tuft branches "
          f"{cable.terminal.sum()} terminal of {np.unique(cable.section[reg == 'tuft']).size} "
          f"(1,023); tau_m {R_M * C_M * 1e-3:.1f} ms")  # fmt: skip
    print(f"  somatic input resistance {input_resistance(cable, cable.soma):.0f} MOhm (recorded "
          f"598 +- 69, n 14); at the bifurcation {input_resistance(cable, cable.bifurcation):.0f}, "
          f"at the SIZ {input_resistance(cable, cable.siz):.0f}, at a tuft branch "
          f"{input_resistance(cable, int(np.flatnonzero(cable.terminal)[0])):.0f}")  # fmt: skip
    att = attenuation(cable, cable.soma)
    print(f"  Fig 4A, a somatic step reaches: the bifurcation {att[cable.bifurcation]:.2f}, the "
          f"SIZ {att[cable.siz]:.2f}, the tuft mean {att[reg == 'tuft'].mean():.2f}, the axon "
          f"mean {att[reg == 'axon'].mean():.2f}, the far axon "
          f"{att[reg == 'axon'].min():.2f}")  # fmt: skip
    att_siz = attenuation(cable, cable.siz)
    branch = int(np.flatnonzero(cable.terminal)[0])
    print(f"  a step at the SIZ reaches the soma {att_siz[cable.soma]:.2f}; one tuft branch's "
          f"step reaches the soma {attenuation(cable, branch)[cable.soma]:.3f}")  # fmt: skip
    # Fig 1B: a somatic spike is 5 to 15 mV where Gouwens assumes over 40 mV at the SIZ. His
    # waveform is not published, so a 40 mV Gaussian is clamped there at three widths.
    t = np.arange(round(20 / DT)) * DT
    reads = []
    for fwhm in (0.5, 1.0, 2.0):
        spike = 40.0 * np.exp(-((t - 5.0) ** 2) / (2 * (fwhm / 2.355) ** 2))
        at_siz = np.array([cable.siz])
        soma = march(cable, at_siz, 0 * t, 0 * t, clamp=(cable.siz, spike))["v"][:, 0]
        reads.append(f"{fwhm} ms {soma.max():.1f} mV, {half_width(soma):.2f} ms wide")
    print("  a 40 mV spike clamped at the SIZ reaches the soma, by its width: " + "; ".join(reads)
          + " (Fig 1B: 5 to 15 mV)")  # fmt: skip


def print_dt(cable: Cable, frame: dict) -> None:
    """The cable's unitary reads against its backward-Euler step: the reference converges."""
    (tau_s, tau_gs, shares), at, g_site = kinetics(), frame["sites"], frame["g_site_ns"]
    print("\n  the cable against its step, the unitary of the frame rows: dt ms, the soma's peak "
          "mV and half-width ms, the SIZ's peak, the clamp's peak pA at Kazama's hold")  # fmt: skip
    for dt in (0.1, 0.05, 0.025, 0.0125):
        one = unitary(cable, g_site, at, tau_s, tau_gs, shares, dt=dt)
        held = unitary(cable, g_site, at, tau_s, tau_gs, shares, hold=KAZAMA_HOLD_MV, dt=dt)
        print(f"    {dt:7.4f}{one['soma'].max():9.4f}{half_width(one['soma'], dt):8.2f}"
              f"{one['siz'].max():9.4f}{-held['current'].min():9.3f}")  # fmt: skip


def frame_table(cable: Cable, tau_s: float | None = None) -> dict[str, float]:
    """The frame rows: the recording, the point neuron and the cable, one row each."""
    import pandas as pd  # noqa: PLC0415 - the recording's rows

    from learn2fly.olfaction import operating  # noqa: PLC0415 - the pinned unitary EPSP

    obs = operating.scalar_rows(pd.read_parquet(operating.KAZAMA_TARGETS))
    at = obs.set_index(["observable", "glomerulus"])
    r = frame_rows(cable, tau_s=tau_s)
    tau_m = lif.FAMILIES[("class", "ALPN")][3]
    t = np.arange(round(UNITARY_MS / DT)) * DT
    fast, slow = lif.orn_shares(r["tau_s"])
    g = fast * np.exp(-t / r["tau_s"]) + slow * np.exp(-t / lif.GS[("class", "ALPN")])
    point_hw = half_width(point_epsp(g / (fast + slow), 1.0, tau_m))  # the shape alone
    point_q = float(g.sum() * DT / g[0])
    print(
        f"\n  the frame rows, the unitary on {SITES} tuft branches at the local decay "
        f"{r['tau_s']} ms scaled to {operating.EPSP_MV} mV at the soma ({r['g_unitary_ns']:.2f} "
        f"nS, {r['site_peak_mv']:.1f} mV at a site, {r['tuft_peak_mv']:.1f} over the tuft), the "
        f"clamp at Kazama's hold, {KAZAMA_HOLD_MV:.0f} mV from the rest:"
    )

    def row(name: str, rec: str, point: str, cable_: str) -> None:
        print(f"    {name:44s}{rec:>46s}{point:>14s}{cable_:>14s}")

    row("row", "recorded", "point", "cable")
    row("somatic uEPSP half-width, ms, VM2 (Fig 2A)",
        f"{at.value[('uEPSP half-width', 'VM2')]:.0f}", f"{point_hw:.1f}",
        f"{r['soma_half_width_ms']:.1f}")  # fmt: skip
    charge, peak = at.value[("uEPSC charge", "VM2")], at.value[("uEPSC peak", "VM2")]
    row("somatic clamp charge over peak, ms (Fig 2A)", f"{charge / peak:.1f}", f"{point_q:.1f}",
        f"{r['clamp_charge_over_peak_ms']:.1f}")  # fmt: skip
    # The clamp's peak times the somatic resistance per mV of uEPSP has no unit and no cell size
    # in it, so the four recorded glomeruli and Gouwens' DM1 share one row.
    ratio = {}
    for glom in ("DM6", "VM2", "DL5", "DM4"):
        rows = [at.loc[(k, glom)] for k in ("uEPSC", "uEPSP", "input resistance")]
        value = rows[0]["value"] / rows[1]["value"] * rows[2]["value"] / 1e3
        ratio[glom] = (value, value * np.sqrt(sum((x["sem"] / x["value"]) ** 2 for x in rows)))
    mine = r["clamp_peak_pa"] / operating.EPSP_MV * r["r_soma_mohm"] / 1e3
    row(
        "clamp peak x R_in per mV of uEPSP",
        " ".join(f"{k} {v:.2f}+-{s:.2f}" for k, (v, s) in ratio.items()),
        "",
        f"{mine:.2f}",
    )
    row("mEPSC at the soma, pA", "1.71 (Fig S3); quantal 1.05 (Fig 5C)", "",
        f"{r['mepsc_pa']:.2f}")  # fmt: skip
    row("the SIZ's uEPSP over the soma's, and its SD", "", "1",
        f"{r['siz_peak_mv'] / r['soma_peak_mv']:.2f}, {r['sd_siz_over_soma']:.2f}")  # fmt: skip
    # What the uEPSC at one hold and the uEPSP at rest identify: their ratio moves with the
    # reversal only through the two driving forces, so its recorded spread bounds the reversal.
    swept = {e: frame_rows(cable, tau_s=tau_s, e_rev=e) for e in (-20.0, 20.0, 40.0)}
    values = np.array([v for v, _ in ratio.values()])
    print("    the same ratio at a reversal of -20, 0, 20 and 40 mV: "
          + ", ".join(f"{x['clamp_peak_pa'] / operating.EPSP_MV * x['r_soma_mohm'] / 1e3:.2f}"
                      for x in (swept[-20.0], r, swept[20.0], swept[40.0]))
          + f"; the four glomeruli span {values.min():.2f} to {values.max():.2f} about "
          f"{values.mean():.2f}, so the pair fixes the product of conductance and driving force "
          "and not the reversal")  # fmt: skip
    return r


def print_check(cable: Cable, red0: Reduction, g: np.ndarray, dt: float, held_steps: int) -> None:
    """The reduction against the cable on what built neither: a probe's record, and a reset."""
    # `g` goes over every terminal branch, the cable's scaled so both somatic unitaries agree;
    # the reset holds both bifurcations at 0 for `held_steps`, then frees them under the mean.
    sites = np.flatnonzero(cable.terminal)
    tau_s, tau_gs, shares = kinetics()
    one = unitary(cable, 1.0 / sites.size, sites, tau_s, tau_gs, shares)
    u_red = fire(prepare(red0, np.stack([one["g"], *np.zeros((3, one["g"].size))]), DT),
                 v0=np.zeros(3))["m"].max()  # fmt: skip
    scale = u_red / one["soma"].max() / sites.size
    e_e, e_i, e_k = (e - REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    i_in = (g[0] + g[2]) * e_e + g[1] * e_i + g[3] * e_k
    fine = round(dt / DT)
    mask = np.zeros(cable.area.size)
    mask[sites] = scale
    loaded = conductance_matrix(cable) + sparse.diags(mask * g.sum(0).mean())
    steady = sla.spsolve(loaded.tocsc(), mask * i_in.mean())
    got = march(cable, sites, np.repeat(g.sum(0), fine) * scale, np.repeat(i_in, fine) * scale,
                v0=steady)  # fmt: skip
    red = fire(prepare(red0, g, dt))
    print(
        f"\n  the reduction against the cable on a held-out {g.shape[1] * dt / 1000:.0f} s of a "
        f"probe's conductances over {sites.size} branches, the cable's scaled by "
        f"{scale * sites.size:.3f} so the somatic unitaries agree: mean mV, SD mV, then the "
        "reduction's correlation with the cable and its RMS difference"
    )
    for name, mine, theirs in (("soma", red["m"], got["v"][fine - 1 :: fine, 0]),
                               ("SIZ", red["h"], got["v"][fine - 1 :: fine, 1])):  # fmt: skip
        print(f"    {name:5s} cable {theirs.mean():6.2f} {theirs.std():5.2f}   reduction "
              f"{mine.mean():6.2f} {mine.std():5.2f}   r {np.corrcoef(mine, theirs)[0, 1]:.4f}   "
              f"rms {np.sqrt(((mine - theirs) ** 2).mean()):.3f}")  # fmt: skip
    hold_ms, after = held_steps * dt, np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
    n_hold, n_free = round(hold_ms / DT), round(after[-1] / DT)
    flat = np.full(n_hold + n_free, g.sum(0).mean() * scale)
    flat_i = np.full(flat.size, i_in.mean() * scale)
    held = march(cable, sites, flat[:n_hold], flat_i[:n_hold], v0=steady,
                 clamp=(cable.bifurcation, np.zeros(n_hold)))  # fmt: skip
    free = march(cable, sites, flat[n_hold:], flat_i[n_hold:], v0=held["end"])
    mean_g = np.tile(g.mean(1)[:, None], (1, held_steps + round(after[-1] / dt)))
    drive = prepare(red0, mean_g, dt)
    start = drive.v_in[0]
    back = fire(drive, v0=start, held=held_steps)
    tuft = (cable.region == "tuft") / (cable.region == "tuft").sum()
    print(f"    the bifurcation held at 0 for {hold_ms:.1f} ms, SIZ {steady[cable.siz]:.2f} mV in "
          f"the cable and {red0.siz @ start:.2f} in the reduction; the tuft keeps "
          f"{held['tuft'][-1] / (steady @ tuft):.2f} "
          f"of its depolarisation in the cable and {back['d'][held_steps - 1] / start[0]:.2f} in "
          "the reduction; the SIZ after release, ms: cable, reduction")  # fmt: skip
    print("    " + "; ".join(
        f"{ms:g}: {free['v'][round(ms / DT) - 1, 1]:.2f}, "
        f"{back['h'][held_steps + round(ms / dt) - 1]:.2f}" for ms in after))  # fmt: skip


def print_reduction(cable: Cable, frame: dict) -> None:
    """The star's constants and its unitary beside the cable's, at the soma and the SIZ."""
    red = reduce(cable)
    tau_s, tau_gs, shares = kinetics()
    one = unitary(cable, frame["g_site_ns"], frame["sites"], tau_s, tau_gs, shares)
    got = reduced_unitary(red, one["soma"], tau_s, shares)
    print("\n  the reduction, a star on the bifurcation with nothing fitted: "
          + ", ".join(f"the {n} {g:.3f} nS and {c:.1f} pF on a {a:.2f} nS arm"
                      for n, g, c, a in zip(("tuft", "axon", "soma"), red.g, red.c, red.arm,
                                            strict=True))
          + f"; the SIZ {red.x_siz:.3f} of the way down the axon's arm; its unitary at the soma "
          f"peaks {got['m'].max():.2f} mV at {got['m'].argmax() * DT:.1f} ms, half-width "
          f"{half_width(got['m']):.1f} (the cable {one['soma'].max():.2f} at "
          f"{one['soma'].argmax() * DT:.1f}, {half_width(one['soma']):.1f}), at the SIZ "
          f"{got['h'].max():.2f} at {got['h'].argmax() * DT:.1f} (the cable "
          f"{one['siz'].max():.2f} at {one['siz'].argmax() * DT:.1f}), RMS "
          f"{np.sqrt(((got['m'] - one['soma']) ** 2).mean()):.3f} and "
          f"{np.sqrt(((got['h'] - one['siz']) ** 2).mean()):.3f} mV")  # fmt: skip


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    gouwens = load()
    print_gouwens(gouwens)
    frame = frame_table(gouwens)
    print_dt(gouwens, frame)
    print_reduction(gouwens, frame)
    print(f"\n{time.perf_counter() - t0:.1f}s")
