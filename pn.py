"""Step 3, what fires the PN: Gouwens' cable, its reduction, the exponential term, on the probe."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the cable, its reduction and the mechanisms read against one probe share one home

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla

import lif

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/"
# Gouwens and Wilson 2009's NEURON model (ModelDB 118662): cell 3's fit on morphology 2,
# figure_4a_cell3.hoc, Table 1 and 2; uniform passive membrane, the soma at cable_0.
MODELDB = D + "papers/gouwens-wilson-2009/modeldb/dm1_morph_2.hoc"
R_M, C_M, R_I = 20800.0, 0.79, 266.1  # Ohm cm2, uF/cm2, Ohm cm
SOMA, TUFT, AXON = "cable_0", "cable_127", "cable_2"  # the regions' root sections off cable_1
SIZ_UM = 10.0  # the spike initiation zone: on the axon this far past the bifurcation (Fig 5)
REST_MV = -60.0  # Fig 6's rest; the model is linear, so every read is a deviation from it
SITES = 25  # Fig 6C: the unitary synapse as identical conductances on this many tuft branches
DT = 0.05  # ms, the cable's backward-Euler step
UNITARY_MS = 150.0
SECANT = 3  # solves that put the somatic unitary at EPSP_MV under the local driving force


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


def input_resistance(cable: Cable, at: int) -> float:
    """MOhm at segment `at`: the steady voltage per pA injected there."""
    g = conductance_matrix(cable)
    rhs = np.zeros(cable.area.size)
    rhs[at] = 1.0
    return float(sla.spsolve(g, rhs)[at] * 1e3)


def attenuation(cable: Cable, at: int) -> np.ndarray:
    """Per segment, the steady voltage per mV clamped at segment `at` (Fig 4A's read)."""
    g = conductance_matrix(cable).tolil()
    rhs = -g[:, at].toarray().ravel()
    g[at, :] = 0.0
    g[:, at] = 0.0
    g[at, at] = 1.0
    rhs[at] = 1.0
    return sla.spsolve(g.tocsc(), rhs)


def unitary(  # noqa: PLR0913 - the synapse, its sites, the hold and what to read
    cable: Cable, g_site: float, sites: np.ndarray, tau_s: float, tau_gs: float, shares: tuple,
    clamp: float | None = None, ms: float = UNITARY_MS,
) -> dict[str, np.ndarray]:  # fmt: skip
    """One synaptic event of `g_site` nS at each site: v per segment per step, the clamp current."""
    # Deviations from REST_MV, the driving force local to each site, backward Euler at DT; with
    # `clamp` the soma is held at that deviation and the electrode's current is read.
    n = cable.area.size
    g0 = conductance_matrix(cable)
    steps = round(ms / DT)
    t = np.arange(steps) * DT
    fast, slow = shares
    g_t = g_site * (fast * np.exp(-t / tau_s) + slow * np.exp(-t / tau_gs))
    drive = lif.E_E - REST_MV
    v = np.zeros(n)
    out_v = np.empty((steps, n))
    current = np.empty(steps)
    cap = sparse.diags(cable.c / DT)
    site_mask = np.zeros(n)
    site_mask[sites] = 1.0
    keep = np.ones(n, bool)
    if clamp is not None:
        keep[cable.soma] = False
    for k in range(steps):
        a = g0 + cap + sparse.diags(site_mask * g_t[k])
        rhs = cable.c / DT * v + site_mask * g_t[k] * drive
        if clamp is None:
            v = sla.spsolve(a.tocsc(), rhs)
        else:
            col = a[:, cable.soma].toarray().ravel()
            v_keep = sla.spsolve(a[keep][:, keep].tocsc(), rhs[keep] - col[keep] * clamp)
            v = np.empty(n)
            v[keep], v[cable.soma] = v_keep, clamp
            current[k] = float(a[cable.soma].toarray().ravel() @ v - rhs[cable.soma])
        out_v[k] = v
    return {"t": t, "v": out_v, "current": current if clamp is not None else None,
            "g": g_t * sites.size}  # fmt: skip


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


def point_resistance(g_ns: np.ndarray, peak_mv: float, tau_m: float) -> float:
    """MOhm at which the point neuron's EPSP for `g_ns` per step peaks at `peak_mv`."""
    lo, hi = 1e-3, 100.0
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if point_epsp(g_ns, mid, tau_m).max() > peak_mv else (mid, hi)
    return float(np.sqrt(lo * hi) * 1e3)


def half_width(v: np.ndarray, dt: float = DT) -> float:
    return float((v > v.max() / 2).sum() * dt)


def frame_rows(
    cable: Cable, seed: int = 0, sites: int = SITES, tau_s: float | None = None
) -> dict[str, float]:
    """The unitary on `sites` tuft branches at the family's kinetics, scaled to EPSP_MV."""
    import operating  # noqa: PLC0415 - the pinned unitary EPSP

    rng = np.random.default_rng(seed)
    at = rng.choice(np.flatnonzero(cable.terminal), sites, replace=False)
    tau_s = lif.TAU_S[("class", "ALPN")] if tau_s is None else tau_s
    tau_gs = lif.GS[("class", "ALPN")]
    fast, slow = lif.orn_shares(tau_s)
    shares = (fast / (fast + slow), slow / (fast + slow))
    scale = 0.1  # nS per site; the site's driving force saturates, so the peak is solved for
    for _ in range(SECANT):
        one = unitary(cable, scale, at, tau_s, tau_gs, shares)
        scale *= operating.EPSP_MV / one["v"][:, cable.soma].max()
    one = unitary(cable, scale, at, tau_s, tau_gs, shares)
    v = one["v"]
    current = unitary(cable, scale, at, tau_s, tau_gs, shares, clamp=0.0)["current"]
    soma, siz = v[:, cable.soma], v[:, cable.siz]
    tau_m = lif.FAMILIES[("class", "ALPN")][3]
    r_point = point_resistance(
        -current.min() / (lif.E_E - REST_MV) * one["g"] / one["g"][0], operating.EPSP_MV, tau_m
    )
    mini = unitary(cable, scale, at[:1], tau_s, tau_gs, shares, clamp=0.0)["current"]
    peak_at = current.argmin()
    after = current[peak_at:] / current[peak_at]
    return {
        "tau_s": tau_s,
        "clamp_efold_ms": float(np.argmax(after < np.exp(-1)) * DT),
        "clamp_peak_ms": float(peak_at * DT),
        "g_site_ns": scale, "g_unitary_ns": scale * sites,
        "soma_peak_mv": float(soma.max()), "soma_half_width_ms": half_width(soma),
        "soma_peak_ms": float(one["t"][soma.argmax()]),
        "siz_peak_mv": float(siz.max()), "siz_half_width_ms": half_width(siz),
        "site_peak_mv": float(v[:, at].max(0).mean()),
        "tuft_peak_mv": float(v[:, cable.region == "tuft"].mean(1).max()),
        "clamp_peak_pa": float(-current.min()), "clamp_charge_pa_ms": float(-current.sum() * DT),
        "clamp_charge_over_peak_ms": float(current.sum() / current.min() * DT),
        "mepsc_pa": float(-mini.min()),
        "r_soma_mohm": input_resistance(cable, cable.soma),
        "r_point_mohm": r_point,
        "sd_siz_over_soma": float(np.sqrt((siz**2).sum() / (soma**2).sum())),
        "dc_siz_over_soma": float(siz.sum() / soma.sum()),
        "siz_threshold_mv": float(attenuation(cable, cable.soma)[cable.siz] * threshold_distance()),
    }  # fmt: skip


def threshold_distance() -> float:
    """mV from the PN's recorded rest to its recorded threshold at the soma (FAMILIES)."""
    rest, v_th = lif.FAMILIES[("class", "ALPN")][:2]
    return v_th - rest


# The reduction: the tuft (D), the hub with the SIZ and the axon's load (H), the soma with
# its neurite (M); one membrane time constant, the axon's effective capacitance fitted once.
class Reduction(NamedTuple):
    g_d: float  # nS, the tuft's membrane
    c_d: float  # pF
    g_dh: float  # nS, the tuft's trunk into the hub
    g_h: float  # nS, the hub's membrane with the axon's steady load
    c_h: float  # pF, the axon's effective capacitance
    g_hm: float  # nS, the primary neurite
    g_m: float  # nS, the soma and neurite's membrane
    c_m: float  # pF


def dc_reads(cable: Cable) -> dict[str, float]:
    """The cable's steady reads the reduction is solved from."""
    att_m = attenuation(cable, cable.soma)
    att_h = attenuation(cable, cable.siz)
    tuft = cable.region == "tuft"
    return {
        "r_m": input_resistance(cable, cable.soma), "r_h": input_resistance(cable, cable.siz),
        "m_to_h": float(att_m[cable.siz]), "h_to_m": float(att_h[cable.soma]),
        "h_to_d": float(att_m[tuft].mean() / att_m[cable.siz]),
    }  # fmt: skip


def reduce(cable: Cable, unitary: dict[str, np.ndarray], tau_s: float, shares: tuple) -> Reduction:
    """The reduction: conductances solved from the DC reads, capacitances fitted on the unitary."""
    # The tuft's membrane is its area's; the hub's, the neurite's and the soma's come from the
    # four DC reads exactly; the two capacitances the cable's charging hides are fitted.
    from scipy.optimize import minimize  # noqa: PLC0415 - one fit

    dc = dc_reads(cable)
    tau_m = R_M * C_M * 1e-3
    g_d = cable.area[cable.region == "tuft"].sum() * 1e-8 / R_M * 1e9
    g_dh = g_d * dc["h_to_d"] / (1 - dc["h_to_d"])
    tuft = g_dh * g_d / (g_dh + g_d)  # the tuft's load on the hub
    k_hm = dc["m_to_h"] / (1 - dc["m_to_h"])  # g_hm over the hub-side load
    k_m = (1 - dc["h_to_m"]) / dc["h_to_m"]  # g_m over g_hm
    load = 1e3 / dc["r_h"] / (1 + k_hm * k_m / (1 + k_m))  # g_h + tuft, from R_H
    g_h, g_hm = load - tuft, k_hm * load
    g_m = k_m * g_hm
    base = Reduction(g_d, g_d * tau_m, g_dh, g_h, g_h * tau_m, g_hm, g_m, g_m * tau_m)
    want = np.stack((unitary["m"], unitary["h"]))

    def loss(q: np.ndarray) -> float:
        red = base._replace(c_d=float(np.exp(q[0])), c_h=float(np.exp(q[1])))
        got = reduced_unitary(red, unitary["m"], tau_s, shares)
        return float(((np.stack((got["m"], got["h"])) - want) ** 2).mean())

    res = minimize(loss, np.log([base.c_d, base.c_h]), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-8})  # fmt: skip
    return base._replace(c_d=float(np.exp(res.x[0])), c_h=float(np.exp(res.x[1])))


def reduced_unitary(
    red: Reduction, unitary_soma: np.ndarray, tau_s: float, shares: tuple
) -> dict[str, np.ndarray]:
    """The reduction's response to one event on the tuft, scaled to the cable's somatic peak."""
    steps = unitary_soma.size
    t = np.arange(steps) * DT
    fast, slow = shares
    g = fast * np.exp(-t / tau_s) + slow * np.exp(-t / lif.GS[("class", "ALPN")])
    out = reduced_run(red, g, np.zeros(steps), np.zeros(steps), np.zeros(steps), DT)
    scale = unitary_soma.max() / out["m"].max()
    return {k: v * scale for k, v in out.items()}


def reduced_run(  # noqa: PLR0913 - the three compartments' inputs
    red: Reduction, ge: np.ndarray, gi: np.ndarray, gs: np.ndarray, gb: np.ndarray, dt: float,
    hold_pa: float = 0.0, e_l: float = 0.0, v_th: float | None = None, v_reset: float = 0.0,
    refractory: int = 0,
) -> dict[str, np.ndarray]:  # fmt: skip
    """The reduction per step, deviations from REST_MV: the kernel's scheme per compartment."""
    # Exponential Euler per compartment with the neighbours frozen at the step's start, the
    # conductances on the tuft, a holding current on the soma, the threshold and reset at the hub.
    steps = ge.size
    c_dh, c_hd = red.g_dh / red.g_d, red.g_dh / red.g_h
    c_hm, c_mh = red.g_hm / red.g_h, red.g_hm / red.g_m
    r_d, r_m = 1 / red.g_d, 1 / red.g_m
    tau_d, tau_h, tau_m = red.c_d / red.g_d, red.c_h / red.g_h, red.c_m / red.g_m
    e_e, e_i, e_k = (e - REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    v_d = v_h = v_m = 0.0
    out = np.empty((3, steps))
    spikes, ref = [], 0
    for k in range(steps):
        total = r_d * (ge[k] + gi[k] + gs[k] + gb[k]) + c_dh
        drive = r_d * ((ge[k] + gs[k]) * e_e + gi[k] * e_i + gb[k] * e_k)
        v_inf = (e_l + drive + c_dh * v_h) / (1 + total)
        v_d_new = v_inf + (v_d - v_inf) * np.exp(-dt / tau_d * (1 + total))
        if ref > 0:
            ref -= 1
            v_h_new = v_h
        else:
            total = c_hd + c_hm
            v_inf = (e_l + c_hd * v_d + c_hm * v_m) / (1 + total)
            v_h_new = v_inf + (v_h - v_inf) * np.exp(-dt / tau_h * (1 + total))
        total = c_mh
        v_inf = (e_l + c_mh * v_h + r_m * hold_pa) / (1 + total)
        v_m_new = v_inf + (v_m - v_inf) * np.exp(-dt / tau_m * (1 + total))
        v_d, v_h, v_m = v_d_new, v_h_new, v_m_new
        if v_th is not None and ref == 0 and v_h > v_th:
            spikes.append(k)
            v_h, ref = v_reset, refractory
        out[:, k] = v_d, v_h, v_m
    return {"d": out[0], "h": out[1], "m": out[2], "spikes": np.array(spikes)}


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


# The selection probe: the lobe under the default rates and under Kazama's with the recorded
# glomeruli's PNs probed; each mechanism is integrated offline from its conductances.
PROBED = ("DM1_lPN", "DM4_adPN", "DM6_adPN", "VM2_adPN", "DL5_adPN")
REST_MS = 3000.0
SEEDS = 3
FV_HOLD_PA = (-20.0, -10.0, 0.0, 10.0, 20.0, 40.0, 60.0)  # the holding sweep at the soma
FV_PIN_MV = -40.0  # Gouwens' frame: the column the threshold is pinned on, the deepest read
# Gouwens Fig 8B and 8C: low sodium hyperpolarizes the rest by about 10 mV, of which TTX takes
# 1.9 to 5.1; the exponential term's resting current is the TTX-sensitive share.
REST_SHIFT_MV = {"TTX-sensitive": 3.5, "whole": 10.0}


def probes(
    c: object, p: lif.Params, seeds: int = SEEDS, *, prep: bool = False
) -> tuple[object, np.ndarray, list[lif.Spikes]]:
    """The lobe alone for REST_MS per seed, PROBED's cells recorded: subgraph, cells, spikes."""
    import kazama  # noqa: PLC0415 - the preparation
    import operating  # noqa: PLC0415 - the lobe
    import parallel  # noqa: PLC0415 - the runs

    sub, _, _ = operating.antennal_lobe(kazama.preparation(c) if prep else c)
    probe = np.concatenate([sub.select([t]) for t in PROBED])
    jobs = [lif.Job(sub, p, REST_MS, [], seed, probe) for seed in range(seeds)]
    return sub, probe, parallel.run_many(jobs)


def replay(  # noqa: PLR0913 - the cell's constants and the mechanism's
    rule: dict[str, float], g: np.ndarray, v0: float, *, hold_pa: float = 0.0,
    v_th: float | None = None, delta_t: float | None = None, refractory: int = 22,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The point neuron from the probe's conductances: v per step, the spike steps."""
    # Each step's conductance is its record over the decay factor (the probe records after the
    # decay); `delta_t` adds Delta_T exp((v - v_th) / Delta_T) with the spike at v_th + Delta_T.
    ge, gi = g[0] / rule["ag"], g[1] / rule["ag"]
    gs, gb = g[2] / rule["ags"], g[3] / rule["agb"]
    r, leak, am, dt_tau = rule["r"], rule["v_rest"], rule["am"], rule["dt_tau"]
    v_th = rule["v_th"] if v_th is None else v_th
    cut = v_th if delta_t is None else v_th + delta_t
    v, ref, out, spikes = v0, 0, np.empty(g.shape[1]), []
    for k in range(1, g.shape[1]):
        if ref > 0:
            ref -= 1
        if ref == 0:
            total = r * (ge[k] + gi[k] + gb[k] + gs[k])
            drive = r * ((ge[k] + gs[k]) * lif.E_E + gi[k] * lif.E_I + gb[k] * lif.E_K + hold_pa)
            if delta_t is not None:
                drive += delta_t * np.exp((v - v_th) / delta_t)
            v_inf = (leak + drive) / (1 + total)
            v = v_inf + (v - v_inf) * am * np.exp(-dt_tau * total)
            if v > cut:
                spikes.append(k)
                v, ref = rule["v_reset"], refractory
        out[k] = v
    out[0] = v0
    return out, np.array(spikes, int)


def rest_shift_delta(v_th: float, rest: float, shift_mv: float) -> float:
    """Delta_T at which the exponential term holds the rest `shift_mv` above the leak alone."""
    lo, hi = 0.1, 100.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if mid * np.exp((rest - v_th) / mid) > shift_mv else (mid, hi)
    return float(np.sqrt(lo * hi))


def separatrix(v_th: float, rest: float, delta_t: float) -> float:
    """mV above the rest of the exponential term's unstable point, where a runaway begins."""
    slope = np.exp((rest - v_th) / delta_t)
    lo, hi = 0.0, 200.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if delta_t * slope * (np.exp(mid / delta_t) - 1) < mid else (lo, mid)
    return (lo + hi) / 2


def leak_reduced(red: Reduction, mean_g: np.ndarray, rest_m: float) -> tuple[float, float]:
    """The reduction's leak that puts the soma at `rest_m` under the tuft's mean conductances."""
    # Steady state: the tuft's conductances at their means, deviations from REST_MV; the system
    # is affine in the leak, so two solves give it, and the hub's rest comes with it.
    ge, gi, gs, gb = mean_g
    e_e, e_i, e_k = (e - REST_MV for e in (lif.E_E, lif.E_I, lif.E_K))
    drive = (ge + gs) * e_e + gi * e_i + gb * e_k

    def steady(e_l: float) -> tuple[float, float]:
        a = np.array(
            [
                [red.g_d + ge + gi + gs + gb + red.g_dh, -red.g_dh, 0.0],
                [-red.g_dh, red.g_h + red.g_dh + red.g_hm, -red.g_hm],
                [0.0, -red.g_hm, red.g_m + red.g_hm],
            ]
        )
        b = np.array([red.g_d * e_l + drive, red.g_h * e_l, red.g_m * e_l])
        v = np.linalg.solve(a, b)
        return float(v[2]), float(v[1])

    m0, h0 = steady(0.0)
    m1, h1 = steady(1.0)
    e_l = (rest_m - m0) / (m1 - m0)
    return e_l, h0 + (h1 - h0) * e_l


def scaled(red: Reduction, factor: float) -> Reduction:
    """The reduction for a PN whose tuft is `factor` times Gouwens' (its input synapses' ratio)."""
    return red._replace(g_d=red.g_d * factor, c_d=red.c_d * factor, g_dh=red.g_dh * factor)


def frame_table(cable: Cable, tau_s: float | None = None) -> dict[str, float]:
    """B's frame rows: the recording, the point neuron and the cable, one row each."""
    import pandas as pd  # noqa: PLC0415 - the recording's rows

    import operating  # noqa: PLC0415 - the pinned unitary EPSP

    obs = operating.scalar_rows(pd.read_parquet(operating.KAZAMA_TARGETS))
    at = obs.set_index(["observable", "glomerulus"]).value
    r = frame_rows(cable, tau_s=tau_s)
    tau_m = lif.FAMILIES[("class", "ALPN")][3]
    t = np.arange(round(UNITARY_MS / DT)) * DT
    fast, slow = lif.orn_shares(r["tau_s"])
    g = fast * np.exp(-t / r["tau_s"]) + slow * np.exp(-t / lif.GS[("class", "ALPN")])
    point_hw = half_width(point_epsp(g / (fast + slow), 1.0, tau_m))  # the shape alone
    point_q = float(g.sum() * DT / g[0])
    print(
        f"  B's frame rows, the unitary on {SITES} tuft branches at the local decay "
        f"{r['tau_s']} ms scaled to {operating.EPSP_MV} mV at the soma ({r['g_unitary_ns']:.2f} "
        f"nS, {r['site_peak_mv']:.1f} mV at a site, {r['tuft_peak_mv']:.1f} over the tuft):"
    )

    def row(name: str, rec: str, point: str, cable_: str) -> None:
        print(f"    {name:44s}{rec:>34s}{point:>14s}{cable_:>14s}")

    row("row", "recorded", "point", "cable")
    row("somatic uEPSP half-width, ms, VM2 (Fig 2A)", f"{at[('uEPSP half-width', 'VM2')]:.0f}",
        f"{point_hw:.1f}", f"{r['soma_half_width_ms']:.1f}")  # fmt: skip
    charge, peak = at[("uEPSC charge", "VM2")], at[("uEPSC peak", "VM2")]
    row("somatic clamp charge over peak, ms (Fig 2A)", f"{charge / peak:.1f}", f"{point_q:.1f}",
        f"{r['clamp_charge_over_peak_ms']:.1f}")  # fmt: skip
    row(
        "somatic clamp peak per mV of uEPSP, pA/mV",
        "2.4 DM6, 2.4 VM2, 5.3 DL5, 5.9 DM4",
        "",
        f"{r['clamp_peak_pa'] / operating.EPSP_MV:.1f}",
    )
    ratio = {g_: lif.R_X_N / n / (at[("input resistance", g_)] / 1e3) for g_, n in
             (("DM6", 2231.0), ("VM2", 2065.0), ("DL5", 6839.0), ("DM4", 6801.0))}  # fmt: skip
    row("point-equivalent R over the somatic R_in",
        " ".join(f"{k} {v:.2f}" for k, v in ratio.items()), "1 (the rule)",
        f"{r['r_point_mohm'] / r['r_soma_mohm']:.2f}")  # fmt: skip
    row("mEPSC at the soma, pA", "1.71 (Fig S3); quantal 1.05 (Fig 5C)", "",
        f"{r['mepsc_pa']:.2f}")  # fmt: skip
    row("the SIZ's uEPSP over the soma's, and its SD", "", "1",
        f"{r['siz_peak_mv'] / r['soma_peak_mv']:.2f}, {r['sd_siz_over_soma']:.2f}")  # fmt: skip
    row("the somatic threshold read at the SIZ, mV above rest", f"{threshold_distance():.1f}",
        f"{threshold_distance():.1f}", f"{r['siz_threshold_mv']:.1f}")  # fmt: skip
    return r


def print_exponential() -> None:
    """A's closed form: Delta_T from the rest shift, and where the separatrix lands."""
    rest, v_th = lif.FAMILIES[("class", "ALPN")][:2]
    print(f"  A, the exponential term on the PN with v_T the recorded threshold "
          f"{v_th - rest:.1f} mV above rest:")  # fmt: skip
    for label, shift in REST_SHIFT_MV.items():
        delta = rest_shift_delta(v_th, rest, shift)
        print(f"    pinned on the {label} rest shift {shift} mV: Delta_T {delta:.1f} mV, the "
              f"separatrix {separatrix(v_th, rest, delta):.1f} mV above rest, the effective "
              f"leak {1 - np.exp((rest - v_th) / delta):.2f} of the passive one")  # fmt: skip


class Probe(NamedTuple):
    """One preparation's probe: the cells, their rule rows, the runs, the anatomy they scale by."""

    cells: np.ndarray
    types: np.ndarray
    rules: dict[str, np.ndarray]
    spikes: list[lif.Spikes]
    tuft: np.ndarray  # each cell's input synapses over the DM1 lPN's, the tuft's scale
    g_orn: np.ndarray  # nS, the point model's conductance per cognate ORN spike per cell


def probe(c: object, p: lif.Params, seeds: int, *, prep: bool) -> Probe:
    import operating  # noqa: PLC0415 - the synapse count per ORN

    sub, cells, spikes = probes(c, p, seeds, prep=prep)
    types = sub.neurons.type.to_numpy()[cells]
    rules = {k: v[cells].copy() for k, v in lif.rules(sub, p).items()}
    dm1 = float(np.median(c.in_synapses[c.select(["DM1_lPN"])]))
    per_orn = {t: operating.synapses_per_orn(c, t.split("_")[0], t) for t in PROBED}
    g_orn = np.array([per_orn[t] * lif.G_SYN * lif.ORN_PN_GAIN for t in types])
    return Probe(cells, types, rules, spikes, sub.in_synapses[cells] / dm1, g_orn)


def probe_reads(pr: Probe, red0: Reduction, att: float, dt: float) -> list[dict]:
    """Per probed cell: the somatic SD and the rate under the point neuron, A and B."""
    # B's input is scaled so the reduction's somatic unitary is the point model's, its tuft by
    # the cell's input synapses, its threshold the attenuation times the distance above the hub.
    rest_m = lif.FAMILIES[("class", "ALPN")][0] - REST_MV
    steps = round(UNITARY_MS / DT)
    tau_s = lif.TAU_S[("class", "ALPN")]
    fast, slow = lif.orn_shares(tau_s)
    ge_unit = fast / (fast + slow) * np.exp(-np.arange(steps) * dt / tau_s)
    gs_unit = slow / (fast + slow) * np.exp(-np.arange(steps) * dt / lif.GS[("class", "ALPN")])
    zero = np.zeros(steps)
    seconds = REST_MS / 1000 * len(pr.spikes)
    rows = []
    for q, (cell, typ) in enumerate(zip(pr.cells, pr.types, strict=True)):
        rule = {k: float(v[q]) for k, v in pr.rules.items()}
        red = scaled(red0, float(pr.tuft[q]))
        g_orn = float(pr.g_orn[q])
        u_point = point_epsp(g_orn * (ge_unit + gs_unit), rule["r"], dt / rule["dt_tau"], dt).max()
        u_red = reduced_run(red, g_orn * ge_unit, zero, g_orn * gs_unit, zero, dt)["m"].max()
        delta = rest_shift_delta(rule["v_th"], rule["v_reset"], REST_SHIFT_MV["TTX-sensitive"])
        decays = np.array([rule["ag"], rule["ag"], rule["ags"], rule["agb"]])[:, None]
        got = {"sd": [], "point": 0, "A": 0, "B": 0, "hub_sd": []}
        for s in pr.spikes:
            vq, gq = s.v[q], s.g[q]
            got["sd"].append(vq.std())
            got["point"] += replay(rule, gq, vq[0])[1].size
            got["A"] += replay(rule, gq, vq[0], delta_t=delta)[1].size
            on_tuft = gq * (u_point / u_red) / decays
            e_l, rest_h = leak_reduced(red, on_tuft.mean(1), rest_m)
            out = reduced_run(red, *on_tuft, dt, e_l=e_l, v_th=rest_h + att * threshold_distance(),
                              v_reset=rest_h, refractory=22)  # fmt: skip
            got["B"] += out["spikes"].size
            got["hub_sd"].append(out["h"].std())
        rows.append({"type": typ, "cell": int(cell), "sd_mv": float(np.mean(got["sd"])),
                     "point_hz": got["point"] / seconds, "a_hz": got["A"] / seconds,
                     "b_hz": got["B"] / seconds, "b_hub_sd_mv": float(np.mean(got["hub_sd"])),
                     "b_scale": u_point / u_red})  # fmt: skip
    return rows


def fv_sweep(pr: Probe, q: int, holds: tuple = FV_HOLD_PA) -> list[tuple]:
    """The point neuron's rate against its mean somatic potential under a holding current."""
    rule = {k: float(v[q]) for k, v in pr.rules.items()}
    out = []
    for hold in holds:
        means, spikes = [], 0
        for s in pr.spikes:
            trace, spk = replay(rule, s.g[q], s.v[q][0], hold_pa=hold)
            means.append(trace.mean())
            spikes += spk.size
        out.append((hold, float(np.mean(means)), spikes / (REST_MS / 1000 * len(pr.spikes))))
    return out


def print_probe(pr: Probe, label: str, red0: Reduction, att: float, dt: float) -> None:
    rows = probe_reads(pr, red0, att, dt)
    print(
        f"\n  {label}: per probed cell over {len(pr.spikes)} seeds x {REST_MS / 1000:.0f} s, "
        "the somatic SD, then Hz under the point neuron, A and B (B's hub SD and input scale)"
    )
    print(f"    {'type':10s}{'cell':>6s}{'sd mV':>7s}{'point':>7s}{'A':>7s}{'B':>7s}{'hub sd':>8s}"
          f"{'scale':>7s}")  # fmt: skip
    for r in rows:
        print(f"    {r['type']:10s}{r['cell']:6d}{r['sd_mv']:7.2f}{r['point_hz']:7.2f}"
              f"{r['a_hz']:7.2f}{r['b_hz']:7.2f}{r['b_hub_sd_mv']:8.2f}"
              f"{r['b_scale']:7.2f}")  # fmt: skip


def print_fv(pr: Probe) -> None:
    """The point neuron's f-V on Gouwens Fig 7C's axis beside the digitized columns."""
    import pandas as pd  # noqa: PLC0415 - the recording's rows

    import operating  # noqa: PLC0415 - the recording's rows

    obs = pd.read_parquet(operating.KAZAMA_TARGETS)
    fv = obs[obs.observable == "rate at potential"]
    print(
        "\n  the whole-cell rate against the somatic potential, Gouwens Fig 7C's frame "
        f"(uncorrected by {lif.JUNCTION_MV:.0f} mV): recorded "
        + ", ".join(f"{r.v_mv:.0f} mV {r.value:.1f} +- {r.sem:.1f}" for r in fv.itertuples())
    )
    q = int(np.flatnonzero(pr.types == "DM1_lPN")[0])
    print(
        "    the point neuron, DM1 lPN, under a somatic holding current: "
        + ", ".join(
            f"{hold:+.0f} pA {mean - lif.JUNCTION_MV:.1f} mV {hz:.1f} Hz"
            for hold, mean, hz in fv_sweep(pr, q)
        )
    )


def main(seeds: int) -> int:
    import time  # noqa: PLC0415 - the report's clock

    import connectome  # noqa: PLC0415 - the report alone loads the graph
    import model_identity  # noqa: PLC0415 - the report's identity line

    t0 = time.perf_counter()
    cable = load()
    print_gouwens(cable)
    frame = frame_table(cable)
    print_exponential()
    tau_s = lif.TAU_S[("class", "ALPN")]
    fast, slow = lif.orn_shares(tau_s)
    shares = (fast / (fast + slow), slow / (fast + slow))
    rng = np.random.default_rng(0)
    at = rng.choice(np.flatnonzero(cable.terminal), SITES, replace=False)
    one = unitary(cable, frame["g_site_ns"], at, tau_s, lif.GS[("class", "ALPN")], shares)
    u = {"m": one["v"][:, cable.soma], "h": one["v"][:, cable.siz]}
    red0 = reduce(cable, u, tau_s, shares)
    got = reduced_unitary(red0, u["m"], tau_s, shares)
    att = dc_reads(cable)["m_to_h"]
    print(f"\n  the reduction: tuft {red0.g_d:.2f} nS {red0.c_d:.1f} pF through {red0.g_dh:.0f} "
          f"nS; hub {red0.g_h:.2f} nS {red0.c_h:.2f} pF; neurite {red0.g_hm:.2f} nS; soma "
          f"{red0.g_m:.2f} nS {red0.c_m:.1f} pF; its unitary at the soma peaks "
          f"{got['m'].max():.2f} mV at {got['m'].argmax() * DT:.1f} ms, half-width "
          f"{half_width(got['m']):.1f} (the cable {u['m'].max():.2f} at "
          f"{u['m'].argmax() * DT:.1f}, {half_width(u['m']):.1f}); at the hub "
          f"{got['h'].max():.2f} (the cable {u['h'].max():.2f}); the somatic read reaches the hub "
          f"at {att:.2f}")  # fmt: skip
    c = connectome.load()
    p = lif.Params(gain=lif.NETWORK_GAIN)
    model_identity.print_identity(c, p)
    default = probe(c, p, seeds, prep=False)
    print_probe(default, "the lobe under the default rates", red0, att, p.dt)
    print_probe(probe(c, p, seeds, prep=True), "the lobe under Kazama's preparation", red0, att,
                p.dt)  # fmt: skip
    print_fv(default)
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
