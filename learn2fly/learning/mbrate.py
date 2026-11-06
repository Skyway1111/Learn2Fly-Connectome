"""The whole mushroom body as a rate model on the connectome: the battery's fast learner.

Every synapse among the KCs, MBONs, MB DANs (PAM01-15, PPL101-106), APL, DPM and the MBON-to-DAN
interneurons, each input divided by its cell's anatomical input (the size rule). A KC-to-MBON synapse
takes the DAN type whose territory holds it (the nearest DAN-to-KC synapse of its neuropil within
`build_mb_synapses.COMPARTMENT_UM`); one plastic strength per (KC, MBON, territory). An odour's
KCs are its PN rates through the wiring, under excitability homeostasis and APL's sparseness.
Spikes are the abstraction: every other cell is a threshold-linear rate whose rest is a fixed
point by its bias.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from learn2fly import DATA
from learn2fly.build import build_mb_synapses

GRAPH = f"{DATA}/mbrate-graph.npz"
NOS = ("PPL101", "PAM01")  # Aso 2019: NOS in PPL1-gamma1pedc and PAM-gamma5
LIGHT = -2  # an event's us for light on PPL1-gamma1pedc alone (MB320C), at its shock rate
# Konig 2018 Fig 2: these DANs' activation alone writes approach to an odour a minute later
# (PPL1-gamma2alpha'1's does not); their potentiation runs only on the slow cascade, since
# dopamine just before odour changes gamma1pedc nothing (Hige 2015; Aso and Rubin 2016 at -10 s)
RELIEF = ("PPL101", "PPL106")
# Transmitters acting through metabotropic receptors only: no fast drive (McCurdy 2021 Supp Fig
# 4e: PAM-beta'2a's activation leaves MBON-gamma5beta'2a's activity unmoved)
MODULATORY = ("dopamine", "octopamine", "serotonin", "tyramine")
# A glutamatergic MBON excites a DAN: MBON-alpha1 drives PAM-alpha1 (Ichinose 2015), M4/M6 drive
# the gamma5 DANs (Felsenberg 2018); elsewhere glutamate inhibits (GluClalpha)
M46, GAMMA5 = ("MBON01", "MBON03", "MBON04"), 0  # Felsenberg's M4/M6; PAM01's territory index
HOP = 20  # synapses from MBONs and onto MB DANs that make a cell an MBON-to-DAN interneuron
ALPHA3 = "PPL106"
RULE = (
    "tau_k",
    "tau_k2",
    "k2",
    "tau_1",
    "eta_dep",
    "eta_pot",
    "tau_z",
    "eta_z",
    "da_half_hz",
    "hill",
    "eta_rest",
    "eta_no",
    "adapt_depth",
    "sens_max",
    "sens_rate",
)  # per individual in a batch
TERRITORIES = (*(f"PAM{k:02d}" for k in range(1, 16)), *(f"PPL10{k}" for k in range(1, 7)))
# A reinforcer's drive per DAN type, Hz above rest. PPL1: Huang et al. 2024's voltage-imaged
# spike rates during shock and sucrose (gamma1 unrecorded: its group's, Vrontou 2021). PAM: sugar
# drives every type at Params.sugar_hz but gamma3 (PAM12), which sucrose inhibits (Cohn 2015).
SHOCK_HZ = {"PPL101": 27.8, "PPL102": 28.6, "PPL103": 29.4, "PPL104": 0.8, "PPL105": 0.3,
            "PPL106": 11.4}  # fmt: skip
SUCROSE_HZ = {"PPL101": -3.8, "PPL102": -6.25, "PPL103": -8.7, "PPL104": 2.4, "PPL105": -3.0,
              "PPL106": -6.6, "PAM12": 0.0}  # fmt: skip


@dataclass
class Params:
    # gains on KC-to-MBON, KC-to-DAN, other-to-PPL1, other-to-PAM and every other input: all
    # but g_pam from `gains` (Huang 2024's spike rates; the loops run away near g_rec 9.6), g_pam
    # from `calibrate` (Felsenberg 2018's five massed re-exposures; Huang recorded no PAM)
    g_kc: float = 40.0
    g_kd: float = 4.0
    g_kdp: float = 4.0  # KC-to-PAM: from `network`, the PPL1 odour-to-reinforcer bound
    g_fb: float = 4.0
    # M4/M6 (MBON-beta'2mp, gamma5beta'2a) onto the gamma5 DANs: Felsenberg 2018 Fig 2 shows
    # their activation excites gamma5 (not gamma4); its strength in Hz is unmeasured, so the
    # battery chooses it (`search`)
    g_m46: float = 500.0
    # MBON-gamma1pedc>a/b's GABAergic feedforward inhibition of M4/M6 (Perisse 2016; Owald 2015:
    # M4/M6's CS+ responses rise after aversive training as it lifts); strength unmeasured
    g_ff: float = 100.0
    g_pam: float = 40.0
    g_rec: float = 4.0
    kc_hz: float = 10.0  # a called KC's rate at reliability 1
    kc_rest_hz: float = 0.1  # tonic KC rate (Turner 2008)
    kc_fraction: float = 0.06  # an odour's active KCs, Turner 2008's 6 +- 5% (APL's sparseness)
    # spontaneous rates: Huang 2024's where recorded (REST_HZ), else the recorded types' median
    mbon_rest_hz: float = 11.2
    dan_rest_hz: float = 11.8
    tau_s: float = 0.02  # rate time constant
    # the rule: depression by dopamine on the KC trace, potentiation by the delayed dopamine
    # trace on a KC's onset; every rate and time constant here a start for `calibrate`
    tau_k: float = 0.2  # KC eligibility, fast
    # and slow: a low-pass of KC activity that only long odours charge, so a 0.5 s odour leaves
    # none 6 s on (Handler) while a 10 s odour pairs with dopamine 10 s after it (Aso and Rubin;
    # Galili 2011: trace learning to a 15 s gap); k2 its weight against the fast
    tau_k2: float = 5.52
    k2: float = 0.313
    tau_1: float = 1.51  # each of two stages from dopamine to potentiation (Handler Fig 5E ER Ca)
    # potentiation reads a KC's onset, its rate over this trailing mean: Handler Fig 6D's ER
    # calcium falls only when KC activity follows dopamine; KC odour responses peak at onset
    tau_on: float = 0.5
    # sensory adaptation (Huang 2024 Eq. 3.1): a driven KC's input availability falls toward
    # 1 - adapt_depth with tau_adapt (Murmu 2011) and recovers with tau_recover (Huang's fit);
    # the depth is unmeasured, chosen by the battery
    adapt_depth: float = 0.191
    tau_adapt: float = 20.0
    tau_recover: float = 792.0
    # alpha3 sensitization (Jacob 2021 Fig 4: PPL1-alpha3's odour response grows between two
    # 2 min exposures 15 min apart, gamma2alpha'1's does not): a gain on each alpha3 DAN's KC
    # input rising toward sens_max at sens_rate per Hz of its phasic rate, back to 1 over
    # tau_sens (the memory it writes lasts 2 h, not 4); ceiling and rate chosen by the battery
    sens_max: float = 1.25
    sens_rate: float = 0.0118
    tau_sens: float = 5400.0
    # a write needs a burst: dopamine transduced by a steep Hill curve, half between the largest
    # odour-evoked PPL1 response (9.3 Hz) and the reinforcers' (sugar's 20, shock's 28; Huang 2024),
    # so odour alone leaves gamma2alpha'1 and beta'2 unwritten (Berry 2018; Hattori 2017)
    da_half_hz: float = 16.6
    hill: float = 13.3
    # nitric oxide: rises over minutes (Aso 2019: significant at 10 min, not 5), lasts hours
    # (over half at 6 h); eta_no from `calibrate`: dopamine memory's half-life 2.5 h with NO
    tau_no: float = 300.0
    tau_tag: float = 6 * 3600.0
    eta_no: float = 1.3e-9
    # dopamine without KC activity restores depressed synapses toward their naive strength, so
    # new learning erases old (Berry 2018); from `calibrate`: Fig 6I's three unpaired bursts
    eta_rest: float = 0.00336
    # relief: in RELIEF territories a slow dopamine cascade, rising over a minute and gone by six,
    # potentiates the KCs that start firing within it (Konig 2018 Fig 1B; Aso and Rubin 2016 Fig
    # 1F: 20 to 60 s); tau_z and eta_z from `calibrate`
    tau_z: float = 168.0
    eta_z: float = 0.0395
    eta_dep: float = 0.0428
    eta_pot: float = 0.0355
    w_max: float = 8.0  # model.W_MAX
    sugar_hz: float = 20.0  # sugar's drive onto PAM DANs (assumption: no PAM spike data)
    readout: dict | None = None  # per MBON type, approach per Hz: `readout`, else the sign
    iti_s: float = 25.0
    dt_fine: float = 0.01
    dt_mid: float = 0.05
    dt_coarse: float = 0.2
    dt_rest: float = 5.0


CALIBRATION = f"{DATA}/mbrate-calibration.json"
HANDLER_CUE_S, HANDLER_US_S = 0.5, 0.58  # Handler 2019: the odour, the five ATP pulses' span
READ_S = 1.0  # a test's read window from cue onset
DTYPE = torch.float32  # the rule's smallest write, 1e-6 a step, sits well above its epsilon
FINE_S, EDGE_S = 0.5, 3.0  # after any onset or offset, dt_fine this long, then dt_mid to EDGE_S
QUIET_S = 30.0  # after this long with no stimulus every fast trace is gone


@dataclass
class Graph:
    """Cells ordered KCs, MBONs, DANs, APL and DPM; fixed edges and plastic entries."""

    types: np.ndarray  # per cell
    kcs: int
    mbon: np.ndarray  # cell indices
    dan: np.ndarray
    dan_territory: np.ndarray  # per DAN, its index in TERRITORIES
    pre: np.ndarray  # fixed edges, input-normalized signed weight
    post: np.ndarray
    w: np.ndarray
    e_kc: np.ndarray  # plastic entries: KC row, MBON cell, territory, normalized count
    e_mbon: np.ndarray
    e_terr: np.ndarray
    e_w: np.ndarray
    e_dan: np.ndarray  # per plastic entry, the DAN (index into dan) whose release site is nearest
    body: np.ndarray  # per cell, its bodyId
    valence: np.ndarray = field(default=None)  # per MBON, approach when active

    def __post_init__(self) -> None:
        """Each fixed edge's fast action by its transmitter: none for the metabotropic ones,
        excitation for glutamate onto DANs; and each MBON's valence sign (Aso 2014b: every MBON
        whose activation repels is glutamatergic, every one that attracts GABAergic or
        cholinergic)."""
        from learn2fly.core import connectome  # noqa: PLC0415

        n = connectome.load().neurons
        nt = pd.Series(n.nt.to_numpy(), index=n.bodyId).reindex(self.body).to_numpy()[self.pre]
        glu_dan = (nt == "glutamate") & np.isin(self.post, self.dan) & np.isin(self.pre, self.mbon)
        self.w = np.where(np.isin(nt, MODULATORY), 0.0, np.where(glu_dan, np.abs(self.w), self.w))
        own = pd.Series(n.consensus_nt.to_numpy(), index=n.bodyId).reindex(self.body[self.mbon])
        self.valence = np.where(own.to_numpy() == "glutamate", -1.0, 1.0)


def label(syn: pd.DataFrame, dan_mask: np.ndarray, types: np.ndarray, kc: np.ndarray,
          rows: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per synapse in `rows`, the nearest DAN-to-KC synapse's territory index and DAN (both -1
    past COMPARTMENT_UM of every one): a synapse's dopamine is its nearest release site's."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    xyz = syn[["x_post", "y_post", "z_post"]].to_numpy(float) * (
        build_mb_synapses.NM_PER_VOXEL / 1000
    )
    pre, post, pil = syn.pre.to_numpy(), syn.post.to_numpy(), syn.neuropil.astype(str).to_numpy()
    ref = dan_mask[pre] & kc[post]
    terr = pd.Index(TERRITORIES).get_indexer(types[pre])
    out, cell = np.full(rows.size, -1), np.full(rows.size, -1)
    for name in np.unique(pil[rows]):
        r = ref & (pil == name)
        if not r.any():
            continue
        at = rows[pil[rows] == name]
        dist, j = cKDTree(xyz[r]).query(xyz[at])
        hit = dist <= build_mb_synapses.COMPARTMENT_UM
        src = np.flatnonzero(r)[j[hit]]
        out[np.flatnonzero(pil[rows] == name)[hit]] = terr[src]
        cell[np.flatnonzero(pil[rows] == name)[hit]] = pre[src]
    return out, cell


def build() -> Graph:
    """Cells: KCs, MBONs, MB DANs, APL and DPM, and every other cell taking HOP synapses from
    MBONs and giving HOP to MB DANs (the MBON-to-DAN interneurons, SMP108 among them)."""
    import scipy.sparse as sp  # noqa: PLC0415

    from learn2fly.core import connectome  # noqa: PLC0415

    c = connectome.load()
    types, cls = c.neurons.type.astype(str).to_numpy(), c.neurons["class"].to_numpy()
    kc, mbon, dan = cls == "Kenyon_Cell", cls == "MBON", np.isin(types, TERRITORIES)
    pre = np.repeat(np.arange(c.n), np.diff(c.ptr))
    post, w = c.post, c.weight.astype(float)
    a = sp.csr_matrix((np.abs(w), (pre, post)), shape=(c.n, c.n))
    hop = (np.asarray(a[mbon].sum(0)).ravel() >= HOP) & (
        np.asarray(a[:, dan].sum(1)).ravel() >= HOP
    )
    groups = [kc, mbon, dan, (np.isin(types, ["APL", "DPM"]) | hop) & ~kc & ~mbon & ~dan]
    cells = np.concatenate([np.flatnonzero(x) for x in groups])
    at = np.full(c.n, -1)
    at[cells] = np.arange(cells.size)
    k, m, d = (int(x.sum()) for x in groups[:3])
    keep = (at[pre] >= 0) & (at[post] >= 0) & (w != 0)
    fixed = keep & ~(kc[pre] & mbon[post])
    norm = c.in_synapses
    syn = pd.read_parquet(build_mb_synapses.OUT,
                          columns=["pre", "post", "neuropil", "x_post", "y_post", "z_post"])  # fmt: skip
    rows = np.flatnonzero(kc[syn.pre.to_numpy()] & mbon[syn.post.to_numpy()])
    terr, near = label(syn, dan, types, kc, rows)
    lab = pd.DataFrame({"pre": syn.pre.to_numpy()[rows], "post": syn.post.to_numpy()[rows],
                        "terr": terr, "dan": near})  # fmt: skip
    counts = lab.groupby(["pre", "post", "terr", "dan"]).size().reset_index(name="n")
    plastic, loose = counts[counts.terr >= 0], counts[counts.terr < 0]
    lp, lq = loose.pre.to_numpy(), loose.post.to_numpy()
    pp, pq = plastic.pre.to_numpy(), plastic.post.to_numpy()
    g = Graph(types[cells], k, np.arange(k, k + m), np.arange(k + m, k + m + d),
              pd.Index(TERRITORIES).get_indexer(types[cells][k + m : k + m + d]),
              np.concatenate([at[pre[fixed]], at[lp]]), np.concatenate([at[post[fixed]], at[lq]]),
              np.concatenate([w[fixed] / norm[post[fixed]], loose.n.to_numpy() / norm[lq]]),
              at[pp], at[pq], plastic.terr.to_numpy(), plastic.n.to_numpy() / norm[pq],
              at[plastic.dan.to_numpy()] - (k + m), c.neurons.bodyId.to_numpy()[cells])  # fmt: skip
    np.savez(GRAPH, **{f: getattr(g, f) for f in ("types", "mbon", "dan", "dan_territory", "pre",
                                                   "post", "w", "e_kc", "e_mbon", "e_terr",
                                                   "e_w", "e_dan", "body")}, kcs=k)  # fmt: skip
    return g


def graph() -> Graph:
    if not Path(GRAPH).exists() or "e_dan" not in np.load(GRAPH).files:
        return build()
    z = np.load(GRAPH, allow_pickle=True)
    return Graph(
        z["types"],
        int(z["kcs"]),
        z["mbon"],
        z["dan"],
        z["dan_territory"],
        z["pre"],
        z["post"],
        z["w"],
        z["e_kc"],
        z["e_mbon"],
        z["e_terr"],
        z["e_w"],
        z["e_dan"],
        z["body"],
    )


def codes(odours: dict[str, str], g: Graph) -> dict[str, np.ndarray]:
    """Per key, each KC's evoked drive: Olsen's PN rates above each PN's spontaneous rate at
    Turner's dilution, through the PN-to-KC wiring as a share of the KC's input, over the KC's
    mean drive across `representation.BANK` (excitability homeostasis, Apostolopoulou and Lin
    2020: a KC's threshold tracks its own average input)."""
    from learn2fly.core import connectome  # noqa: PLC0415
    from learn2fly.mushroom_body import kenyon, representation  # noqa: PLC0415

    c = connectome.load()
    sub, _, _ = kenyon.mushroom_body(c)
    named = kenyon.glomeruli(c)
    pn = np.flatnonzero(kenyon.uniglomerular(sub, named))
    kc = pd.Index(sub.neurons.bodyId).get_indexer(g.body[: g.kcs])
    row, col = np.full(sub.n, -1), np.full(sub.n, -1)
    row[kc], col[pn] = np.arange(kc.size), np.arange(pn.size)
    pre, post = sub.pre, sub.post
    m = (col[pre] >= 0) & (row[post] >= 0)
    wiring = np.zeros((kc.size, pn.size))
    np.add.at(wiring, (row[post[m]], col[pre[m]]), np.abs(sub.weight[m]))
    wiring /= sub.in_synapses[kc][:, None]
    at = representation.protocol("turner")
    glom = kenyon.pn_glomeruli(representation.BANK[0], at).index
    spont = dict(zip(glom, kenyon.pn_rate(kenyon._by_glomerulus(kenyon.receptor_rest())  # noqa: SLF001
                                          .reindex(glom).fillna(0.0).to_numpy())))  # fmt: skip
    rest = np.array([spont.get(t.split("_")[0], 0.0) for t in sub.neurons.type.to_numpy()[pn]])

    def drive(label: str) -> np.ndarray:
        return wiring @ np.maximum(kenyon.pn_rates(sub, named, label, at) - rest, 0.0)

    mean = np.mean([drive(o) for o in representation.BANK], 0)
    return {k: drive(v) / np.where(mean > 0, mean, np.inf) for k, v in odours.items()}


def sparse(drive: np.ndarray, fraction: float) -> np.ndarray:
    """APL's normalization as Turner's sparseness: the `fraction` most driven KCs, each at its
    drive over that set's mean, so an active KC averages 1."""
    k = max(1, round(fraction * drive.size))
    top = np.argpartition(-drive, k - 1)[:k]
    top = top[drive[top] > 0]
    out = np.zeros_like(drive)
    out[top] = drive[top] / drive[top].mean()
    return out


class Event(NamedTuple):
    """One stimulus on an individual's clock: a cue's key, or a reinforcer's sign."""

    start: float
    end: float
    cue: str = ""
    us: int = 0


def _plastic(w: torch.Tensor, tag: torch.Tensor, no: torch.Tensor, x: torch.Tensor,
             da: torch.Tensor, late: torch.Tensor, onset: torch.Tensor, ek: torch.Tensor,
             et: torch.Tensor, nos: torch.Tensor, eta_dep: torch.Tensor, eta_rest: torch.Tensor,
             eta_no: torch.Tensor, dt: torch.Tensor, a_no: torch.Tensor, w_max: float,
             tau_tag: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The rule on every plastic synapse, one fused pass: depression by dopamine on the KC
    trace `x`, restoration by dopamine alone, potentiation by the late traces on a KC's onset,
    and nitric oxide (Aso 2019): the same pairing tags NOS+ territories' synapses, and a slow
    potentiation follows the tag, opposing dopamine's depression over minutes to hours.
    `da` and `late` are per DAN, `et` each entry's nearest DAN; `dt` (B, 1) each individual's
    step, `a_no` nitric oxide's relaxation over it."""
    d = da[:, et]
    coincidence = x[:, ek] * d
    dep = eta_dep * coincidence * w - eta_rest * d * torch.relu(1.0 - w)
    tag = tag + dt * (coincidence * nos - tag / tau_tag)
    no = no + a_no * (tag - no)
    pot = (late[:, et] * onset[:, ek] + eta_no * no) * (w_max - w)
    return (w + dt * (pot - dep)).clamp(0.0, w_max), tag, no


def _kc(w: torch.Tensor, ew: torch.Tensor, r: torch.Tensor, ek: torch.Tensor,
        em: torch.Tensor) -> torch.Tensor:  # fmt: skip
    """Each MBON's KC input through the plastic strengths."""
    return torch.zeros_like(r).index_add_(1, em, w * ew * r[:, ek])


@functools.cache
def _compiled(f: Callable) -> Callable:  # compiled on first use: importing inductor costs a second
    return torch.compile(f, dynamic=True)


class Net:
    """A batch of individuals on one clock: rates, plastic strengths and the rule's traces."""

    def __init__(self, g: Graph, p: Params, code: dict[str, np.ndarray], batch: int = 1,
                 device: str | None = None, dtype: torch.dtype = DTYPE) -> None:  # fmt: skip
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.g, self.p, self.dev, self.b = g, p, device, batch
        n = g.types.size
        ft = dtype

        def t(x: object, d: torch.dtype = ft) -> torch.Tensor:
            return torch.as_tensor(x, dtype=d, device=device)

        live = g.post >= g.kcs  # KCs are clamped: their inputs never act
        to_dan = np.isin(g.post, g.dan)
        pam = np.isin(g.post, g.dan[[TERRITORIES[k].startswith("PAM") for k in g.dan_territory]])
        kd = np.where(pam, p.g_kdp, p.g_kd)
        m46 = np.isin(g.types[g.pre], M46) & np.isin(g.post, g.dan[g.dan_territory == GAMMA5])
        other = np.where(m46, p.g_m46, np.where(pam, p.g_pam, p.g_fb))
        ff = np.isin(g.types[g.pre], ("MBON11",)) & np.isin(g.types[g.post], M46)
        gain = np.where(to_dan, np.where(g.pre < g.kcs, kd, other),
                        np.where(ff, p.g_ff, p.g_rec))  # fmt: skip
        self.W = torch.sparse_coo_tensor(np.stack([g.post[live], g.pre[live]]),
                                         (g.w * gain)[live], (n, n), dtype=ft,
                                         device=device).to_sparse_csr()  # fmt: skip
        self.a3 = t(g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)], torch.long)
        k3 = (g.pre < g.kcs) & np.isin(g.post, g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)])
        row = pd.Index(g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)]).get_indexer(g.post[k3])
        self.W3 = torch.sparse_coo_tensor(np.stack([row, g.pre[k3]]), (g.w * gain)[k3],
                                          (self.a3.numel(), n), dtype=ft,
                                          device=device).to_sparse_csr()  # fmt: skip
        self.sens = torch.ones(1, self.a3.numel(), dtype=ft, device=device)  # for the rest
        self.ek, self.em, self.et, self.ed = (t(x, torch.long) for x in (g.e_kc, g.e_mbon,
                                                                          g.e_terr, g.e_dan))  # fmt: skip
        self.ew = t(g.e_w)
        self.keys = list(code)
        self.codes = t(np.stack([sparse(v, p.kc_fraction) for v in code.values()]))
        self.dan_t = t(g.dan_territory, torch.long)
        self.dan_n = torch.bincount(self.dan_t, minlength=len(TERRITORIES)).clamp(min=1)
        self.dan = t(g.dan, torch.long)
        sugar = {
            t: SUCROSE_HZ.get(t, p.sugar_hz if t.startswith("PAM") else 0.0) for t in TERRITORIES
        }
        light = {"PPL101": SHOCK_HZ["PPL101"]}
        self.us_drive = torch.zeros(5, n, dtype=ft, device=device)  # by us + 2
        for row, hz in ((LIGHT + 2, light), (1, SHOCK_HZ), (3, sugar)):
            self.us_drive[row, self.dan] = t([hz.get(TERRITORIES[k], 0.0) for k in g.dan_territory])
        rest = torch.full((n,), p.mbon_rest_hz, dtype=ft, device=device)
        rest[: g.kcs] = p.kc_rest_hz
        rest[self.dan] = p.dan_rest_hz
        for x, hz in REST_HZ.items():
            rest[t(np.flatnonzero(g.types == x) if x.startswith("MBON") else
                   g.dan[g.dan_territory == TERRITORIES.index(x)], torch.long)] = hz  # fmt: skip
        self.bias = torch.zeros(n, dtype=ft, device=device)
        self.w = torch.ones(1, self.ek.numel(), dtype=ft, device=device)
        self.bias = rest - self.drive(rest[None], self.w)[0]
        self.da_rest = self.territory(rest[None])[0]
        self.dan_rest = rest[self.dan]
        self.dan_index3 = t(
            np.flatnonzero(g.dan_territory == TERRITORIES.index(ALPHA3)), torch.long
        )
        self.w = self.w.repeat(batch, 1)
        self.sens = self.sens.repeat(batch, 1)
        self.r = rest.repeat(batch, 1)
        self.xk = torch.zeros(batch, g.kcs, dtype=ft, device=device)
        self.xk2 = torch.zeros_like(self.xk)
        self.ks = torch.full((batch, g.kcs), p.kc_rest_hz, dtype=ft, device=device)
        self.y1 = torch.zeros(batch, g.dan.size, dtype=ft, device=device)  # per DAN
        self.y2 = torch.zeros_like(self.y1)
        nos = torch.tensor([x in NOS for x in TERRITORIES], device=device)
        self.nos = nos[self.et].to(ft)
        self.tag = torch.zeros_like(self.w)
        self.no = torch.zeros_like(self.w)
        # the rule's rates and time constants per individual, so a fit runs every trial in one batch
        self.q = {k: torch.full((batch, 1), float(getattr(p, k)), dtype=ft, device=device)
                  for k in RULE}  # fmt: skip
        self.z1 = torch.zeros_like(self.y1)
        self.z2 = torch.zeros_like(self.y1)
        self.relief = t([x in RELIEF for x in TERRITORIES])[self.dan_t]  # per DAN
        types = g.types[g.mbon]
        self.valence = (np.array([p.readout.get(x, 0.0) for x in types]) if p.readout
                        else g.valence)  # fmt: skip
        self.held = torch.zeros(batch, n, dtype=ft, device=device)  # a commanded drive, Hz
        self.avail = torch.ones(batch, g.kcs, dtype=ft, device=device)  # KC input availability

    def drive(self, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rec = (self.W @ r.T).T
        rec[:, self.a3] += (self.sens - 1.0) * (self.W3 @ r.T).T
        return rec + self.p.g_kc * _compiled(_kc)(w, self.ew, r, self.ek, self.em) + self.bias

    def territory(self, r: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(r.shape[0], len(TERRITORIES), dtype=r.dtype, device=r.device)
        return out.index_add_(1, self.dan_t, r[:, self.dan]) / self.dan_n

    def step(self, dt: float | torch.Tensor, cue: torch.Tensor, us: torch.Tensor,
             learn: bool = True) -> None:  # fmt: skip
        """`dt` a step or (B, 1) one per individual (0 holds it still); `cue` (B,) an index into
        the codes or -1; `us` (B,) the reinforcer's sign or 0."""
        p, k = self.p, self.g.kcs
        if not torch.is_tensor(dt):
            dt = torch.full((self.b, 1), dt, dtype=self.w.dtype, device=self.dev)
        on = (cue >= 0)[:, None]
        # a cue adds its code to every KC's tonic rate: a KC outside the code neither falls
        # silent nor, when the cue ends, starts again
        code = on * self.codes[cue.clamp(min=0)]
        self.r[:, :k] = p.kc_rest_hz + code * self.avail * p.kc_hz
        target = torch.relu(self.drive(self.r, self.w) + self.us_drive[us + 2] + self.held)
        self.r[:, k:] += (1.0 - torch.exp(-dt / p.tau_s)) * (target[:, k:] - self.r[:, k:])
        if not learn:
            return
        q = self.q
        floor = 1.0 - q["adapt_depth"]
        self.avail = torch.where(code > 0, floor + (self.avail - floor) * torch.exp(-dt * code / p.tau_adapt),
                                 1.0 - (1.0 - self.avail) * torch.exp(-dt / p.tau_recover))  # fmt: skip
        phasic3 = torch.relu(self.r[:, self.a3] - self.dan_rest[self.dan_index3])
        self.sens += dt * (q["sens_rate"] * phasic3 * (q["sens_max"] - self.sens)
                           - (self.sens - 1.0) / p.tau_sens)  # fmt: skip
        da = torch.relu(self.r[:, self.dan] - self.dan_rest)  # each DAN's own phasic rate
        da = da / (1.0 + (q["da_half_hz"] / da.clamp(min=1e-9)) ** q["hill"])  # receptor to cAMP

        def toward(x: torch.Tensor, aim: torch.Tensor, tau: str) -> None:
            x += (1.0 - torch.exp(-dt / q[tau])) * (aim - x)

        kcr = self.r[:, :k]
        onset = torch.relu(kcr - self.ks)  # a KC's rise over its recent rate: calcium influx
        self.ks += (1.0 - torch.exp(-dt / p.tau_on)) * (kcr - self.ks)
        evoked = torch.relu(kcr - p.kc_rest_hz)  # spontaneous spikes leave no trace (Bilz 2020)
        toward(self.xk, evoked, "tau_k")
        toward(self.xk2, evoked, "tau_k2")
        toward(self.y1, da, "tau_1")
        toward(self.y2, self.y1, "tau_1")  # two equal stages: their order is not identifiable
        toward(self.z1, da * self.relief, "tau_z")
        toward(self.z2, self.z1, "tau_z")
        self.w, self.tag, self.no = _compiled(_plastic)(
            self.w, self.tag, self.no, self.xk + q["k2"] * self.xk2, da,
            q["eta_pot"] * self.y2 * (1.0 - self.relief) + q["eta_z"] * self.z2, onset, self.ek,
            self.ed, self.nos,
            q["eta_dep"], q["eta_rest"], q["eta_no"], dt, 1.0 - torch.exp(-dt / p.tau_no),
            p.w_max, p.tau_tag)  # fmt: skip

    def run(self, timelines: list[list[Event]]) -> None:
        """Each individual on its own clock from its first event (or zero) to its last, in
        lockstep: between edges dt_fine for FINE_S, dt_mid to EDGE_S, dt_coarse to QUIET_S,
        then dt_coarse while a stimulus is on and dt_rest when none is (only nitric oxide still
        moves); a finished individual holds still."""
        index = {k: i for i, k in enumerate(self.keys)}
        plans = [self.plan(tl, index) for tl in timelines]
        n = max(len(d) for d, _, _ in plans)
        dt, cue, us = np.zeros((n, self.b)), np.full((n, self.b), -1), np.zeros((n, self.b), int)
        for b, (d, c, u) in enumerate(plans):
            dt[: len(d), b], cue[: len(d), b], us[: len(d), b] = d, c, u
        dt = torch.as_tensor(dt, dtype=self.w.dtype, device=self.dev)[:, :, None]
        cue, us = (torch.as_tensor(x, device=self.dev) for x in (cue, us))
        for i in range(n):
            self.step(dt[i], cue[i], us[i])

    def plan(self, events: list[Event], index: dict[str, int]) -> tuple[np.ndarray, ...]:
        """One individual's steps: (dt, cue, us) per step."""
        p = self.p
        live = [e for e in events if e.cue or e.us]
        t0 = min(0.0, *(e.start for e in events))
        t1 = max(e.end for e in events)
        edges = sorted({t0, t1, *(x for e in live for x in (e.start, e.end) if t0 <= x <= t1)})
        out = []
        for a, b in itertools.pairwise(edges):
            mid = (a + b) / 2
            on = [e for e in live if e.start <= mid < e.end]
            cue = next((index[e.cue] for e in reversed(on) if e.cue), -1)
            us = next((e.us for e in on if e.us), 0)
            last = p.dt_coarse if on else p.dt_rest
            for lo, hi, dt in ((0.0, FINE_S, p.dt_fine), (FINE_S, EDGE_S, p.dt_mid),
                               (EDGE_S, QUIET_S, p.dt_coarse), (QUIET_S, np.inf, last)):  # fmt: skip
                span = min(b - a, hi) - lo
                if span > 1e-9:
                    k = int(np.ceil(span / dt - 1e-9))
                    out.append((k, span / k, cue, us))
        k = np.array([x[0] for x in out], dtype=int)
        return tuple(np.repeat(np.array([x[i] for x in out]), k) for i in (1, 2, 3))

    def read(self, cue: str | None, cells: np.ndarray | None = None) -> np.ndarray:
        """Per individual, each of `cells`' (the MBONs') mean change over READ_S of `cue` (or of
        the commanded drive alone), writing nothing."""
        saved = self.r.clone()
        acc = torch.zeros_like(self.r)
        steps = round(READ_S / self.p.dt_fine)
        c = torch.full((self.b,), self.keys.index(cue) if cue else -1, device=self.dev)
        none = torch.zeros(self.b, dtype=torch.long, device=self.dev)
        for _ in range(steps):
            self.step(self.p.dt_fine, c, none, learn=False)
            acc += self.r
        change = (acc / steps - saved)[:, self.g.mbon if cells is None else cells].cpu().numpy()
        self.r = saved
        return change

    def approach(self, cue: str) -> np.ndarray:
        """Per individual, the cue's MBON changes, each by its valence."""
        return self.read(cue) @ self.valence

    def response(self, cue: str, types: Sequence[str]) -> np.ndarray:
        """Per individual, the mean change of `types`' MBONs to `cue` (an imaged response)."""
        return self.read(cue)[:, np.isin(self.g.types[self.g.mbon], types)].mean(1)


def handler_ratios() -> pd.Series:
    """Handler 2019 Fig 2E: the gamma4 MBON's response change after one pairing, by dopamine
    onset against odour onset (s), as after over before with Fig 6E's wild-type before."""
    from learn2fly.learning import learning  # noqa: PLC0415

    h = learning.handler()
    pre = h[(h.panel == "6E") & h.x.astype(str).str.endswith("pre")].value.mean()
    e = h[h.panel == "2E"].set_index("isi_s").value
    return 1.0 + e / pre


# Huang 2024 (voltage imaging, spikes/s): spontaneous rates (Fig 1; MBONs, Supplementary Table 2)
REST_HZ = {"PPL101": 20.1, "PPL103": 11.8, "PPL104": 9.8, "PPL105": 9.3, "PPL106": 14.8,
           "MBON11": 35.2, "MBON18": 9.0, "MBON14": 11.2}  # fmt: skip
# MBON odour responses before training (Fig 3f's CS+ and
# CS-, Fig 4d's OCT), PPL1 DAN responses to 1% OCT over 5 s (Fig 2c source data), and the fitted
# functional weights between them, Hz per Hz (Supplementary Table 3, three-module model)
HUANG_MBON_HZ = {"MBON11": 17.5, "MBON14": 20.3}
HUANG_DAN_HZ = {"PPL101": 4.5, "PPL103": 9.3, "PPL104": 7.2, "PPL105": 3.0, "PPL106": 4.0}
HUANG_WEIGHTS = {("MBON11", "PPL106"): -0.382, ("MBON11", "PPL105"): -0.0748,
                 ("MBON11", "PPL101"): -0.0383, ("MBON11", "MBON18"): -0.309,
                 ("MBON18", "PPL105"): 0.155}  # fmt: skip
GAINS = ("g_kc", "g_kd", "g_fb", "g_rec")
# g_rec stays below the loops' runaway; DAN outputs act on nothing fast, so the gains onto DANs
# close no loop and are free
GAIN_BOUNDS = {"g_kc": (1.0, 400.0), "g_kd": (0.1, 1000.0), "g_fb": (0.1, 1000.0),
               "g_rec": (0.1, 9.0)}  # fmt: skip
PROBE_HZ = 10.0  # a functional weight's probe: the source MBONs' added drive


def gains(g: Graph, p: Params, code: dict[str, np.ndarray]) -> Params:
    """The four gains by least squares on Huang's rates (log, a third of each) and weights
    (each to a third of its size, at least 0.02): MBON and DAN responses to OCT, and each
    weight as the target's change over the source's when the source alone is driven."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    sources = sorted({a for a, _ in HUANG_WEIGHTS})
    mbon_t, dan_t = g.types[g.mbon], g.dan_territory

    def cells(x: str) -> np.ndarray:
        return g.dan[dan_t == TERRITORIES.index(x)] if x in TERRITORIES else g.mbon[mbon_t == x]

    def residual(x: np.ndarray) -> np.ndarray:
        q = replace(p, **dict(zip(GAINS, np.exp(x).tolist(), strict=True)))
        net = Net(g, q, code, 1 + len(sources))
        for i, src in enumerate(sources):
            net.held[1 + i, cells(src)] = PROBE_HZ
        out = []
        odour = net.read("OCT", np.arange(g.types.size))[0]
        for want in (HUANG_MBON_HZ, HUANG_DAN_HZ):
            got = np.array([odour[cells(k)].mean() for k in want])
            out.append(np.log(np.maximum(got, 0.1) / np.array(list(want.values()))) / 0.3)
        drive = net.read(None, np.arange(g.types.size))
        w = np.array([drive[1 + sources.index(a), cells(b)].mean()
                      / drive[1 + sources.index(a), cells(a)].mean() for a, b in HUANG_WEIGHTS])  # fmt: skip
        data = np.array(list(HUANG_WEIGHTS.values()))
        out.append((w - data) / np.maximum(np.abs(data) / 3, 0.02))
        return np.concatenate(out)

    lo, hi = (np.log([GAIN_BOUNDS[k][i] for k in GAINS]) for i in (0, 1))
    x0 = np.clip(np.log([getattr(p, k) for k in GAINS]), lo + 1e-6, hi - 1e-6)
    fit = least_squares(residual, x0, bounds=(lo, hi), diff_step=0.02, max_nfev=80)
    print(
        f"gains: {dict(zip(GAINS, np.exp(fit.x).round(3).tolist(), strict=True))}, status "
        f"{fit.status}, residuals {fit.fun.round(2).tolist()}"
    )
    return replace(p, **dict(zip(GAINS, np.exp(fit.x).tolist(), strict=True)))


# Aso and Rubin 2016 Fig 1F (read from the figure): one training, a 10 s odour, three 1 s pulses
# of light on PPL1-gamma1pedc over 10 s from this onset against the odour's (s), the other odour
# 180 s on, tested at once; the index, approach of the trained odour
ASO = {-90: -0.01, -60: 0.15, -30: 0.15, -20: 0.12, -10: -0.01, 0: -0.40, 10: -0.45, 20: -0.16,
       30: -0.06, 60: 0.03}  # fmt: skip
ASO_PULSES = ((0.0, 1.0), (4.5, 5.5), (9.0, 10.0))


def per_member(net: Net, names: Sequence[str], xs: np.ndarray, each: int) -> None:
    """Row r of `xs` (logs of `names`) to individuals r * each to (r + 1) * each."""
    for i, name in enumerate(names):
        net.q[name] = torch.tensor(np.repeat(np.exp(xs[:, i]), each), dtype=net.w.dtype,
                                   device=net.dev)[:, None]  # fmt: skip


def handler(g: Graph, p: Params, code: dict[str, np.ndarray], names: Sequence[str],
            xs: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per row of `xs`, gamma4's response to A after one pairing over before (KC stimulation
    ex vivo: the compartment's local drive) against Handler's six ratios, logs in HANDLER_SD."""
    target = handler_ratios()
    trials = [[Event(0.0, HANDLER_CUE_S, "A"), Event(isi, isi + HANDLER_US_S, us=1),
               Event(0.0, max(HANDLER_CUE_S, isi + HANDLER_US_S) + 8.0)] for isi in target.index]  # fmt: skip
    net = Net(g, p, code, len(xs) * len(trials))
    per_member(net, names, xs, len(trials))
    net.run(trials * len(xs))
    ratio = local(net, "A", "PAM08").reshape(len(xs), -1)
    return np.log(ratio / target.to_numpy()) / HANDLER_SD


def aso(g: Graph, p: Params, code: dict[str, np.ndarray], names: Sequence[str],
        xs: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per row of `xs`, Aso and Rubin's indices against the model's scores, each curve over its
    own value at 10 s (the strongest)."""
    trials = [[Event(0.0, 10.0, x), *(Event(isi + a, isi + b, us=LIGHT) for a, b in ASO_PULSES),
               Event(180.0, 190.0, y), Event(-100.0, 250.0)]
              for isi in ASO for x, y in (("A", "B"), ("B", "A"))]  # fmt: skip
    net = Net(g, p, code, len(xs) * len(trials))
    per_member(net, names, xs, len(trials))
    net.run(trials * len(xs))
    d = (net.approach("A") - net.approach("B")).reshape(len(xs), len(ASO), 2)
    score = (d[..., 0] - d[..., 1]) / 2  # A trained less B trained, reciprocal
    pi, at = np.array(list(ASO.values())), list(ASO).index(10)
    out = score / np.maximum(np.abs(score[:, at : at + 1]), 1e-9) - pi / abs(pi[at])
    return np.delete(out, at, axis=1) / ASO_SD


def kcs_in(net: Net, cue: str, territory: str) -> torch.Tensor:
    """Plastic entries of `cue`'s driven KCs in `territory`."""
    return (net.codes[net.keys.index(cue)] > 0.5)[net.ek] & (net.et == TERRITORIES.index(territory))


def local(net: Net, cue: str, territory: str) -> np.ndarray:
    """Per individual, `cue`'s drive in `territory` against the naive drive: a compartment's
    dendritic response to the KCs it stimulates, each synapse by its count and KC's rate."""
    c = net.codes[net.keys.index(cue)][net.ek] * net.ew * (net.et == TERRITORIES.index(territory))
    return ((net.w * c).sum(1) / c.sum()).cpu().numpy()


# Odour alone, imaged MBON responses to A after (exposures, s each, period s) over before, at
# least: Hattori 2017, ten 1 s exposures 30 s apart leave the beta'2mp, beta2beta'2a, alpha'2,
# gamma1pedc and gamma3/gamma3beta'1 MBONs modestly suppressed (here 0.7) and beta1's facilitated
# (0.9); Berry 2018 Fig 2, the CS-'s 1 min leaves MBON-gamma2alpha'1's response unaffected.
# Hattori's alpha'3 familiarity also needs DAMB in the MBON, a postsynaptic rule not modelled
HATTORI = (10, 1.0, 30.0)
EXPOSURE = {("MBON03", "MBON04"): (*HATTORI, 0.7), ("MBON02",): (*HATTORI, 0.7),
            ("MBON13",): (*HATTORI, 0.7), ("MBON11",): (*HATTORI, 0.7),
            ("MBON09",): (*HATTORI, 0.7), ("MBON06",): (*HATTORI, 0.9),
            ("MBON12",): (1, 60.0, 120.0, 0.9)}  # fmt: skip
# Each dataset's residual scale (declared, not measured): Handler's ratios and the odour-alone
# responses in log units, Aso and Rubin's indices over their peak (SEMs about 0.04 of 0.45)
HANDLER_SD, EXPOSURE_SD, ASO_SD = 0.15, 0.2, 0.1


EXPOSED = ("A", "B", "C", "L")  # the floors hold for every odour (Hattori and Berry used several)


def exposure(g: Graph, p: Params, code: dict[str, np.ndarray], names: Sequence[str],
             xs: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per row of `xs`, each EXPOSURE response ratio's log below its floor, in EXPOSURE_SD,
    for each odour in EXPOSED alone."""
    protocols = list(dict.fromkeys(v[:3] for v in EXPOSURE.values()))
    trials = [[*(Event(k * every, k * every + s, o) for k in range(n)), Event(0.0, n * every)]
              for n, s, every in protocols for o in EXPOSED]  # fmt: skip
    naive = Net(g, p, code)
    net = Net(g, p, code, len(xs) * len(trials))
    per_member(net, names, xs, len(trials))
    net.run(trials * len(xs))
    got = []
    for t, v in EXPOSURE.items():
        k = protocols.index(v[:3])
        for j, o in enumerate(EXPOSED):
            r = net.response(o, t).reshape(len(xs), len(trials))[:, k * len(EXPOSED) + j]
            got.append(np.log(np.maximum(r / naive.response(o, t)[0], 1e-3) / v[3]))
    return np.minimum(np.stack(got, 1), 0.0) / EXPOSURE_SD


# Berry 2018: three pairings (Fig 6's protocol, below) leave gamma2alpha'1 almost silent to A:
# Fig 6I's 8 of 148, Fig 5C's 2 of 55; near zero, so a wide log scale
BERRY_PAIRED, BERRY_SD = 0.05, 0.5


def berry(g: Graph, p: Params, code: dict[str, np.ndarray], names: Sequence[str],
          xs: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per row of `xs`, gamma2alpha'1's local drive from A after Berry's three pairings against
    BERRY_PAIRED, log in BERRY_SD."""
    c = BERRY_CYCLE_S
    trial = [e for k in range(3) for e in (Event(k * c, k * c + 5.0, "A"),
             Event(k * c + 1.0, k * c + 1.0 + BERRY_DA_S, us=-1),
             Event(k * c + 45.0, k * c + 50.0, "B"))]  # fmt: skip
    net = Net(g, p, code, len(xs))
    per_member(net, names, xs, 1)
    net.run([[*trial, Event(0.0, 3 * c)]] * len(xs))
    got = local(net, "A", "PPL103").reshape(len(xs), 1)
    return np.log(np.maximum(got, 1e-3) / BERRY_PAIRED) / BERRY_SD


def rule(g: Graph, p: Params, code: dict[str, np.ndarray], names: Sequence[str],
         xs: np.ndarray) -> np.ndarray:  # fmt: skip
    """Every dataset's residuals side by side, each in its declared scale."""
    return np.hstack([m(g, p, code, names, xs) for m in (handler, aso, exposure, berry)])


# Aso 2014b Fig 2C (medians read from the figure): CsChrimson activation of each split-GAL4
# line's MBONs (Aso 2014a names as hemibrain types; weakly labelled ones left out; MBON08 is not
# in the hemibrain), the fraction preferring light; the empty line's median, light alone
ACTIVATION = {
    "MB298B": (("MBON05",), -0.24), "MB434B": (("MBON05", "MBON06"), -0.13),
    "MB433B": (("MBON06",), 0.03), "MB011B": (("MBON01", "MBON03", "MBON04"), -0.13),
    "MB210B": (("MBON01", "MBON03"), -0.06), "MB002B": (("MBON03",), 0.01),
    "MB399B": (("MBON02",), -0.10), "MB310C": (("MBON07",), 0.02), "MB057B": (("MBON10",), 0.08),
    "MB083C": (("MBON09",), 0.21), "MB110C": (("MBON09",), 0.28), "MB112C": (("MBON11",), 0.25),
    "MB082C": (("MBON14",), 0.02), "MB093C": (("MBON14",), 0.07), "MB018B": (("MBON13",), 0.11),
    "MB051B": (("MBON12",), 0.15), "MB090C": (("MBON12",), 0.16), "MB077B": (("MBON12",), 0.20),
    "MB549C": (("MBON18", "MBON16"), -0.01), "MB543B": (("MBON17", "MBON15"), 0.06),
    "MB542B": (("MBON19", "MBON15"), 0.09), "MB027B": (("MBON17", "MBON16"), 0.17),
    "MB050B": (("MBON18", "MBON15"), 0.20), "MB052B": (("MBON18", "MBON16", "MBON15"), 0.27),
    "MB242A": (("MBON22",), 0.01),
}  # fmt: skip
ACTIVATION_CONTROL, ACTIVATION_SEM = 0.06, 0.05
DRIVE_HZ = 20.0  # CsChrimson's drive on a line's MBONs (assumption; the solve is linear in it)


def readout(g: Graph, p: Params, code: dict[str, np.ndarray]) -> dict[str, float]:
    """Per MBON type, its approach weight: the transmitter's sign (Aso 2014b) times a magnitude
    solved, nonnegative and pulled to 1 at one unit per SEM, so that driving each line's MBONs
    in this network, every downstream MBON answering, reproduces Aso 2014b's screen."""
    from scipy.optimize import lsq_linear  # noqa: PLC0415

    types = sorted(set(g.types[g.mbon]))
    cell = pd.Index(types).get_indexer(g.types[g.mbon])
    net = Net(g, replace(p, readout=None), code, len(ACTIVATION))
    for i, (line, _) in enumerate(ACTIVATION.values()):
        net.held[i, g.mbon[np.isin(g.types[g.mbon], line)]] = DRIVE_HZ
    rest = net.r.clone()
    none = torch.zeros(net.b, dtype=torch.long, device=net.dev)
    for _ in range(round(READ_S / p.dt_fine)):
        net.step(p.dt_fine, none - 1, none, learn=False)
    change = (net.r - rest)[:, g.mbon].cpu().numpy()
    resp = np.zeros((len(ACTIVATION), len(types)))
    np.add.at(resp, (slice(None), cell), change)
    sign = np.array([g.valence[cell == k][0] for k in range(len(types))])
    pi = np.array([v for _, v in ACTIVATION.values()]) - ACTIVATION_CONTROL
    prior = resp @ sign
    c = (prior @ pi) / (pi @ pi)  # the network's Hz per unit index under the prior
    a = np.vstack([resp * sign / (c * ACTIVATION_SEM), np.eye(len(types))])
    b = np.concatenate([pi / ACTIVATION_SEM, np.ones(len(types))])
    u = lsq_linear(a, b, bounds=(0.0, np.inf)).x
    fit = (resp * sign) @ u / c
    print(
        f"readout: Hz per index {c:.1f}; Aso's screen against the prior's and the solve's: "
        f"r {np.corrcoef(prior, pi)[0, 1]:.2f} -> {np.corrcoef(fit, pi)[0, 1]:.2f}"
    )
    return {t: float(sign[k] * u[k] / c) for k, t in enumerate(types)}


def digest(code: dict[str, np.ndarray]) -> str:
    """This module's code without comments or docstrings, and the odour codes: a calibration is
    stale once either changes."""
    import ast  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    import inspect  # noqa: PLC0415
    import sys  # noqa: PLC0415

    tree = ast.parse(inspect.getsource(sys.modules[__name__]))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            if isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    h = hashlib.sha1(ast.unparse(tree).encode())
    for k in sorted(code):
        h.update(k.encode() + np.ascontiguousarray(code[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:12]


# PAM odour responses have no spike data; their sugar responses are far larger than any other
# (Zolin 2021). Bound: no odour drives a PAM type above sugar's drive times PPL1's largest
# measured odour-to-shock ratio (Huang 2024: 13.5 Hz to 3% benzaldehyde in gamma2alpha'1, 29.4
# Hz to shock)
ODOUR_TO_REINFORCER = 13.5 / 29.4


def pam_odour_gain(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    """g_kdp scaled so that the most PAM-driving odour in `code` reaches the bound (the
    response is near linear in the gain; three rescales)."""
    pam = [k for k, t in enumerate(TERRITORIES) if t.startswith("PAM")]
    keys = [k for k in code if "+" not in k]
    for _ in range(3):
        net = Net(g, p, code, len(keys))
        cue = torch.tensor([net.keys.index(k) for k in keys], device=net.dev)
        none = torch.zeros(net.b, dtype=torch.long, device=net.dev)
        acc = torch.zeros(net.b, len(TERRITORIES), dtype=net.w.dtype, device=net.dev)
        for _ in range(round(READ_S / p.dt_fine)):
            net.step(p.dt_fine, cue, none, learn=False)
            acc += torch.relu(net.territory(net.r) - net.da_rest)
        top = float((acc / round(READ_S / p.dt_fine))[:, pam].max())
        p = replace(p, g_kdp=p.g_kdp * p.sugar_hz * ODOUR_TO_REINFORCER / max(top, 1e-6))
    print(f"pam_odour_gain: g_kdp {p.g_kdp:.3g} (the top PAM odour response was {top:.1f} Hz)")
    return p.g_kdp


def network(g: Graph, code: dict[str, np.ndarray], p: Params | None = None) -> Params:
    """`p` with the network's own calibration, which no plasticity touches: the gains to
    Huang 2024's spike rates and the readout to Aso 2014b's screen, cached by inputs."""
    import json  # noqa: PLC0415

    p = p or Params()
    key = repr(("network", sorted((k, float(f"{v:.6g}")) for k, v in vars(p).items()
                                  if k not in (*GAINS, "g_kdp", "readout", *RULE)
                                  and not isinstance(v, dict)),
                digest(code), Path(GRAPH).stat().st_mtime))  # fmt: skip
    path = Path(CALIBRATION)
    cache = json.loads(path.read_text()) if path.exists() else {}
    if key not in cache:
        q = gains(g, p, code)
        q = replace(q, g_kdp=pam_odour_gain(g, q, code))
        cache[key] = {**{k: getattr(q, k) for k in (*GAINS, "g_kdp")},
                      "readout": readout(g, q, code)}  # fmt: skip
        path.write_text(json.dumps(cache))
    return replace(p, **cache[key])


def calibrate(g: Graph, code: dict[str, np.ndarray], p: Params | None = None) -> Params:
    """The network's calibration (`network`); the rule's values are `Params`', chosen by the
    battery's margins within physiological ranges (`learning/search.py`) and reported against
    the physiology by `physiology`."""
    return network(g, code, p)


def physiology(g: Graph, code: dict[str, np.ndarray], p: Params) -> dict[str, list[float]]:
    """The rule against the data that bound it: residuals in each dataset's declared scale
    (Handler, Aso and Rubin, odour alone for every odour, Berry's pairings), Berry's
    restoration (target RESTORED) and the nitric-oxide memory's way back at 2.5 h (0.5)."""
    x = np.log([[p.tau_k]])
    out = {m.__name__: m(g, p, code, ["tau_k"], x)[0].round(2).tolist()
           for m in (handler, aso, exposure, berry)}  # fmt: skip
    out["restored"] = [round(float(restored(g, p, code, [p.eta_rest])[0]), 3)]
    out["no_half"] = [round(float(no_half(g, p, code, [p.eta_no])[0]), 3)]
    return out


NO_HALF_LIFE_S = 2.5 * 3600.0  # Aso 2019: dopamine memory's half-life with NO, 2 to 3 h


def no_half(g: Graph, p: Params, code: dict[str, np.ndarray], etas: Sequence[float]) -> np.ndarray:
    """Per eta_no, gamma1pedc's (PPL101's) A strengths 2.5 h after one shock pairing of A
    (1 min, 12 pulses), as a share of the way back to 1 from the same pairing's depression
    without NO (the first individual, eta 0)."""
    etas = [0.0, *etas]
    net = Net(g, p, code, len(etas))
    net.q["eta_no"] = torch.tensor(etas, dtype=net.w.dtype, device=net.dev)[:, None]
    on = kcs_in(net, "A", "PPL101")
    pulses = [Event(5.0 * k, 5.0 * k + 1.25, us=-1) for k in range(12)]
    net.run([[Event(0.0, 60.0, "A"), *pulses, Event(0.0, 61.0 + NO_HALF_LIFE_S)]] * len(etas))
    low = float(net.w[0, on].mean())
    return ((net.w[1:, on].mean(1) - low) / (1.0 - low)).cpu().numpy()


# Berry 2018 Fig 6: MCH (A) and OCT (B) 5 s each, 45 s apart; dopamine (a 3 s train) with A at
# 1 s on three trials, then 22 s before A on three. Fig 6I: the unpaired bursts bring A's
# gamma2alpha'1 response back from 8 to 112 of 148 against 18 to 55 of 232 without them.
BERRY_CYCLE_S, BERRY_DA_S = 90.0, 3.0
RESTORED = 1.0 - (1.0 - (112 - 8) / (148 - 8)) / (1.0 - (55 - 18) / (232 - 18))


def restored(g: Graph, p: Params, code: dict[str, np.ndarray], etas: Sequence[float]) -> np.ndarray:
    """Per eta_rest, the share of gamma2alpha'1's lost drive from A (Berry imaged the MBON's
    dendrites) the three unpaired bursts restore, against the same individual without them."""
    c, d = BERRY_CYCLE_S, BERRY_DA_S

    def trial(t: float, da: float | None) -> list[Event]:
        out = [Event(t, t + 5.0, "A"), Event(t + 45.0, t + 50.0, "B")]
        return out if da is None else [*out, Event(t + da, t + da + d, us=-1)]

    learn = [e for k in range(3) for e in trial(k * c, 1.0)]
    end = Event(0.0, 6 * c)
    burst = [*learn, *(e for k in range(3) for e in trial((3 + k) * c, -22.0)), end]
    decay = [*learn, *(e for k in range(3) for e in trial((3 + k) * c, None)), end]
    net = Net(g, p, code, 2 * len(etas))
    net.q["eta_rest"] = torch.tensor([*etas, *etas], dtype=net.w.dtype, device=net.dev)[:, None]
    net.run([burst] * len(etas) + [decay] * len(etas))
    r = local(net, "A", "PPL103")
    back, base = r[: len(etas)], r[len(etas) :]
    return (back - base) / (1.0 - base)
