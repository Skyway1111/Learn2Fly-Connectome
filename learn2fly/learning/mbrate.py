"""The whole mushroom body as a rate model on the connectome: the battery's fast learner.

Every synapse among the KCs, MBONs, MB DANs (PAM01-15, PPL101-106), APL, DPM and the MBON-to-DAN
interneurons, each input divided by its cell's anatomical input (the size rule). A KC-to-MBON synapse
takes the DAN type whose territory holds it (the nearest DAN-to-KC synapse of its neuropil within
`build_mb_synapses.COMPARTMENT_UM`); one plastic strength per (KC, MBON, territory), reading
the territory's pooled dopamine (a volume signal: the mean phasic rate of its DANs). An odour's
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
GAMMA5 = 0  # PAM01's territory index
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
    "a3_rate",
    "fam_rate",
)  # per individual in a batch
TERRITORIES = (*(f"PAM{k:02d}" for k in range(1, 16)), *(f"PPL10{k}" for k in range(1, 7)))
# A reinforcer's drive per DAN type, Hz above rest. PPL1: Huang et al. 2024's voltage-imaged
# spike rates during shock and sucrose (gamma1 unrecorded: its group's, Vrontou 2021).
SHOCK_HZ = {"PPL101": 27.8, "PPL102": 28.6, "PPL103": 29.4, "PPL104": 0.8, "PPL105": 0.3,
            "PPL106": 11.4}  # fmt: skip
SUCROSE_HZ = {"PPL101": -3.8, "PPL102": -6.25, "PPL103": -8.7, "PPL104": 2.4, "PPL105": -3.0,
              "PPL106": -6.6}  # fmt: skip
# PAM: no spike rates exist. Sugar's drive is Params.sugar_hz (an unmeasured scale) times each
# type's share of gamma5's response, from Siju 2020 Fig 4B's taste coefficients (gamma5 .064,
# beta2 .040, beta'2 .027, gamma4 .019 (Zolin 2021: 1.0 of gamma5's 2.3), alpha1 .011, beta1
# .011, beta'1 about 0); gamma4<gamma1gamma2's upper-commissure cells answer locomotion, not
# reward (Zolin); gamma3's are silenced by sugar (Yamagata 2016: None here); beta1ped and
# gamma5beta'2a are unrecorded, given beta1's and the mean of gamma5's and beta'2's
SUGAR_SHARE = {"PAM01": 1.0, "PAM02": 0.42, "PAM03": 0.42, "PAM04": 0.63, "PAM05": 0.42,
               "PAM06": 0.42, "PAM07": 0.0, "PAM08": 0.30, "PAM09": 0.17, "PAM10": 0.17,
               "PAM11": 0.17, "PAM12": None, "PAM13": 0.0, "PAM14": 0.0, "PAM15": 0.71}  # fmt: skip
# Shock on PAM (signs: Cohn 2015, gamma3 excited, gamma4 and gamma5 inhibited; Jacob 2020,
# beta'2mp excited, beta'1 not): unmeasured magnitudes. Gamma4 and gamma5 are silenced
# (PAM_SHOCK_INHIBITED, Params.tau_inh). Beta'2mp and gamma3 excite at a tenth of
# PPL1-gamma2alpha'1's rate, under the write threshold with any odour: shock training leaves M4's
# CS+ response above its CS- response (Owald 2015; Felsenberg 2018 Fig 6B), and blocking
# MBON-gamma3beta'1 leaves 2 h aversive memory intact (Aso 2014b Fig 6B: of 23 lines only MVP2's
# impairs)
PAM_SHOCK_HZ = {"PAM12": 2.94, "PAM05": 2.94, "PAM06": 2.94}
PAM_SHOCK_INHIBITED = ("PAM01", "PAM07", "PAM08")


@dataclass
class Params:
    # gains on KC-to-MBON, KC-to-DAN and other-to-DAN inputs and every other input, from `gains`
    # (Huang 2024's spike rates; the loops run away near g_rec 9.6); other inputs reach PAM DANs
    # with PPL1's gain (no PAM spike data say otherwise)
    g_kc: float = 40.0
    g_kd: float = 4.0
    g_fb: float = 4.0
    g_kdp: float = 4.0  # KC-to-PAM: from `network`, the PPL1 odour-to-reinforcer bound
    g_rec: float = 2.25
    # M4/M6 (MBON-beta'2mp, gamma5beta'2a) onto the gamma5 DANs: Felsenberg 2018 Fig 2 shows
    # their activation excites gamma5 (not gamma4); its strength in Hz is unmeasured, so the
    # battery chooses it (`search`)
    g_m46: float = 360.0
    # MBON-gamma1pedc>a/b's GABAergic feedforward inhibition of M4/M6 (Perisse 2016; Owald 2015:
    # M4/M6's CS+ responses rise after aversive training as it lifts) shunts the KC-driven
    # excitation (Felsenberg 2018 Figs 3, 6: after shock training M6's dendrites answer the CS+
    # and CS- alike, its axon the CS+ more; the CS- leaves M4's and M6's responses unchanged, which
    # a subtractive inhibition of their size does not): the KC input divided by 1 plus this times
    # MVP2's rate above rest (per Hz, the same for M4 and M6); strength unmeasured
    g_shunt: float = 0.035  # M6 CS+ over naive 1.6 an hour after training (Felsenberg 2018 Fig 6C)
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
    # 1 - adapt_depth with tau_adapt (Murmu 2011) and recovers over minutes: a minute after a
    # 1 min odour MBON-gamma2alpha'1's response is unchanged (Berry 2018 Fig 2) and a single
    # exposure changes no preference (Barth 2014 Fig 1B; Jacob 2021 Fig 2A), while two CS+
    # re-exposures 1 min apart extinguish nothing and 15 min apart do (Felsenberg 2018 Fig 1);
    # the depth is unmeasured, chosen by the battery
    adapt_depth: float = 0.5
    tau_adapt: float = 20.0
    tau_recover: float = 180.0
    # alpha3 sensitization (Jacob 2021 Fig 4: PPL1-alpha3's odour response grows 5.4-fold from
    # a first 2 min exposure to a second 15 min later, not within the first, not at 10^-6 odour;
    # gamma2alpha'1's does not): each alpha3 DAN's odour drive (its KC input) charges an induction
    # trace (back over tau_sens: the memory it writes lasts 2 h, not 4), and the gain on its KC
    # input follows 1 plus that trace over tau_express (unmeasured, between 2 and 15 min);
    # sens_rate from `network` to the 5.4-fold
    sens_max: float = 10.0
    sens_rate: float = 0.001
    tau_sens: float = 5400.0
    tau_express: float = 300.0
    # alpha3's synapses learn only once primed (a proposed metaplasticity, not a measured one):
    # one pairing with PPL1-alpha3 writes barely any memory where repeated pairings do (Aso and
    # Rubin 2016 Fig 2B; Jacob 2021 Fig 3E, F), and a second exposure writes the pre-exposed
    # odour while a novel odour under the same sensitized DAN escapes (Jacob 2021 Fig 1B, C).
    # A KC's priming charges with its odour response (a minute at full rate primes it: spaced
    # 1 min exposures suffice, Felsenberg 2018 Fig S1A), lasts tau_sens and is expressed through
    # two stages of tau_express (none within one 4 min exposure, Jacob 2021 Fig 2A); unpaired
    # dopamine does not restore alpha3 (Aso and Rubin 2016 Fig 3D)
    prime_s: float = 60.0
    # alpha3's depression rate over every other compartment's, once primed: from `network`, so
    # that the second exposure leaves MBON-alpha3's response to the odour at Jacob 2021 Fig 5A's
    # 0.30 of a novel odour's (MCH 12 of 50, OCT 8 of 22)
    a3_rate: float = 1.0
    # gamma2alpha'1's familiarity write: the odour's own dopamine there, below the burst
    # threshold, depresses the synapses of primed KCs at this rate per Hz (Jacob 2021: two 2 min
    # exposures leave MBON-gamma2alpha'1's response to the odour at 0.32 of a novel odour's, Fig
    # 5C, though PPL1-gamma2alpha'1's response grows on no exposure, Fig 4C; a first exposure
    # writes nothing, Berry 2018 Fig 2); from `network` to Fig 5C; dilute odours exempt
    fam_rate: float = 0.0
    # a write needs a burst: dopamine transduced by a steep Hill curve, half between the largest
    # odour-evoked PPL1 response (9.3 Hz) and the reinforcers' (sugar's 20, shock's 28; Huang 2024),
    # so odour alone leaves gamma2alpha'1 and beta'2 unwritten (Berry 2018; Hattori 2017)
    da_half_hz: float = 16.6
    hill: float = 13.3
    # nitric oxide: rises over minutes (Aso 2019: significant at 10 min, not 5), lasts hours
    # (over half at 6 h), and restores the tagged synapses toward their naive strength, not past
    # it (two hours after sugar training M4/M6 still carry the memory, Aso 2014b Fig 7B); eta_no
    # from `no_half`: dopamine memory's half-life 2.5 h with NO
    tau_no: float = 300.0
    tau_tag: float = 6 * 3600.0
    eta_no: float = 2.5e-8
    # dopamine without KC activity restores depressed synapses toward their naive strength, so
    # new learning erases old (Berry 2018); from `calibrate`: Fig 6I's three unpaired bursts
    eta_rest: float = 0.00336
    # active forgetting (Berry 2012, 2018): PPL1-gamma2alpha'1's ongoing activity restores the
    # compartment's depressed synapses of idle KCs, so MBON-gamma2alpha'1's CS+ response, fully
    # depressed after training, is back to non-significance by an hour (Berry 2018 Fig S2D, E;
    # the trace's time constant)
    forget_s: float = 1800.0
    # shock's silencing of PAM-gamma4 and gamma5 (Cohn 2015) decays over this long after each
    # pulse, bridging Tully's 3.75 s gaps: M6's potentiation survives training (Felsenberg 2018
    # Fig 6), so its drive on PAM-gamma5 must not write between shocks
    tau_inh: float = 5.0
    # PAM DANs' write rate over PPL1's: PAM-driven memory needs more pairings (Aso and Rubin 2016
    # Fig 2B), and Felsenberg 2018 Fig 1's extinction accumulates over trials (two spaced or five
    # massed, not two massed), so a re-exposure's write ends with the KCs' adaptation, not at the
    # loop's equilibrium; the value is the battery's
    pam_rate: float = 0.01
    # relief: in RELIEF territories a slow dopamine cascade, rising over a minute and gone by six,
    # potentiates the KCs that start firing within it (Konig 2018 Fig 1B; Aso and Rubin 2016 Fig
    # 1F: 20 to 60 s); tau_z and eta_z from `calibrate`
    tau_z: float = 168.0
    eta_z: float = 0.0395
    # the cascade saturates within one burst (a 1.25 s shock pulse's share: 28 Hz over tau_z), so
    # twelve shocks trigger the relief three light pulses do (Aso and Rubin 2016 Fig 1F), not
    # five times it: after Tully training the CS- leaves MVP2's, M4's and M6's responses where
    # they were (Felsenberg 2018 Figs 3, 6)
    z_cap: float = 0.21
    eta_dep: float = 0.0428
    eta_pot: float = 0.0355
    w_max: float = 8.0  # model.W_MAX
    sugar_hz: float = 40.0  # sugar's drive onto PAM-gamma5, the scale of SUGAR_SHARE (unmeasured)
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
    # (the labelling's record; the rule reads the territory's pooled dopamine)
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
             et: torch.Tensor, nos: torch.Tensor, slow: torch.Tensor, ready: torch.Tensor,
             a3_rate: torch.Tensor, forget: torch.Tensor, pamf: torch.Tensor, fam: torch.Tensor,
             fam_rate: torch.Tensor, eta_dep: torch.Tensor,
             eta_rest: torch.Tensor, eta_no: torch.Tensor, dt: torch.Tensor, a_no: torch.Tensor,
             w_max: float, tau_tag: float,
             x_on: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """The rule on every plastic synapse, one fused pass: depression by dopamine on the KC
    trace `x`, restoration by dopamine on the synapses of KCs not active (Berry 2018: paired,
    dopamine depresses; unpaired, it restores; any trace above `x_on` counts as paired) and by
    the source's ongoing activity at `forget` (active forgetting), potentiation by the late
    traces on a KC's onset, and nitric oxide (Aso 2019): the same pairing tags NOS+
    territories' synapses, and a slow restoration toward the naive strength follows the tag
    over minutes to hours. In alpha3 (`slow`) both writes run at a3_rate times each KC's
    priming (`ready`), and nothing restores.
    `da`, `late`, `forget`, `pamf` (the territory's write rate over PPL1's) and `fam` (the
    territory's raw phasic dopamine where the familiarity write runs, else 0) are per territory,
    `et` each entry's; `dt` (B, 1) each individual's step, `a_no` nitric oxide's relaxation
    over it."""
    d = da[:, et]
    coincidence = x[:, ek] * d
    idle = torch.relu(1.0 - x[:, ek] / x_on)
    rate = torch.where(slow, a3_rate * ready[:, ek], 1.0) * pamf[et]
    back = (eta_rest * d + forget[et]) * idle * ~slow * torch.relu(1.0 - w)
    familiar = fam_rate * ready[:, ek] * x[:, ek] * fam[:, et]  # the odour's own dopamine
    dep = (eta_dep * rate * coincidence + familiar) * w - back
    tag = tag + dt * (coincidence * nos - tag / tau_tag)
    no = no + a_no * (tag - no)
    pot = rate * late[:, et] * onset[:, ek] * (w_max - w) + eta_no * no * torch.relu(1.0 - w)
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
                 device: str | None = None, dtype: torch.dtype = DTYPE,
                 dilute: Sequence[str] = ()) -> None:  # fmt: skip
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
        other = np.where(m46, p.g_m46, p.g_fb)
        ff = np.isin(g.types[g.pre], ("MBON11",)) & np.isin(g.types[g.post], M46)
        gain = np.where(to_dan, np.where(g.pre < g.kcs, kd, other), p.g_rec)
        shunt = ff
        gain = np.where(shunt, 0.0, gain)
        m6 = np.flatnonzero(np.isin(g.types, M46))  # S: each M4/M6 cell's MVP2 input
        self.m6 = t(m6, torch.long)
        rows = pd.Index(m6).get_indexer(g.post[shunt])
        share = np.abs(g.w[shunt]) / np.bincount(rows, np.abs(g.w[shunt]), m6.size)[rows]
        self.S = torch.sparse_coo_tensor(np.stack([rows, g.pre[shunt]]), share, (m6.size, n),
                                         dtype=ft, device=device).to_sparse_csr()  # fmt: skip
        self.W = torch.sparse_coo_tensor(np.stack([g.post[live], g.pre[live]]),
                                         (g.w * gain)[live], (n, n), dtype=ft,
                                         device=device).to_sparse_csr()  # fmt: skip
        self.a3 = t(g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)], torch.long)
        k3 = (g.pre < g.kcs) & np.isin(g.post, g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)])
        row = pd.Index(g.dan[g.dan_territory == TERRITORIES.index(ALPHA3)]).get_indexer(g.post[k3])
        # W3: each alpha3 DAN's KC input
        self.W3 = torch.sparse_coo_tensor(np.stack([row, g.pre[k3]]), (g.w * gain)[k3],
                                          (self.a3.numel(), g.kcs), dtype=ft,
                                          device=device).to_sparse_csr()  # fmt: skip
        self.sens = torch.ones(1, self.a3.numel(), dtype=ft, device=device)  # for the rest
        self.induced = torch.zeros(batch, self.a3.numel(), dtype=ft, device=device)
        self.mute = torch.ones(1, n, dtype=ft, device=device)  # 0 where output is blocked (shibire)
        self.ek, self.em, self.et = (t(x, torch.long) for x in (g.e_kc, g.e_mbon, g.e_terr))
        self.ew = t(g.e_w)
        self.keys = list(code)
        self.codes = t(np.stack([sparse(v, p.kc_fraction) for v in code.values()]))
        # dilute odours (`dilute`; Felsenberg 2018's 10^-4 to 10^-6 against Jacob 2021's 10^-3)
        # keep their code (learning is alike at both, Felsenberg Fig S1B) but do not sensitize
        # PPL1-alpha3 (Jacob Fig 4E: none at 10^-6; naive flies avoid 10^-3, not 10^-6, Fig 2H:
        # the inducing input is the concentration's aversiveness, beyond the DAN's KC drive)
        self.strong = t([k not in dilute for k in code], torch.bool)
        self.dan_t = t(g.dan_territory, torch.long)
        self.dan_n = torch.bincount(self.dan_t, minlength=len(TERRITORIES)).clamp(min=1)
        self.dan = t(g.dan, torch.long)
        rest_of = {t: REST_HZ.get(t, p.dan_rest_hz) for t in TERRITORIES}
        sugar = {**SUCROSE_HZ, **{t: -rest_of[t] if x is None else p.sugar_hz * x
                                  for t, x in SUGAR_SHARE.items()}}  # fmt: skip
        shock = {**SHOCK_HZ, **PAM_SHOCK_HZ}
        light = {"PPL101": SHOCK_HZ["PPL101"]}
        self.us_drive = torch.zeros(5, n, dtype=ft, device=device)  # by us + 2
        for row, hz in ((LIGHT + 2, light), (1, shock), (3, sugar)):
            self.us_drive[row, self.dan] = t([hz.get(TERRITORIES[k], 0.0) for k in g.dan_territory])
        self.s_rest = torch.zeros(m6.size, dtype=ft, device=device)
        rest = torch.full((n,), p.mbon_rest_hz, dtype=ft, device=device)
        rest[: g.kcs] = p.kc_rest_hz
        rest[self.dan] = p.dan_rest_hz
        for x, hz in REST_HZ.items():
            rest[t(np.flatnonzero(g.types == x) if x.startswith("MBON") else
                   g.dan[g.dan_territory == TERRITORIES.index(x)], torch.long)] = hz  # fmt: skip
        self.bias = torch.zeros(n, dtype=ft, device=device)
        self.s_rest = (self.S @ rest[:, None])[:, 0]
        self.w = torch.ones(1, self.ek.numel(), dtype=ft, device=device)
        self.bias = rest - self.drive(rest[None], self.w)[0]
        self.da_rest = self.territory(rest[None])[0]
        self.dan_rest = rest[self.dan]
        self.dan_index3 = t(
            np.flatnonzero(g.dan_territory == TERRITORIES.index(ALPHA3)), torch.long
        )
        self.w = self.w.repeat(batch, 1)
        self.sens = self.sens.repeat(batch, 1)
        self.mute = self.mute.repeat(batch, 1)
        self.r = rest.repeat(batch, 1)
        self.xk = torch.zeros(batch, g.kcs, dtype=ft, device=device)
        self.xk2 = torch.zeros_like(self.xk)
        self.ks = torch.full((batch, g.kcs), p.kc_rest_hz, dtype=ft, device=device)
        # dopamine is a volume signal: its traces per territory, each entry reading its
        # territory's pooled release (the mean phasic rate of its DANs)
        self.y1 = torch.zeros(batch, len(TERRITORIES), dtype=ft, device=device)
        self.y2 = torch.zeros_like(self.y1)
        nos = torch.tensor([x in NOS for x in TERRITORIES], device=device)
        self.nos = nos[self.et].to(ft)
        self.slow = self.et == TERRITORIES.index(ALPHA3)
        self.tag = torch.zeros_like(self.w)
        self.no = torch.zeros_like(self.w)
        # the rule's rates and time constants per individual, so a fit runs every trial in one batch
        self.q = {k: torch.full((batch, 1), float(getattr(p, k)), dtype=ft, device=device)
                  for k in RULE}  # fmt: skip
        self.z1 = torch.zeros_like(self.y1)
        self.z2 = torch.zeros_like(self.y1)
        self.relief = t([x in RELIEF for x in TERRITORIES])
        self.forget = t([1.0 / p.forget_s if x == "PPL103" else 0.0 for x in TERRITORIES])
        self.pamf = t([p.pam_rate if x.startswith("PAM") else 1.0 for x in TERRITORIES])
        self.famt = t([x == "PPL103" for x in TERRITORIES])
        # shock silences these PAM DANs (Cohn 2015): per cell, the silencing's share, decaying
        self.hushed = t(g.dan[np.isin([TERRITORIES[k] for k in g.dan_territory],
                                      PAM_SHOCK_INHIBITED)], torch.long)  # fmt: skip
        self.hush = torch.zeros(batch, self.hushed.numel(), dtype=ft, device=device)
        types = g.types[g.mbon]
        self.valence = (np.array([p.readout.get(x, 0.0) for x in types]) if p.readout
                        else g.valence)  # fmt: skip
        self.held = torch.zeros(batch, n, dtype=ft, device=device)  # a commanded drive, Hz
        self.avail = torch.ones(batch, g.kcs, dtype=ft, device=device)  # KC input availability
        self.primed = torch.zeros(batch, g.kcs, dtype=ft, device=device)  # alpha3 priming, charged
        self.ready1 = torch.zeros_like(self.primed)  # and expressed, over two stages
        self.ready = torch.zeros_like(self.primed)

    def drive(self, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = r * self.mute  # a blocked cell still fires but releases nothing
        rec = (self.W @ out.T).T
        rec[:, self.a3] += (self.sens - 1.0) * (self.W3 @ out[:, : self.g.kcs].T).T
        kc = self.p.g_kc * _compiled(_kc)(w, self.ew, r, self.ek, self.em)
        gate = 1.0 / (1.0 + self.p.g_shunt * torch.relu((self.S @ out.T).T - self.s_rest))
        kc[:, self.m6] *= gate
        return rec + kc + self.bias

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
        self.hush = torch.maximum(self.hush * torch.exp(-dt / p.tau_inh),
                                  (us == -1)[:, None].to(self.hush.dtype))  # fmt: skip
        target = torch.relu(self.drive(self.r, self.w) + self.us_drive[us + 2] + self.held)
        target[:, self.hushed] *= 1.0 - self.hush
        self.r[:, k:] += (1.0 - torch.exp(-dt / p.tau_s)) * (target[:, k:] - self.r[:, k:])
        if not learn:
            return
        q = self.q
        floor = 1.0 - q["adapt_depth"]
        self.avail = torch.where(code > 0, floor + (self.avail - floor) * torch.exp(-dt * code / p.tau_adapt),
                                 1.0 - (1.0 - self.avail) * torch.exp(-dt / p.tau_recover))  # fmt: skip
        kcr = self.r[:, :k]
        evoked = torch.relu(kcr - p.kc_rest_hz)  # spontaneous spikes leave no trace (Bilz 2020)
        odour3 = (self.W3 @ evoked.T).T  # each alpha3 DAN's KC-evoked drive
        strong = (on & self.strong[cue.clamp(min=0)][:, None]).to(odour3.dtype)
        self.induced += dt * (q["sens_rate"] * odour3 * strong - self.induced / p.tau_sens)
        self.primed += dt * (evoked / (p.kc_hz * p.prime_s) - self.primed / p.tau_sens)
        a = 1.0 - torch.exp(-dt / p.tau_express)
        self.ready1 += a * (self.primed.clamp(max=1.0) - self.ready1)
        self.ready += a * (self.ready1 - self.ready)
        aim = (1.0 + self.induced).clamp(max=q["sens_max"])
        self.sens += (1.0 - torch.exp(-dt / p.tau_express)) * (aim - self.sens)
        da = torch.relu(self.r[:, self.dan] - self.dan_rest)  # each DAN's own phasic rate
        da = torch.zeros_like(self.y1).index_add_(1, self.dan_t, da) / self.dan_n  # pooled
        fam = da * self.famt * strong  # raw, for the familiarity write
        da = da / (1.0 + (q["da_half_hz"] / da.clamp(min=1e-9)) ** q["hill"])  # receptor to cAMP

        def toward(x: torch.Tensor, aim: torch.Tensor, tau: str) -> None:
            x += (1.0 - torch.exp(-dt / q[tau])) * (aim - x)

        onset = torch.relu(kcr - self.ks)  # a KC's rise over its recent rate: calcium influx
        self.ks += (1.0 - torch.exp(-dt / p.tau_on)) * (kcr - self.ks)
        toward(self.xk, evoked, "tau_k")
        toward(self.xk2, evoked, "tau_k2")
        toward(self.y1, da, "tau_1")
        toward(self.y2, self.y1, "tau_1")  # two equal stages: their order is not identifiable
        toward(self.z1, da * self.relief, "tau_z")
        self.z1.clamp_(max=p.z_cap)
        toward(self.z2, self.z1, "tau_z")
        self.w, self.tag, self.no = _compiled(_plastic)(
            self.w, self.tag, self.no, self.xk + q["k2"] * self.xk2, da,
            q["eta_pot"] * self.y2 * (1.0 - self.relief) + q["eta_z"] * self.z2, onset, self.ek,
            self.et, self.nos, self.slow, self.ready, q["a3_rate"], self.forget, self.pamf, fam,
            q["fam_rate"],
            q["eta_dep"], q["eta_rest"], q["eta_no"], dt, 1.0 - torch.exp(-dt / p.tau_no),
            p.w_max, p.tau_tag, 0.1 * p.kc_hz)  # fmt: skip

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
        """Per individual, the cue's MBON changes, each by its valence; a blocked MBON's reach
        behaviour no more than its targets."""
        return (self.read(cue) * self.mute[:, self.g.mbon].cpu().numpy()) @ self.valence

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
# g_rec is flat in Huang's data (the same residuals at 2.2 and 7.4) and the loops run away near
# 9.6, so it stays within a factor of two of its first fit; DAN outputs act on nothing fast, so
# the gains onto DANs close no loop and are free
GAIN_BOUNDS = {"g_kc": (1.0, 400.0), "g_kd": (0.1, 1000.0), "g_fb": (0.1, 1000.0),
               "g_rec": (1.1, 4.5)}  # fmt: skip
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
# The spread of MBON types' readout magnitudes about a common value: a prior of parsimony, not a
# measurement, chosen by leaving each study out of the fit (held-out error 167 at 1, 273 at 3,
# 170 at 0.5, 189 at 0.3)
MAGNITUDE_SD = 1.0
DRIVE_HZ = 20.0  # CsChrimson's drive on a line's MBONs, a nominal value
RELATIVE_DRIVE = 2.0  # each line's actual drive within this factor of it (unmeasured)
CONTROL_SD = 0.15  # the spread of control memory indices across labs and odours
# Necessity (shibire blocks of MBON output): (types blocked, training, test delay s, block span,
# memory left over the controls', its SD, the controls' index or None). Read from the papers'
# figures (+-0.02); SDs from their SEMs, 0.2 where only medians are shown (Aso 2014b's box
# plots). Line to type: Aso 2014b Table 2
M46, V2 = ("MBON01", "MBON03", "MBON04"), ("MBON18", "MBON16", "MBON17")
_H = 3600.0
NECESSITY: tuple[tuple, ...] = (
    # aversive, Tully training
    (
        ("MBON11",),
        "shock",
        2 * _H,
        "both",
        0.57,
        0.10,
        0.52,
        "Aso",
    ),  # Aso 2014b Fig 6C, MB112C and MB085C
    (
        ("MBON02", "MBON03", "MBON01"),
        "shock",
        180.0,
        "both",
        0.52,
        0.09,
        0.63,
        "Owald",
    ),  # Owald 2015 2A3 R21D02
    (("MBON03", "MBON01"), "shock", 180.0, "both", 0.12, 0.20, 0.41, "Owald"),  # Owald 2B3, VT1211
    (("MBON01",), "shock", 180.0, "both", 0.65, 0.08, 0.645, "Owald"),  # Owald 2C3, R66C08
    (("MBON03", "MBON01"), "shock", 2 * _H, "test", 0.0, 0.15, 0.145, "Owald"),  # Owald 3F, VT1211
    (V2, "shock", 2 * _H, "test", 0.41, 0.15, 0.335, "Sejourne"),  # Sejourne 2011 2a, NP2492
    (("MBON18",), "shock", 2 * _H, "test", 0.58, 0.16, 0.39, "Sejourne"),  # Sejourne 2a, MZ160
    (
        ("MBON18",),
        "shock",
        300.0,
        "both",
        0.58,
        0.11,
        0.475,
        "Bouzaiane",
    ),  # Bouzaiane 2015 2A, MZ160
    (V2, "shock", 300.0, "both", 0.59, 0.10, 0.58, "Bouzaiane"),  # Bouzaiane 2B, R71D08
    (
        ("MBON01", "MBON02", "MBON03"),
        "shock",
        300.0,
        "both",
        0.63,
        0.10,
        0.55,
        "Bouzaiane",
    ),  # Bouzaiane 3C, 3D
    (
        ("MBON01",),
        "shock",
        300.0,
        "both",
        1.06,
        0.15,
        0.52,
        "Bouzaiane",
    ),  # Bouzaiane 3I, VT46095 (n.s.)
    (
        ("MBON03",),
        "shock",
        300.0,
        "both",
        0.99,
        0.15,
        0.52,
        "Bouzaiane",
    ),  # Bouzaiane 3J, R12C11 (n.s.)
    (("MBON03", "MBON01"), "shock", 300.0, "both", 0.52, 0.08, 0.42, "Bouzaiane"),  # Bouzaiane S3I
    (
        ("MBON11",),
        "shock",
        1800.0,
        "test",
        0.58,
        0.10,
        0.285,
        "Perisse",
    ),  # Perisse 2016 2G, MB112C and R83A12
    (("MBON12",), "shock", 90.0, "both", 0.33, 0.08, 0.61, "Berry"),  # Berry 2018 1E, MB077B
    (("MBON12",), "shock", 300.0, "test", 0.55, 0.09, 0.59, "Berry"),  # Berry 1F
    (
        ("MBON05", "MBON06"),
        "shock",
        2 * _H,
        "both",
        0.80,
        0.2,
        0.48,
        "Aso",
    ),  # Aso 6B medians: MB434B
    (M46, "shock", 2 * _H, "both", 0.76, 0.2, 0.48, "Aso"),  # MB011B
    (("MBON01", "MBON03"), "shock", 2 * _H, "both", 0.81, 0.2, 0.48, "Aso"),  # MB210B
    (("MBON07",), "shock", 2 * _H, "both", 1.08, 0.2, 0.48, "Aso"),  # MB310C
    (("MBON13",), "shock", 2 * _H, "both", 0.64, 0.2, 0.48, "Aso"),  # MB018B
    (("MBON19", "MBON15"), "shock", 2 * _H, "both", 1.03, 0.2, 0.48, "Aso"),  # MB542B
    (("MBON18", "MBON16", "MBON15"), "shock", 2 * _H, "both", 0.77, 0.2, 0.48, "Aso"),  # MB052B
    (("MBON22",), "shock", 2 * _H, "both", 1.03, 0.2, 0.48, "Aso"),  # MB242A
    (("MBON09",), "shock", 2 * _H, "both", 1.0, 0.2, 0.48, "Aso"),  # MB083C, MB110C: no impairment
    (("MBON14",), "shock", 3 * _H, "test", 0.92, 0.12, 0.29, "Pai"),  # Pai 2013 2B, G0239
    # appetitive, Krashes training
    (M46, "sugar", 2 * _H, "both", 0.38, 0.2, 0.45, "Aso"),  # Aso 7B medians: MB011B
    (("MBON07",), "sugar", 2 * _H, "both", 0.40, 0.2, 0.45, "Aso"),  # MB310C
    (("MBON14", "MBON13"), "sugar", 2 * _H, "both", 0.21, 0.2, 0.45, "Aso"),  # MB082C
    (("MBON14",), "sugar", 2 * _H, "both", 0.28, 0.2, 0.45, "Aso"),  # MB093C
    (("MBON13",), "sugar", 2 * _H, "both", 0.55, 0.2, 0.45, "Aso"),  # MB018B
    (("MBON12",), "sugar", 2 * _H, "both", 0.21, 0.2, 0.45, "Aso"),  # MB051B, MB077B
    (("MBON18", "MBON15"), "sugar", 2 * _H, "both", 0.41, 0.2, 0.45, "Aso"),  # MB050B
    (("MBON01", "MBON03"), "sugar", 2 * _H, "both", 0.89, 0.2, 0.45, "Aso"),  # MB210B
    (("MBON03",), "sugar", 2 * _H, "both", 0.87, 0.2, 0.45, "Aso"),  # MB002B
    (("MBON11",), "sugar", 2 * _H, "both", 0.67, 0.2, 0.45, "Aso"),  # MB112C
    (("MBON18", "MBON16", "MBON15"), "sugar", 2 * _H, "both", 1.02, 0.2, 0.45, "Aso"),  # MB052B
    (
        ("MBON02", "MBON03", "MBON01"),
        "sugar",
        180.0,
        "both",
        0.46,
        0.12,
        0.41,
        "Owald",
    ),  # Owald 2A1, R21D02
    (("MBON03", "MBON01"), "sugar", 180.0, "both", 0.10, 0.12, 0.395, "Owald"),  # Owald 2B1, VT1211
    (("MBON01",), "sugar", 180.0, "both", 0.64, 0.10, 0.4, "Owald"),  # Owald 2C1, R66C08
    (("MBON11",), "sugar", 1800.0, "test", 0.25, 0.10, None, "Perisse"),  # Perisse 2016 6B
    (
        ("MBON07",),
        "sugar",
        300.0,
        "both",
        0.90,
        0.2,
        None,
        "Ichinose",
    ),  # Ichinose 2015 3G, MB310C and MB323B
    # Jacob 2021: the pre-exposure memory (two 2 min exposures 15 min apart, tested at once
    # against a novel odour; aversive) and latent inhibition (the same, then Krashes training)
    # (SDs propagated from the figures' SEMs, the two controls averaged)
    (("MBON14",), "exposure", 60.0, "both", -0.22, 0.15, 0.23, "Jacob"),  # Fig 5B, G0239
    (("MBON12",), "exposure", 60.0, "both", 0.05, 0.22, 0.185, "Jacob"),  # Fig 5D, MB077B
    (("MBON14",), "exposure", 60.0, "test", 0.32, 0.26, 0.155, "Jacob"),  # Fig 5E, G0239 GtACR1
    (("MBON12",), "exposure", 60.0, "test", -0.13, 0.17, 0.155, "Jacob"),  # Fig 5E, MB077B GtACR1
    (("MBON14",), "li", 60.0, "test", 2.25, 0.76, 0.08, "Jacob"),  # Fig 5F, G0239 GtACR1
)


def silenced(g: Graph, p: Params, code: dict[str, np.ndarray],
             experiments: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per experiment (MBON types blocked; 'shock', 'sugar', Jacob's 'exposure' or 'li'; test
    delay s; 'test' or 'both' for the block's span), each MBON type's summed CS+ less CS-
    response (reciprocal groups; aversive signs flipped, so memory reads positive), blocked and
    intact: the memory left is their readout-weighted ratio."""

    def train(kind: str, plus: str, minus: str, delay: float) -> list[Event]:
        if kind == "shock":  # Tully and Quinn 1985 as these labs run it
            out = [Event(0.0, 60.0, plus), *(Event(5.0 * k, 5.0 * k + 1.25, us=-1) for k in range(12)),
                   Event(105.0, 165.0, minus)]  # fmt: skip
        elif kind == "sugar":  # Krashes and Waddell 2008
            out = [Event(0.0, 120.0, minus), Event(150.0, 270.0, plus), Event(150.0, 270.0, us=1)]
        else:  # Jacob 2021: the CS+ twice for 2 min, 15 min apart; for 'li', Krashes training next
            out = [Event(0.0, 120.0, plus), Event(1020.0, 1140.0, plus)]
            if kind == "li":
                out += [Event(1170.0, 1290.0, minus), Event(1320.0, 1440.0, plus),
                        Event(1320.0, 1440.0, us=1)]  # fmt: skip
        return [*out, Event(0.0, max(e.end for e in out) + delay)]

    types = sorted(set(g.types[g.mbon]))
    if not experiments:
        return np.zeros((0, len(types))), np.zeros((0, len(types)))
    rows = [(e, blocked, pair) for e in experiments for blocked in (True, False)
            for pair in (("A", "B"), ("B", "A"))]  # fmt: skip
    net = Net(g, p, code, len(rows))
    cells = [np.flatnonzero(np.isin(g.types, e[0])) for e, _, _ in rows]
    for b, ((_, _, _, when), blocked, _) in enumerate(rows):
        if blocked and when == "both":
            net.mute[b, cells[b]] = 0.0
    net.run([train(e[1], plus, minus, e[2]) for e, _, (plus, minus) in rows])
    for b, ((_, _, _, when), blocked, _) in enumerate(rows):
        if blocked:
            net.mute[b, cells[b]] = 0.0
    none = torch.zeros(net.b, dtype=torch.long, device=net.dev)
    for _ in range(round(2.0 / p.dt_fine)):  # the block settles before the test
        net.step(p.dt_fine, none - 1, none, learn=False)
    mute = net.mute[:, g.mbon].cpu().numpy()
    a, b_ = net.read("A") * mute, net.read("B") * mute
    cell = pd.Index(types).get_indexer(g.types[g.mbon])
    diff = np.zeros((len(rows), len(types)))
    for r, ((_, kind, _, _), _, (plus, _)) in enumerate(rows):
        d = (a[r] - b_[r]) if plus == "A" else (b_[r] - a[r])  # CS+ less CS-
        np.add.at(diff[r], cell, -d if kind in ("shock", "exposure") else d)
    diff = diff.reshape(len(experiments), 2, 2, len(types)).mean(2)  # reciprocal groups
    return diff[:, 0], diff[:, 1]


def readout(g: Graph, p: Params, code: dict[str, np.ndarray]) -> dict[str, float]:
    """Per MBON type, its approach weight per Hz: the transmitter's sign (Aso 2014b) times a
    magnitude, fitted jointly to two kinds of evidence. Sufficiency: driving each line's MBONs
    in this network (every downstream MBON answering) reproduces Aso 2014b's activation screen,
    each line's drive a free factor within RELATIVE_DRIVE of DRIVE_HZ (CsChrimson expression and
    the firing it buys differ by line). Necessity: blocking each tested type's output for its
    experiment's span leaves NECESSITY's fraction of the memory, and the intact memory matches
    the controls' index. Magnitudes are pulled to a common value (MAGNITUDE_SD); each residual in
    its data's SEM, under a soft-L1 loss, so a few results the model cannot place do not decide
    which pathways carry memory."""
    d = readout_data(g, p, code)
    w, r = readout_fit(d)
    n_l, n_n = len(ACTIVATION), len(NECESSITY)
    print(f"readout: activation residuals {r[:n_l].round(1).tolist()}; necessity "
          f"{r[n_l:n_l + n_n].round(1).tolist()}; intact {r[n_l + n_n:].round(1).tolist()}")  # fmt: skip
    return w


class ReadoutData(NamedTuple):
    """The model's side of the readout's evidence, which no weight changes."""

    types: list[str]
    sign: np.ndarray  # per type
    resp: np.ndarray  # per activation line, each type's summed response to the line's drive
    pi: np.ndarray  # per line, the screen's index less the control's
    blocked: np.ndarray  # per necessity experiment, each type's CS+ less CS- response, blocked
    intact: np.ndarray  # and intact
    scale: float  # Hz per index under equal magnitudes


def readout_data(g: Graph, p: Params, code: dict[str, np.ndarray]) -> ReadoutData:
    types = sorted(set(g.types[g.mbon]))
    cell = pd.Index(types).get_indexer(g.types[g.mbon])
    base = replace(p, readout=None)
    net = Net(g, base, code, len(ACTIVATION))
    for i, (line, _) in enumerate(ACTIVATION.values()):
        net.held[i, g.mbon[np.isin(g.types[g.mbon], line)]] = DRIVE_HZ
    rest = net.r.clone()
    none = torch.zeros(net.b, dtype=torch.long, device=net.dev)
    for _ in range(round(READ_S / p.dt_fine)):
        net.step(p.dt_fine, none - 1, none, learn=False)
    resp = np.zeros((len(ACTIVATION), len(types)))
    np.add.at(resp, (slice(None), cell), (net.r - rest)[:, g.mbon].cpu().numpy())
    sign = np.array([g.valence[cell == k][0] for k in range(len(types))])
    pi = np.array([v for _, v in ACTIVATION.values()]) - ACTIVATION_CONTROL
    blocked, intact = silenced(g, base, code, [e[:4] for e in NECESSITY])
    return ReadoutData(types, sign, resp, pi, blocked, intact, (resp @ sign) @ pi / (pi @ pi))


def readout_fit(d: ReadoutData, center: np.ndarray | None = None, sd: float = MAGNITUDE_SD,
                keep: np.ndarray | None = None) -> tuple[dict[str, float], np.ndarray]:  # fmt: skip
    """The weights and every data residual (activation, necessity, intact): magnitudes pulled
    to `center` (per type; a common value by default) with `sd`; `keep` masks the residuals
    the fit sees (activation lines, then NECESSITY rows, then the intact indices), for
    leaving a study out."""
    from scipy.optimize import least_squares  # noqa: PLC0415

    left = np.array([e[4] for e in NECESSITY])
    left_sd = np.array([e[5] for e in NECESSITY])
    has = np.array([e[6] is not None for e in NECESSITY])
    index = np.array([e[6] or 0.0 for e in NECESSITY])[has]
    n_t, n_l = len(d.types), len(ACTIVATION)
    center = np.ones(n_t) if center is None else center
    keep = np.ones(n_l + len(NECESSITY) + has.sum(), bool) if keep is None else keep

    def data(x: np.ndarray) -> np.ndarray:
        w, drive = d.sign * x[:n_t] / d.scale, np.exp(x[n_t:])
        act = (drive * (d.resp @ w) - d.pi) / ACTIVATION_SEM
        whole = d.intact @ w
        need = ((d.blocked @ w) / np.where(np.abs(whole) > 1e-9, whole, 1e-9) - left) / left_sd
        size = (whole[has] - index) / CONTROL_SD  # the intact memory, in T-maze units
        return np.concatenate([act, need, size])

    def residual(x: np.ndarray) -> np.ndarray:
        r = data(x)
        soft = np.sign(r) * np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0))  # its square: soft-L1
        return np.concatenate([soft * keep, x[n_t:] / np.log(RELATIVE_DRIVE),
                               (x[:n_t] - center) / sd])  # fmt: skip

    lo = np.concatenate([np.zeros(n_t), np.full(n_l, -2 * np.log(RELATIVE_DRIVE))])
    hi = np.concatenate([np.full(n_t, np.inf), np.full(n_l, 2 * np.log(RELATIVE_DRIVE))])
    # the soft-L1 loss has several basins; start at the prior and at scalings and perturbations
    # of it, and keep the lowest cost
    rng = np.random.default_rng(0)
    starts = [center, 0.5 * center, 2.0 * center,
              *(center * np.exp(0.5 * rng.standard_normal(n_t)) for _ in range(5))]  # fmt: skip
    fit = min((least_squares(residual, np.concatenate([x0, np.zeros(n_l)]), bounds=(lo, hi))
               for x0 in starts), key=lambda f: f.cost)  # fmt: skip
    return {t: float(d.sign[k] * fit.x[k] / d.scale) for k, t in enumerate(d.types)}, data(fit.x)


def outputs(g: Graph) -> dict[str, float]:
    """Per MBON type, its output synapses onto cells outside the mushroom body's own network
    (KCs, MBONs, MB DANs, APL, DPM), as a share of the mean over types: the connectome's
    measure of how much of the type's output reaches behaviour."""
    from learn2fly.core import connectome  # noqa: PLC0415

    c = connectome.load()
    types, cls = c.neurons.type.astype(str).to_numpy(), c.neurons["class"].to_numpy()
    inside = np.isin(cls, ["Kenyon_Cell", "MBON"]) | np.isin(types, [*TERRITORIES, "APL", "DPM"])
    pre = np.repeat(np.arange(c.n), np.diff(c.ptr))
    keep = (cls[pre] == "MBON") & ~inside[c.post]
    out = pd.Series(np.abs(c.weight[keep])).groupby(types[pre[keep]]).sum()
    out = out.reindex(sorted(set(g.types[g.mbon]))).fillna(0.0)
    return (out / out.mean()).to_dict()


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


# PAM odour responses have no spike data. Bound: the most PAM-driving odour reaches PPL1's
# response to the odour the gains are fitted to (Huang 2024: 9.3 Hz to 1% OCT in
# gamma2alpha'1), under the write threshold, since odour alone writes no compartment (Berry
# 2018; Hattori 2017) and a minute of odour at a higher bound would depress its synapses there
PAM_ODOUR_HZ = HUANG_DAN_HZ["PPL103"]


def pam_odour_gain(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    """g_kdp scaled so that the most PAM-driving odour in `code` reaches PAM_ODOUR_HZ (the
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
        p = replace(p, g_kdp=p.g_kdp * PAM_ODOUR_HZ / max(top, 1e-6))
    print(f"pam_odour_gain: g_kdp {p.g_kdp:.3g} (the top PAM odour response was {top:.1f} Hz)")
    return p.g_kdp


# Jacob 2021 Fig 4A: PPL1-alpha3's response to OCT over a second 2 min exposure, 15 min after the
# first, against the first (areas under the curve, 215 against 40)
JACOB_RISE = 215.0 / 40.0


def sensitized(
    g: Graph, p: Params, code: dict[str, np.ndarray], rates: Sequence[float]
) -> np.ndarray:
    """Per sens_rate, the alpha3 DANs' summed phasic rate over the second 2 min OCT exposure (15
    min after the first) over the first's."""
    net = Net(g, p, code, len(rates))
    net.q["sens_rate"] = torch.tensor(rates, dtype=net.w.dtype, device=net.dev)[:, None]
    oct_ = torch.full((net.b,), net.keys.index("OCT"), device=net.dev)
    none = torch.zeros(net.b, dtype=torch.long, device=net.dev)
    sums = []
    for exposure in range(2):
        acc = torch.zeros(net.b, dtype=net.w.dtype, device=net.dev)
        for _ in range(round(120.0 / p.dt_mid)):
            net.step(p.dt_mid, oct_, none)
            acc += torch.relu(net.r[:, net.a3] - net.dan_rest[net.dan_index3]).sum(1)
        sums.append(acc)
        if exposure == 0:
            for _ in range(round(900.0 / p.dt_rest)):
                net.step(p.dt_rest, none - 1, none)
    return (sums[1] / sums[0].clamp(min=1e-9)).cpu().numpy()


def sensitization_rate(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    """sens_rate at which the alpha3 DANs' second exposure reaches JACOB_RISE, on a log grid."""
    rates = np.geomspace(1e-7, 10.0, 33)
    rise = np.maximum.accumulate(sensitized(g, p, code, list(rates)))
    if not rise[0] <= JACOB_RISE <= rise[-1]:
        msg = f"sensitization_rate: {JACOB_RISE} outside {rise.round(2).tolist()}"
        raise ValueError(msg)
    return float(np.exp(np.interp(JACOB_RISE, rise, np.log(rates))))


# Jacob 2021 Fig 5A: MBON-alpha3's response to the pre-exposed odour over a novel odour's
JACOB_KEPT = (12.0 / 50.0 + 8.0 / 22.0) / 2


# Jacob 2021 Fig 5C: MBON-gamma2alpha'1's response to the pre-exposed odour over a novel odour's
JACOB_G2A1_KEPT = (5.0 / 10.5 + 1.5 / 8.7) / 2


def familiarity_rate(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    """fam_rate at which Jacob's two 2 min OCT exposures, 15 min apart, leave gamma2alpha'1's
    drive from OCT at JACOB_G2A1_KEPT of its naive value, on a log grid."""
    rates = np.geomspace(1e-6, 1e-1, 31)
    net = Net(g, p, code, len(rates))
    net.q["fam_rate"] = torch.tensor(rates, dtype=net.w.dtype, device=net.dev)[:, None]
    net.run([[Event(0.0, 120.0, "OCT"), Event(1020.0, 1140.0, "OCT")]] * len(rates))
    kept = np.minimum.accumulate(local(net, "OCT", "PPL103"))
    if not kept[-1] <= JACOB_G2A1_KEPT <= kept[0]:
        msg = f"familiarity_rate: {JACOB_G2A1_KEPT:.3f} outside {kept.round(3).tolist()}"
        raise ValueError(msg)
    return float(np.exp(np.interp(-JACOB_G2A1_KEPT, -kept, np.log(rates))))


def alpha3_rate(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    """a3_rate at which Jacob's two 2 min OCT exposures, 15 min apart, leave alpha3's drive from
    OCT at JACOB_KEPT of its naive value, on a log grid."""
    rates = np.geomspace(1e-4, 1.0, 25)
    net = Net(g, p, code, len(rates))
    net.q["a3_rate"] = torch.tensor(rates, dtype=net.w.dtype, device=net.dev)[:, None]
    net.run([[Event(0.0, 120.0, "OCT"), Event(1020.0, 1140.0, "OCT")]] * len(rates))
    kept = np.minimum.accumulate(local(net, "OCT", ALPHA3))
    if not kept[-1] <= JACOB_KEPT <= kept[0]:
        msg = f"alpha3_rate: {JACOB_KEPT:.3f} outside {kept.round(3).tolist()}"
        raise ValueError(msg)
    return float(np.exp(np.interp(-JACOB_KEPT, -kept, np.log(rates))))


def network(g: Graph, code: dict[str, np.ndarray], p: Params | None = None) -> Params:
    """`p` with the network's own calibration, which no plasticity touches: the gains to
    Huang 2024's spike rates and the readout to Aso 2014b's screen, cached by inputs."""
    import json  # noqa: PLC0415

    p = p or Params()
    key = repr(("network", sorted((k, float(f"{v:.6g}")) for k, v in vars(p).items()
                                  if (k not in (*GAINS, "g_kdp", "readout", *RULE)
                                      or k in ("adapt_depth", "sens_max"))
                                  and not isinstance(v, dict)),
                digest(code), Path(GRAPH).stat().st_mtime))  # fmt: skip
    path = Path(CALIBRATION)
    cache = json.loads(path.read_text()) if path.exists() else {}
    if key not in cache:
        q = gains(g, p, code)
        q = replace(q, g_kdp=pam_odour_gain(g, q, code))
        q = replace(q, sens_rate=sensitization_rate(g, q, code))
        q = replace(q, a3_rate=alpha3_rate(g, q, code))
        q = replace(q, fam_rate=familiarity_rate(g, q, code))
        print(f"sensitization_rate: {q.sens_rate:.3g}, a3_rate: {q.a3_rate:.3g}, "
              f"fam_rate: {q.fam_rate:.3g}")  # fmt: skip
        cache[key] = {**{k: getattr(q, k) for k in (*GAINS, "g_kdp", "sens_rate", "a3_rate",
                                                     "fam_rate")},  # fmt: skip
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
