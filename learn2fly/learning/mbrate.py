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

from collections.abc import Sequence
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
HOP = 20  # synapses from MBONs and onto MB DANs that make a cell an MBON-to-DAN interneuron
TERRITORIES = (*(f"PAM{k:02d}" for k in range(1, 16)), *(f"PPL10{k}" for k in range(1, 7)))


@dataclass
class Params:
    g_kc: float = 40.0  # gain on KC input: a code's MBON response, Hz
    g_rec: float = 4.0  # gain on every other input: unanchored; the loops run away above 9.6
    kc_hz: float = 10.0  # a called KC's rate at reliability 1
    kc_rest_hz: float = 0.1  # tonic KC rate (Turner 2008)
    kc_fraction: float = 0.06  # an odour's active KCs, Turner 2008's 6 +- 5% (APL's sparseness)
    mbon_rest_hz: float = 2.0
    dan_rest_hz: float = 0.9  # the spiking model's tonic DAN rate
    tau_s: float = 0.02  # rate time constant
    # the rule: depression by dopamine on the KC trace, potentiation by the delayed dopamine
    # trace on a KC's onset; the five in FIT solved by `calibrate` to Handler Fig 2E's six points
    tau_k: float = 2.0  # KC eligibility (residual KC calcium; Galili 2011)
    tau_1: float = 0.5  # dopamine to the potentiation pathway's rise (Handler Fig 5E's ER calcium)
    tau_2: float = 2.0
    # potentiation reads a KC's onset, its rate over this trailing mean: Handler Fig 6D's ER
    # calcium falls only when KC activity follows dopamine; KC odour responses peak at onset
    tau_on: float = 0.5
    # a write needs a burst: Hill 2, half at this phasic rate, so spontaneous 1-5 Hz drift
    # writes over hours (Berry 2012) and a reinforcer's burst within seconds (assumption)
    da_half_hz: float = 10.0
    # nitric oxide: rises over minutes (Aso 2019: significant at 10 min, not 5), lasts hours
    # (over half at 6 h); eta_no from `calibrate`: dopamine memory's half-life 2.5 h with NO
    tau_no: float = 300.0
    tau_tag: float = 6 * 3600.0
    eta_no: float = 0.0
    eta_dep: float = 0.04
    eta_pot: float = 0.01
    w_max: float = 8.0  # model.W_MAX
    us_hz: float = 20.0  # a reinforcer's drive onto its DANs (assumption)
    iti_s: float = 25.0
    dt_fine: float = 0.01
    dt_coarse: float = 0.2


CALIBRATION = f"{DATA}/mbrate-calibration.json"
HANDLER_CUE_S, HANDLER_US_S = 0.5, 0.58  # Handler 2019: the odour, the five ATP pulses' span
READ_S = 1.0  # a test's read window from cue onset
EDGE_S = 3.0  # fine steps this long after any onset or offset
MBON_ODOUR_HZ = 10.0  # a typical MBON's odour response, Hz: an assumption, sets g_kc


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
    body: np.ndarray  # per cell, its bodyId
    valence: np.ndarray = field(default=None)  # per MBON, approach when active

    def __post_init__(self) -> None:
        sign = np.where(np.array([t.startswith("PAM") for t in TERRITORIES]), -1.0, 1.0)
        share = np.zeros((self.mbon.size, len(TERRITORIES)))
        row = np.searchsorted(self.mbon, self.e_mbon)
        np.add.at(share, (row, self.e_terr), self.e_w)
        total = share.sum(1, keepdims=True)
        self.valence = (share / np.where(total > 0, total, 1.0)) @ sign


def label(syn: pd.DataFrame, dan_mask: np.ndarray, types: np.ndarray, kc: np.ndarray,
          rows: np.ndarray) -> np.ndarray:  # fmt: skip
    """Per synapse in `rows`, its territory's index, -1 past COMPARTMENT_UM of every reference."""
    from scipy.spatial import cKDTree  # noqa: PLC0415

    xyz = syn[["x_post", "y_post", "z_post"]].to_numpy(float) * (
        build_mb_synapses.NM_PER_VOXEL / 1000
    )
    pre, post, pil = syn.pre.to_numpy(), syn.post.to_numpy(), syn.neuropil.astype(str).to_numpy()
    ref = dan_mask[pre] & kc[post]
    terr = pd.Index(TERRITORIES).get_indexer(types[pre])
    out = np.full(rows.size, -1)
    for name in np.unique(pil[rows]):
        r = ref & (pil == name)
        if not r.any():
            continue
        at = rows[pil[rows] == name]
        dist, j = cKDTree(xyz[r]).query(xyz[at])
        hit = dist <= build_mb_synapses.COMPARTMENT_UM
        out[np.flatnonzero(pil[rows] == name)[hit]] = terr[np.flatnonzero(r)[j[hit]]]
    return out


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
    lab = pd.DataFrame({"pre": syn.pre.to_numpy()[rows], "post": syn.post.to_numpy()[rows],
                        "terr": label(syn, dan, types, kc, rows)})  # fmt: skip
    counts = lab.groupby(["pre", "post", "terr"]).size().reset_index(name="n")
    plastic, loose = counts[counts.terr >= 0], counts[counts.terr < 0]
    lp, lq = loose.pre.to_numpy(), loose.post.to_numpy()
    pp, pq = plastic.pre.to_numpy(), plastic.post.to_numpy()
    g = Graph(types[cells], k, np.arange(k, k + m), np.arange(k + m, k + m + d),
              pd.Index(TERRITORIES).get_indexer(types[cells][k + m : k + m + d]),
              np.concatenate([at[pre[fixed]], at[lp]]), np.concatenate([at[post[fixed]], at[lq]]),
              np.concatenate([w[fixed] / norm[post[fixed]], loose.n.to_numpy() / norm[lq]]),
              at[pp], at[pq], plastic.terr.to_numpy(), plastic.n.to_numpy() / norm[pq],
              c.neurons.bodyId.to_numpy()[cells])  # fmt: skip
    np.savez(GRAPH, **{f: getattr(g, f) for f in ("types", "mbon", "dan", "dan_territory", "pre",
                                                   "post", "w", "e_kc", "e_mbon", "e_terr",
                                                   "e_w", "body")}, kcs=k)  # fmt: skip
    return g


def graph() -> Graph:
    if not Path(GRAPH).exists():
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


class Net:
    """A batch of individuals on one clock: rates, plastic strengths and the rule's traces."""

    def __init__(self, g: Graph, p: Params, code: dict[str, np.ndarray], batch: int = 1,
                 device: str | None = None) -> None:  # fmt: skip
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.g, self.p, self.dev, self.b = g, p, device, batch
        n = g.types.size
        f64 = torch.float64

        def t(x: object, d: torch.dtype = f64) -> torch.Tensor:
            return torch.as_tensor(x, dtype=d, device=device)

        live = g.post >= g.kcs  # KCs are clamped: their inputs never act
        self.W = torch.sparse_coo_tensor(np.stack([g.post[live], g.pre[live]]), g.w[live], (n, n),
                                         dtype=f64, device=device).to_sparse_csr()  # fmt: skip
        self.ek, self.em, self.et = (t(x, torch.long) for x in (g.e_kc, g.e_mbon, g.e_terr))
        self.ew = t(g.e_w)
        self.keys = list(code)
        self.codes = t(np.stack([sparse(v, p.kc_fraction) for v in code.values()]))
        self.dan_t = t(g.dan_territory, torch.long)
        self.dan_n = torch.bincount(self.dan_t, minlength=len(TERRITORIES)).clamp(min=1)
        self.dan = t(g.dan, torch.long)
        pam = t([x.startswith("PAM") for x in TERRITORIES], torch.bool)
        self.reward, self.punish = self.dan[pam[self.dan_t]], self.dan[~pam[self.dan_t]]
        rest = torch.full((n,), p.mbon_rest_hz, dtype=f64, device=device)
        rest[: g.kcs] = p.kc_rest_hz
        rest[self.dan] = p.dan_rest_hz
        self.bias = torch.zeros(n, dtype=f64, device=device)
        self.w = torch.ones(1, self.ek.numel(), dtype=f64, device=device)
        self.bias = rest - self.drive(rest[None], self.w)[0]
        self.da_rest = self.territory(rest[None])[0]
        self.w = self.w.repeat(batch, 1)
        self.r = rest.repeat(batch, 1)
        self.xk = torch.zeros(batch, g.kcs, dtype=f64, device=device)
        self.ks = torch.full((batch, g.kcs), p.kc_rest_hz, dtype=f64, device=device)
        self.y1 = torch.zeros(batch, len(TERRITORIES), dtype=f64, device=device)
        self.y2 = torch.zeros_like(self.y1)
        nos = torch.tensor([x in NOS for x in TERRITORIES], device=device)
        self.nos = nos[self.et].to(f64)
        self.tag = torch.zeros_like(self.w)
        self.no = torch.zeros_like(self.w)

    def drive(self, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rec = (self.W @ r.T).T
        kc = torch.zeros_like(r).index_add_(1, self.em, w * self.ew * r[:, self.ek])
        return self.p.g_rec * rec + self.p.g_kc * kc + self.bias

    def territory(self, r: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(r.shape[0], len(TERRITORIES), dtype=r.dtype, device=r.device)
        return out.index_add_(1, self.dan_t, r[:, self.dan]) / self.dan_n

    def step(self, dt: float, cue: torch.Tensor, us: torch.Tensor, learn: bool = True) -> None:
        """`cue` (B,) an index into the codes or -1; `us` (B,) the reinforcer's sign or 0."""
        p, k = self.p, self.g.kcs
        on = (cue >= 0)[:, None]
        self.r[:, :k] = torch.where(on, self.codes[cue.clamp(min=0)] * p.kc_hz, p.kc_rest_hz)
        target = torch.relu(self.drive(self.r, self.w))
        target[:, self.reward] += p.us_hz * (us > 0)[:, None]
        target[:, self.punish] += p.us_hz * (us < 0)[:, None]
        self.r[:, k:] += (1.0 - np.exp(-dt / p.tau_s)) * (target[:, k:] - self.r[:, k:])
        if not learn:
            return
        da = torch.relu(self.territory(self.r) - self.da_rest)
        da = da * da**2 / (da**2 + p.da_half_hz**2)  # receptor-to-cAMP cooperativity
        kcr = self.r[:, :k]
        onset = torch.relu(kcr - self.ks)  # a KC's rise over its recent rate: calcium influx
        self.ks += (1.0 - np.exp(-dt / p.tau_on)) * (kcr - self.ks)
        evoked = torch.relu(kcr - p.kc_rest_hz)  # spontaneous spikes leave no trace (Bilz 2020)
        self.xk += (1.0 - np.exp(-dt / p.tau_k)) * (evoked - self.xk)
        self.y1 += (1.0 - np.exp(-dt / p.tau_1)) * (da - self.y1)
        self.y2 += (1.0 - np.exp(-dt / p.tau_2)) * (self.y1 - self.y2)
        coincidence = self.xk[:, self.ek] * da[:, self.et]
        dep = p.eta_dep * coincidence * self.w
        pot = p.eta_pot * self.y2[:, self.et] * onset[:, self.ek] * (p.w_max - self.w)
        # nitric oxide (Aso 2019): the same pairing tags NOS+ territories' synapses, and a slow
        # potentiation follows the tag, opposing dopamine's depression over minutes to hours
        self.tag += dt * (coincidence * self.nos - self.tag / p.tau_tag)
        self.no += (1.0 - np.exp(-dt / p.tau_no)) * (self.tag - self.no)
        pot = pot + getattr(self, "eta", p.eta_no) * self.no * (p.w_max - self.w)
        self.w = (self.w + dt * (pot - dep)).clamp(0.0, p.w_max)

    def run(self, timelines: list[list[Event]]) -> None:
        """Each individual's events from its own zero, the batch aligned to end together (the
        rule is still at rest, so a lead-in changes nothing); fine steps within EDGE_S of any
        onset or offset, coarse elsewhere."""
        p = self.p
        ends = [max((e.end for e in tl), default=0.0) for tl in timelines]
        span = max(ends)
        shifted = [[e._replace(start=e.start + span - d, end=e.end + span - d) for e in tl]
                   for tl, d in zip(timelines, ends, strict=True)]  # fmt: skip
        edges = np.unique([x for tl in shifted for e in tl for x in (e.start, e.end)])
        index = {k: i for i, k in enumerate(self.keys)}
        t = 0.0
        while t < span:
            near = edges[(edges <= t + 0.05) & (edges > t - EDGE_S)]
            dt = p.dt_fine if near.size else min(p.dt_coarse, max(p.dt_fine, float(
                edges[edges > t].min() - t) if (edges > t).any() else p.dt_coarse))  # fmt: skip
            cue = [-1] * self.b
            us = [0] * self.b
            for i, tl in enumerate(shifted):
                for e in tl:
                    if e.start <= t < e.end:
                        if e.cue:
                            cue[i] = index[e.cue]
                        us[i] = us[i] or e.us
            self.step(dt, torch.tensor(cue, device=self.dev), torch.tensor(us, device=self.dev))
            t += dt

    def approach(self, cue: str) -> np.ndarray:
        """Per individual, the cue's mean MBON change over READ_S, each MBON by its valence."""
        saved = self.r.clone()
        acc = torch.zeros_like(self.r)
        steps = round(READ_S / self.p.dt_fine)
        c = torch.full((self.b,), self.keys.index(cue), device=self.dev)
        none = torch.zeros(self.b, dtype=torch.long, device=self.dev)
        for _ in range(steps):
            self.step(self.p.dt_fine, c, none, learn=False)
            acc += self.r
        change = (acc / steps - saved)[:, self.g.mbon].cpu().numpy()
        self.r = saved
        return change @ self.g.valence


def handler_ratios() -> pd.Series:
    """Handler 2019 Fig 2E: the gamma4 MBON's response change after one pairing, by dopamine
    onset against odour onset (s), as after over before with Fig 6E's wild-type before."""
    from learn2fly.learning import learning  # noqa: PLC0415

    h = learning.handler()
    pre = h[(h.panel == "6E") & h.x.astype(str).str.endswith("pre")].value.mean()
    e = h[h.panel == "2E"].set_index("isi_s").value
    return 1.0 + e / pre


def pairing_ratios(g: Graph, p: Params, code: dict[str, np.ndarray],
                   isis: Sequence[float]) -> np.ndarray:  # fmt: skip
    """Handler's protocol on A, one individual per interval: a 0.5 s odour, the reward's
    0.58 s train at each `isi`; gamma4's (PAM08's) A-driven strengths after over before."""
    net = Net(g, p, code, len(isis))
    on = (net.codes[net.keys.index("A")] > 0.5)[net.ek] & (net.et == TERRITORIES.index("PAM08"))
    net.run([[Event(0.0, HANDLER_CUE_S, "A"), Event(isi, isi + HANDLER_US_S, us=1),
              Event(0.0, max(HANDLER_CUE_S, isi + HANDLER_US_S) + 8.0)] for isi in isis])  # fmt: skip
    return net.w[:, on].mean(1).cpu().numpy()


def odour_hz(g: Graph, p: Params, code: dict[str, np.ndarray]) -> float:
    net = Net(g, p, code)
    rest = net.r.clone()
    steps = round(READ_S / p.dt_fine)
    acc = torch.zeros_like(rest)
    c, none = (torch.tensor([x], device=net.dev) for x in (net.keys.index("A"), 0))
    for _ in range(steps):
        net.step(p.dt_fine, c, none, learn=False)
        acc += net.r
    return float((acc / steps - rest)[0, g.mbon].mean())


FIT = ("tau_k", "tau_1", "tau_2", "eta_dep", "eta_pot")


def calibrate(g: Graph, code: dict[str, np.ndarray], p: Params | None = None) -> Params:
    """g_kc to MBON_ODOUR_HZ, then the rule's FIT to Handler's six points, cached by inputs."""
    import json  # noqa: PLC0415

    from scipy.optimize import least_squares  # noqa: PLC0415

    p = p or Params()
    for _ in range(3):  # threshold-linear above rest: a rescale converges in a few
        p = replace(p, g_kc=p.g_kc * MBON_ODOUR_HZ / odour_hz(g, p, code))
    target = handler_ratios()
    key = repr((sorted((k, v) for k, v in vars(p).items() if k not in FIT), target.round(6).tolist(),
                Path(GRAPH).stat().st_mtime))  # fmt: skip
    cache = json.loads(Path(CALIBRATION).read_text()) if Path(CALIBRATION).exists() else {}
    if key not in cache:

        def residual(x: np.ndarray) -> np.ndarray:
            q = replace(p, **dict(zip(FIT, np.exp(x).tolist(), strict=True)))
            return np.log(pairing_ratios(g, q, code, list(target.index)) / target.to_numpy())

        fit = least_squares(residual, np.log([getattr(p, f) for f in FIT]), diff_step=1e-2)
        cache[key] = dict(zip(FIT, np.exp(fit.x).tolist(), strict=True))
        q = replace(p, **cache[key])
        etas = np.geomspace(1e-12, 1e-4, 33)
        back = no_half(g, q, code, list(etas))
        rising = np.maximum.accumulate(back)
        cache[key]["eta_no"] = float(np.exp(np.interp(0.5, rising, np.log(etas))))
        print(f"eta_no: the way back at 2.5 h by eta {dict(zip(etas.round(14), back.round(3)))}")
        Path(CALIBRATION).write_text(json.dumps(cache))
    return replace(p, **cache[key])


NO_HALF_LIFE_S = 2.5 * 3600.0  # Aso 2019: dopamine memory's half-life with NO, 2 to 3 h


def no_half(g: Graph, p: Params, code: dict[str, np.ndarray], etas: Sequence[float]) -> np.ndarray:
    """Per eta_no, gamma1pedc's (PPL101's) A strengths 2.5 h after one shock pairing of A
    (1 min, 12 pulses), as a share of the way back to 1 from the same pairing's depression
    without NO (the first individual, eta 0)."""
    etas = [0.0, *etas]
    net = Net(g, replace(p, eta_no=0.0), code, len(etas))
    net.eta = torch.tensor(etas, dtype=torch.float64, device=net.dev)[:, None]
    on = (net.codes[net.keys.index("A")] > 0.5)[net.ek] & (net.et == TERRITORIES.index("PPL101"))
    pulses = [Event(5.0 * k, 5.0 * k + 1.25, us=-1) for k in range(12)]
    net.run([[Event(0.0, 60.0, "A"), *pulses, Event(0.0, 61.0)]] * len(etas))
    low = float(net.w[0, on].mean())
    t = 0.0
    while t < NO_HALF_LIFE_S:
        net.step(
            5.0,
            torch.full((net.b,), -1, device=net.dev),
            torch.zeros(net.b, dtype=torch.long, device=net.dev),
        )
        t += 5.0
    return ((net.w[1:, on].mean(1) - low) / (1.0 - low)).cpu().numpy()
